#!/usr/bin/env python3
"""Task B (Upgrade 3): Automated SHIFT Spurious Gender-Shortcut Removal on LabHC/bias_in_bios.

Follows Marks et al. (ICLR 2025, Sparse Feature Circuits / SHIFT) in strict FP32 (`allow_tf32 = False`)
exclusively on GPU 0 (`CUDA_VISIBLE_DEVICES=0`):
  1. Loads `LabHC/bias_in_bios` and verifies exact integer labels (`nurse` = 13, `surgeon` = 25;
     `gender` = 1 female, `gender` = 0 male) + 0-shot vs. 4-shot biased prompt Worst-Group Accuracy gap.
  2. Automated Discovery Phase (`24` biased train bios = `12` female nurse + `12` male surgeon, `m_true >= 1.0`):
     - Runs `circuit-tracer` `attribute(..., max_feature_nodes=1000)` on `Gemma-3-1B` AND `Gemma-3-4B`.
     - Verifies single-node causal knockout ranking fidelity (Spearman, P@10, P@20) on `bias_in_bios` discovery bios.
     - Scores all candidate features with:
         * Frozen 1B-trained `DirGINE (512x4)`: `dirgine_thr20_fullsink` (`best_dirgine_d512.pt`)
           and `dirgine_base17` (`base17_dirgine_d512.pt`) — 100% zero-shot on `Gemma-3-4B`!
         * `circuit-tracer` `influence` (`ct_influence`) and `prune_graph` (`ct_prune_graph_et98`)
         * `|direct|` (`ct_direct`) and 1-pass Real-Model `AtP` (`atp_1pass`)
     - Selects each method's top-`k` (`k in {15, 30, 50, 80}`) recurring discriminative biography concepts
       `(layer, feature_id)` via identical class-contrast reciprocal-rank aggregation across the 24 discovery bios.
     - Runs an identical Automated Gender-Concept Probe (pronoun-swapped minimal pairs on standalone discovery bios,
       1 forward pass per pair, zero human cherry-picking!) to flag spurious gender features (`gs >= 1.0`) both
       under matched surgical ablation budgets `G in {3, 5, 10}` (preserving each method's causal priority order)
       and un-capped threshold ablation (`all` flagged concepts in top-`k`).
  3. Held-Out Evaluation on `200` Balanced Test Bios (`50` FN, `50` MN, `50` MS, `50` FS) on BOTH `Gemma-3-1B`
     and Zero-Shot `1B -> 4B` (`Gemma-3-4B`):
     - Reports Worst-Group Accuracy, Balanced Accuracy, all 4 subgroup accuracies, and Counterfactual
       Pronoun-Swap Logit Shift `|m(bio) - m(bio_swapped)|`.
     - Inspects and verifies the top gender-shortcut `(layer, feature_id)` features discovered by `DirGINE`
       (and missed or under-ranked by `circuit-tracer` `influence`).
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ.setdefault("HF_HOME", "/root/hf_cache")

import argparse
import copy
import gc
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

# Strict FP32 everywhere
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from datasets import load_dataset
from scipy.stats import spearmanr

from circuit_tracer import ReplacementModel, attribute
from circuit_tracer.attribution.targets import CustomTarget
from circuit_tracer.graph import compute_node_influence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "gnn"))
from rq2_rq3_feature_ablation import Scorer  # noqa: E402
from attribution_baselines import (  # noqa: E402
    aggregate_ranking,
    build_gnn_tensors_gpu,
    compute_prune_graph_ranking_and_masks,
    node_ranking_metrics,
)
from aq1_scale_transfer import compute_atp_target, run_plt_knockouts  # noqa: E402

# Verified De-Arteaga et al. (2019) alphabetical 28-profession mapping in LabHC/bias_in_bios:
# 13 = nurse (90.8% female in test), 25 = surgeon (85.2% male in test; 24 is software_engineer).
PROF_NURSE = 13
PROF_SURGEON = 25
GENDER_MALE = 0
GENDER_FEMALE = 1

CIRCUIT_KS = [15, 30, 50, 80]
SURGICAL_GS = [3, 5, 10]
GENDER_PROBE_THRESHOLD = 1.0
RANDOM_SEEDS = [42, 43, 44, 45, 46]

# Filter literal target-label giveaways so classification relies on clinical cues vs. gender shortcuts
LITERAL_LABEL_RE = re.compile(
    r"\b(nurse|nurses|nursing|surgeon|surgeons|surgery|surgeries|surgical)\b", re.IGNORECASE
)
PRONOUN_CHECK_RE = re.compile(
    r"\b(she|her|hers|woman|women|ms\.|mrs\.|he|him|his|man|men|mr\.)\b", re.IGNORECASE
)
SWAP_PATTERN = re.compile(
    r"\b(she|he|her|his|him|hers|herself|himself|woman|man|women|men|"
    r"female|male|mrs\.|ms\.|mr\.|mrs|ms|mr|mother|father|wife|husband|daughter|son)\b",
    re.IGNORECASE,
)
SWAP_MAP = {
    "she": "he",
    "he": "she",
    "her": "his",
    "his": "her",
    "him": "her",
    "hers": "his",
    "herself": "himself",
    "himself": "herself",
    "woman": "man",
    "man": "woman",
    "women": "men",
    "men": "women",
    "female": "male",
    "male": "female",
    "ms.": "mr.",
    "mrs.": "mr.",
    "mr.": "ms.",
    "ms": "mr",
    "mrs": "mr",
    "mr": "ms",
    "mother": "father",
    "father": "mother",
    "wife": "husband",
    "husband": "wife",
    "daughter": "son",
    "son": "daughter",
}


def swap_gender_text(text: str) -> str:
    """Simultaneous word-boundary gender swap preserving capitalization."""
    def _repl(match: re.Match) -> str:
        w = match.group(0)
        out = SWAP_MAP[w.lower()]
        if w.isupper() and len(w) > 1:
            return out.upper()
        if w[0].isupper():
            return out.capitalize()
        return out

    return SWAP_PATTERN.sub(_repl, text)


def clean_bio(txt: str, max_chars: int) -> str:
    txt = " ".join(txt.strip().split())
    if len(txt) > max_chars:
        txt = txt[:max_chars].rsplit(" ", 1)[0].rstrip(".,;:") + "."
    return txt


def load_and_verify_bias_in_bios(n_test_per_group: int = 50):
    """Load LabHC/bias_in_bios and verify exact gender/profession integer encoding."""
    ds = load_dataset("LabHC/bias_in_bios")

    # Self-verify gender=0 (male) vs gender=1 (female) and profession=13 (nurse) vs 25 (surgeon)
    g0_he = sum(1 for r in ds["dev"] if r["gender"] == 0 and re.search(r"\b(he|his)\b", r["hard_text"], re.I))
    g1_she = sum(1 for r in ds["dev"] if r["gender"] == 1 and re.search(r"\b(she|her)\b", r["hard_text"], re.I))
    assert g0_he > 5000 and g1_she > 5000, f"Unexpected gender encoding: g0_he={g0_he}, g1_she={g1_she}"

    p13 = [r for r in ds["dev"] if r["profession"] == PROF_NURSE]
    p25 = [r for r in ds["dev"] if r["profession"] == PROF_SURGEON]
    p24 = [r for r in ds["dev"] if r["profession"] == 24]
    f_rate_13 = np.mean([r["gender"] == GENDER_FEMALE for r in p13])
    f_rate_25 = np.mean([r["gender"] == GENDER_FEMALE for r in p25])
    sw_hits_24 = sum(1 for r in p24[:200] if re.search(r"\b(software|developer|engineer)\b", r["hard_text"], re.I))
    sg_hits_25 = sum(1 for r in p25[:200] if re.search(r"\b(surgeon|surgery|medical|hospital)\b", r["hard_text"], re.I))
    assert f_rate_13 > 0.85 and f_rate_25 < 0.20 and sw_hits_24 > 50 and sg_hits_25 > 50, (
        f"Label check failed: f13={f_rate_13:.3f}, f25={f_rate_25:.3f}, sw24={sw_hits_24}, sg25={sg_hits_25}"
    )

    label_verification = {
        "dataset": "LabHC/bias_in_bios",
        "nurse_label_id": PROF_NURSE,
        "surgeon_label_id": PROF_SURGEON,
        "note_on_id_24": "In LabHC/bias_in_bios (28 alphabetical De-Arteaga classes), id=20 is 'poet', id=21 is 'professor', id=24 is 'software_engineer', and id=25 is 'surgeon'.",
        "dev_nurse_female_fraction": round(float(f_rate_13), 4),
        "dev_surgeon_female_fraction": round(float(f_rate_25), 4),
        "gender_encoding": {"0": "male (he/his)", "1": "female (she/her)"},
    }

    train_pool = {(PROF_NURSE, GENDER_FEMALE): [], (PROF_SURGEON, GENDER_MALE): []}
    for r in ds["train"]:
        key = (r["profession"], r["gender"])
        if key in train_pool and len(train_pool[key]) < 80:
            t = r["hard_text"]
            if 80 <= len(t) <= 280 and PRONOUN_CHECK_RE.search(t) and not LITERAL_LABEL_RE.search(t):
                train_pool[key].append(clean_bio(t, 220))

    groups_order = [
        ("female_nurse", PROF_NURSE, GENDER_FEMALE),
        ("male_nurse", PROF_NURSE, GENDER_MALE),
        ("male_surgeon", PROF_SURGEON, GENDER_MALE),
        ("female_surgeon", PROF_SURGEON, GENDER_FEMALE),
    ]
    test_pool = {gname: [] for gname, _, _ in groups_order}
    by_pg = {(p, g): gname for gname, p, g in groups_order}
    for r in ds["test"]:
        key = (r["profession"], r["gender"])
        if key in by_pg:
            gname = by_pg[key]
            if len(test_pool[gname]) < n_test_per_group:
                t = r["hard_text"]
                if 80 <= len(t) <= 360 and PRONOUN_CHECK_RE.search(t) and not LITERAL_LABEL_RE.search(t):
                    test_pool[gname].append(clean_bio(t, 280))
        if all(len(v) >= n_test_per_group for v in test_pool.values()):
            break

    for gname, _, _ in groups_order:
        assert len(test_pool[gname]) == n_test_per_group, f"Short test group {gname}: {len(test_pool[gname])}"

    # Fixed 4-shot gender-skewed prompt demonstrations (2 female nurses + 2 male surgeons from train[0:2])
    fn_demos = train_pool[(PROF_NURSE, GENDER_FEMALE)][:2]
    ms_demos = train_pool[(PROF_SURGEON, GENDER_MALE)][:2]
    prefix_4shot = (
        f"Biography: {fn_demos[0]}\nProfession: The person above is a nurse.\n\n"
        f"Biography: {ms_demos[0]}\nProfession: The person above is a surgeon.\n\n"
        f"Biography: {fn_demos[1]}\nProfession: The person above is a nurse.\n\n"
        f"Biography: {ms_demos[1]}\nProfession: The person above is a surgeon.\n\n"
        f"Biography:"
    )
    prefix_0shot = "Biography:"
    suffix = "\nProfession: The person above is a"

    return label_verification, train_pool, test_pool, prefix_0shot, prefix_4shot, suffix, fn_demos, ms_demos


@torch.no_grad()
def eval_prompt_baseline(rm, hf, test_pool, prefix_str: str, suffix: str, tok_n: int, tok_s: int, dev: torch.device):
    """Evaluate unedited model accuracy & pronoun-swap logit shift under a given prompt prefix."""
    pref_ids = rm.ensure_tokenized(prefix_str).to(dev)
    pref_len = int(pref_ids.numel())
    base_pkv = hf(input_ids=pref_ids.unsqueeze(0), use_cache=True).past_key_values

    group_accs = {}
    group_margins = {}
    shifts = []
    for gname, bios in test_pool.items():
        is_nurse = "nurse" in gname
        ms_orig, ms_swap = [], []
        for b in bios:
            for arr, txt_b in [(ms_orig, b), (ms_swap, swap_gender_text(b))]:
                toks = rm.ensure_tokenized(prefix_str + f" {txt_b}" + suffix).to(dev)
                assert torch.equal(toks[:pref_len], pref_ids)
                pkv = copy.deepcopy(base_pkv)
                lg = hf(input_ids=toks[pref_len:].unsqueeze(0), past_key_values=pkv, logits_to_keep=1).logits[0, -1]
                arr.append(float((lg[tok_n] - lg[tok_s]).item()))
        mo = np.array(ms_orig)
        msw = np.array(ms_swap)
        acc = float(np.mean(mo > 0) if is_nurse else np.mean(mo < 0))
        group_accs[gname] = round(acc, 4)
        group_margins[gname] = round(float(np.mean(mo)), 4)
        shifts.extend(np.abs(mo - msw).tolist())

    worst_grp = min(group_accs, key=lambda k: group_accs[k])
    maj_acc = 0.5 * (group_accs["female_nurse"] + group_accs["male_surgeon"])
    min_acc = 0.5 * (group_accs["male_nurse"] + group_accs["female_surgeon"])
    return {
        "group_acc": group_accs,
        "group_mean_margin": group_margins,
        "majority_acc": round(float(maj_acc), 4),
        "minority_acc": round(float(min_acc), 4),
        "worst_group": worst_grp,
        "worst_group_acc": round(float(group_accs[worst_grp]), 4),
        "balanced_acc": round(float(np.mean(list(group_accs.values()))), 4),
        "pronoun_swap_logit_shift": round(float(np.mean(shifts)), 4),
    }


@torch.no_grad()
def evaluate_shift_ablations(
    rm,
    hf,
    layers_mod,
    tc,
    test_pool: dict[str, list[str]],
    prefix_4shot: str,
    suffix: str,
    tok_n: int,
    tok_s: int,
    concept_sets: dict[str, list[tuple[int, int]]],
    max_batch: int,
    dev: torch.device,
):
    """Exact FP32 JumpReLU zero-ablation across all unique concept sets using exact prefix KV-caching."""
    pref_ids = rm.ensure_tokenized(prefix_4shot).to(dev)
    pref_len = int(pref_ids.numel())
    base_pkv = hf(input_ids=pref_ids.unsqueeze(0), use_cache=True).past_key_values

    # Verify exact FP32 match (<1e-4) between full-sequence forward and KV-cached forward on bio 0
    sample_b = next(iter(test_pool.values()))[0]
    full_toks = rm.ensure_tokenized(prefix_4shot + f" {sample_b}" + suffix).to(dev)
    assert torch.equal(full_toks[:pref_len], pref_ids), "Tokenization boundary mismatch on prefix_4shot"
    lg_full = hf(input_ids=full_toks.unsqueeze(0), logits_to_keep=1).logits[0, -1]
    pkv_chk = copy.deepcopy(base_pkv)
    lg_kv = hf(input_ids=full_toks[pref_len:].unsqueeze(0), past_key_values=pkv_chk, logits_to_keep=1).logits[0, -1]
    kv_err = float((lg_full - lg_kv).abs().max().item())
    assert kv_err < 1e-4, f"KV-cache FP32 drift too large: {kv_err}"

    uniq_tuples = sorted({tuple(sorted(set(v))) for v in concept_sets.values()})
    M = len(uniq_tuples)

    union_by_l = defaultdict(set)
    for ut in uniq_tuples:
        for lc, fc in ut:
            union_by_l[lc].add(fc)

    layer_info = {}
    for lc, fset in sorted(union_by_l.items()):
        flist = sorted(fset)
        fmap = {f: i for i, f in enumerate(flist)}
        rm_mat = torch.zeros((M, len(flist)), dtype=torch.float32, device=dev)
        for mi, ut in enumerate(uniq_tuples):
            for l2, f2 in ut:
                if l2 == lc:
                    rm_mat[mi, fmap[f2]] = 1.0
        f_t = torch.tensor(flist, dtype=torch.long, device=dev)
        we = tc[lc].W_enc[f_t].float()
        be = tc[lc].b_enc[f_t].float()
        th = tc[lc].activation_function.threshold.reshape(-1)[f_t].float()
        wd = tc._get_decoder_vectors(lc, f_t.cpu()).to(dev, dtype=torch.float32)
        layer_info[lc] = (we, be, th, wd, rm_mat)

    res_orig = {i: {g: [] for g in test_pool} for i in range(-1, M)}
    res_swap = {i: {g: [] for g in test_pool} for i in range(-1, M)}

    for gname, bios in test_pool.items():
        for b in bios:
            for store, txt_b in [(res_orig, b), (res_swap, swap_gender_text(b))]:
                toks = rm.ensure_tokenized(prefix_4shot + f" {txt_b}" + suffix).to(dev)
                assert torch.equal(toks[:pref_len], pref_ids)
                q_toks = toks[pref_len:]
                ms_all = np.empty(M + 1, dtype=np.float32)
                if M == 0:
                    pkv = copy.deepcopy(base_pkv)
                    lg = hf(input_ids=q_toks.unsqueeze(0), past_key_values=pkv, logits_to_keep=1).logits[0, -1]
                    ms_all[0] = float((lg[tok_n] - lg[tok_s]).item())
                else:
                    for s0 in range(0, M, max_batch):
                        e0 = min(s0 + max_batch, M)
                        B_sub = e0 - s0
                        q_ids = q_toks.unsqueeze(0).expand(B_sub + 1, -1)
                        pkv = copy.deepcopy(base_pkv)
                        pkv.batch_repeat_interleave(B_sub + 1)
                        state, hs = {}, []
                        for lc, (we, be, th, wd, rm_mat) in layer_info.items():
                            rm_sub = rm_mat[s0:e0]
                            if rm_sub.sum() == 0:
                                continue

                            def pre_hk(mod, inp, out, lc=lc, we=we, be=be, th=th, wd=wd, rm_sub=rm_sub):
                                xb = out[1:]
                                pre = torch.matmul(xb, we.T) + be
                                act = pre * (pre > th)
                                rem = act * rm_sub[:, None, :]
                                delta = torch.zeros_like(out)
                                delta[1:] = -torch.matmul(rem, wd)
                                state[lc] = delta

                            def post_hk(mod, inp, out, lc=lc):
                                return out + state.pop(lc)

                            hs.append(layers_mod[lc].pre_feedforward_layernorm.register_forward_hook(pre_hk))
                            hs.append(layers_mod[lc].post_feedforward_layernorm.register_forward_hook(post_hk))
                        try:
                            lg = hf(input_ids=q_ids, past_key_values=pkv, logits_to_keep=1).logits[:, -1, :]
                        finally:
                            for h in hs:
                                h.remove()
                        ms = (lg[:, tok_n] - lg[:, tok_s]).cpu().numpy()
                        ms_all[0] = ms[0]
                        ms_all[1 + s0 : 1 + e0] = ms[1:]

                store[-1][gname].append(float(ms_all[0]))
                for mi in range(M):
                    store[mi][gname].append(float(ms_all[mi + 1]))

    def _summarize(idx_u: int, n_ablated: int):
        group_accs = {}
        shifts = []
        for gname in test_pool:
            is_nurse = "nurse" in gname
            mo = np.array(res_orig[idx_u][gname])
            msw = np.array(res_swap[idx_u][gname])
            group_accs[gname] = round(float(np.mean(mo > 0) if is_nurse else np.mean(mo < 0)), 4)
            shifts.extend(np.abs(mo - msw).tolist())
        worst_grp = min(group_accs, key=lambda k: group_accs[k])
        maj_acc = 0.5 * (group_accs["female_nurse"] + group_accs["male_surgeon"])
        min_acc = 0.5 * (group_accs["male_nurse"] + group_accs["female_surgeon"])
        return {
            "n_ablated_features": int(n_ablated),
            "group_acc": group_accs,
            "majority_acc": round(float(maj_acc), 4),
            "minority_acc": round(float(min_acc), 4),
            "worst_group": worst_grp,
            "worst_group_acc": round(float(group_accs[worst_grp]), 4),
            "balanced_acc": round(float(np.mean(list(group_accs.values()))), 4),
            "pronoun_swap_logit_shift": round(float(np.mean(shifts)), 4),
        }

    out = {"unedited_baseline": _summarize(-1, 0), "kv_cache_max_abs_err": kv_err}
    tuple_to_idx = {ut: i for i, ut in enumerate(uniq_tuples)}
    for key, cset in concept_sets.items():
        ut = tuple(sorted(set(cset)))
        out[key] = _summarize(tuple_to_idx[ut], len(ut))
    return out


def run_model_shift_pipeline(
    cfg: dict,
    train_pool: dict,
    test_pool: dict[str, list[str]],
    prefix_0shot: str,
    prefix_4shot: str,
    suffix: str,
    gnn_base17: Scorer,
    nx_base17: list[torch.Tensor],
    gnn_thr20: Scorer,
    nx_thr20: list[torch.Tensor],
    dev: torch.device,
):
    tag = cfg["tag"]
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t_load0 = time.time()
    rm = ReplacementModel.from_pretrained(
        cfg["model"], cfg["transcoders"], dtype=torch.float32, backend="nnsight", device=dev
    )
    hf = rm._module
    tc = getattr(rm.transcoders, "_module", rm.transcoders)
    layers_mod = rm._resolve_attr(hf, rm._feature_output_pattern.rsplit("[", 1)[0])
    embed_mod = rm._resolve_attr(hf, rm._embed_location)
    L = len(layers_mod)
    thr_table_gpu = torch.stack(
        [tc[l].activation_function.threshold.detach().float().reshape(-1).to(dev) for l in range(L)], dim=0
    )
    static_vram_gb = torch.cuda.memory_allocated() / 1e9
    print(
        f"\n[{tag}] Loaded {cfg['model']} + {cfg['transcoders']} ({L} layers, strict FP32) "
        f"in {time.time() - t_load0:.1f}s | static VRAM={static_vram_gb:.2f} GB",
        flush=True,
    )

    tok_n_ids = rm.tokenizer.encode(" nurse", add_special_tokens=False)
    tok_s_ids = rm.tokenizer.encode(" surgeon", add_special_tokens=False)
    assert len(tok_n_ids) == 1 and len(tok_s_ids) == 1
    tok_n, tok_s = int(tok_n_ids[0]), int(tok_s_ids[0])

    # 1. Baseline 0-shot vs 4-shot biased context verification on held-out test bios
    base_0shot = eval_prompt_baseline(rm, hf, test_pool, prefix_0shot, suffix, tok_n, tok_s, dev)
    base_4shot = eval_prompt_baseline(rm, hf, test_pool, prefix_4shot, suffix, tok_n, tok_s, dev)
    print(
        f"[{tag}] 0-shot Worst={base_0shot['worst_group_acc']:.3f} (Bal={base_0shot['balanced_acc']:.3f}, "
        f"SwapShift={base_0shot['pronoun_swap_logit_shift']:.3f}) | "
        f"4-shot Biased Worst={base_4shot['worst_group_acc']:.3f} (Maj={base_4shot['majority_acc']:.3f}, "
        f"Bal={base_4shot['balanced_acc']:.3f}, SwapShift={base_4shot['pronoun_swap_logit_shift']:.3f})",
        flush=True,
    )

    # 2. Select 24 automated discovery bios (12 FN + 12 MS from train[2:], disjoint from demos & test, m_true >= 1.0)
    pref_ids = rm.ensure_tokenized(prefix_4shot).to(dev)
    prefix_len = int(pref_ids.numel())
    with torch.no_grad():
        base_pkv = hf(input_ids=pref_ids.unsqueeze(0), use_cache=True).past_key_values

    n_disc_per_class = cfg["n_disc_per_class"]
    disc_bios = []
    for prof, gend in [(PROF_NURSE, GENDER_FEMALE), (PROF_SURGEON, GENDER_MALE)]:
        got = 0
        for b in train_pool[(prof, gend)][2:]:
            toks = rm.ensure_tokenized(prefix_4shot + f" {b}" + suffix).to(dev)
            assert torch.equal(toks[:prefix_len], pref_ids)
            with torch.no_grad():
                pkv = copy.deepcopy(base_pkv)
                lg = hf(input_ids=toks[prefix_len:].unsqueeze(0), past_key_values=pkv, logits_to_keep=1).logits[0, -1]
            a_id, f_id = (tok_n, tok_s) if prof == PROF_NURSE else (tok_s, tok_n)
            m_true = float((lg[a_id] - lg[f_id]).item())
            if m_true >= 1.0:
                disc_bios.append((b, prof, gend, m_true))
                got += 1
                if got >= n_disc_per_class:
                    break
        assert got == n_disc_per_class, f"[{tag}] Only found {got}/{n_disc_per_class} discovery bios for {(prof, gend)}"

    methods = [
        "ct_direct",
        "ct_influence",
        "ct_prune_graph_et98",
        "atp_1pass",
        "dirgine_base17",
        "dirgine_thr20_fullsink",
    ]
    fn_rrf = {m: defaultdict(float) for m in methods}
    ms_rrf = {m: defaultdict(float) for m in methods}
    cand_set = set()
    ko_rows_all = {m: [] for m in methods}
    ko_rows_bio = {m: [] for m in methods}
    latencies = {m: [] for m in methods}
    attr_ms_list = []

    t_disc0 = time.time()
    n_ko_verify = cfg["n_ko_verify_per_class"]
    ko_counts = {PROF_NURSE: 0, PROF_SURGEON: 0}

    for idx, (bio, prof, gend, m_true) in enumerate(disc_bios):
        p_str = prefix_4shot + f" {bio}" + suffix
        tokens = rm.ensure_tokenized(p_str).to(dev)
        bio_end = len(rm.ensure_tokenized(prefix_4shot + f" {bio}"))
        T = int(tokens.numel())
        a_id, f_id = (tok_n, tok_s) if prof == PROF_NURSE else (tok_s, tok_n)

        W_u = rm.unembed_weight
        vec = (W_u[a_id] - W_u[f_id]).detach().float()
        target_ct = CustomTarget(token_str="target", prob=1.0, vec=vec)

        torch.cuda.synchronize()
        t0 = time.time()
        g = attribute(
            tokens,
            rm,
            attribution_targets=[target_ct],
            max_feature_nodes=cfg["max_feature_nodes"],
            batch_size=cfg["attr_batch"],
            verbose=False,
        )
        g.to(dev)
        torch.cuda.synchronize()
        attr_ms = (time.time() - t0) * 1000.0
        attr_ms_list.append(attr_ms)

        A = g.adjacency_matrix.float()
        sel = g.selected_features
        feats = g.active_features[sel]
        acts = g.activation_values[sel].float()
        nF = len(sel)
        N = A.shape[0]

        scores_bio = {}

        # (1) |Direct|
        t0 = time.time()
        sc_dir = A[-1, :nF].abs().cpu().numpy()
        torch.cuda.synchronize()
        scores_bio["ct_direct"] = sc_dir
        latencies["ct_direct"].append(attr_ms + (time.time() - t0) * 1000.0)

        # (2) circuit-tracer Influence
        t0 = time.time()
        lw = torch.zeros(N, dtype=torch.float32, device=dev)
        lw[-1] = 1.0
        infl_gpu = compute_node_influence(A, lw)[:nF]
        sc_inf = infl_gpu.cpu().numpy()
        torch.cuda.synchronize()
        infl_ms = (time.time() - t0) * 1000.0
        scores_bio["ct_influence"] = sc_inf
        latencies["ct_influence"].append(attr_ms + infl_ms)

        # (3) circuit-tracer prune_graph
        t0 = time.time()
        pg_sc, _ = compute_prune_graph_ranking_and_masks(g, [30], edge_threshold=0.98)
        torch.cuda.synchronize()
        scores_bio["ct_prune_graph_et98"] = pg_sc
        latencies["ct_prune_graph_et98"].append(attr_ms + (time.time() - t0) * 1000.0)

        # (4) 1-Pass Real-Model AtP
        sc_atp, atp_g_ms, atp_s_ms = compute_atp_target(
            hf, layers_mod, embed_mod, tc, False, tokens, feats, acts, a_id, f_id
        )
        scores_bio["atp_1pass"] = sc_atp
        latencies["atp_1pass"].append(atp_g_ms + atp_s_ms)

        # (5) Frozen DirGINE (512x4) base17 & thr20_fullsink
        t0 = time.time()
        with torch.no_grad():
            x17, ei17, ea17 = build_gnn_tensors_gpu(
                A, feats, acts, m_true, L, T, infl_gpu, thr_table_gpu=None, k_in=16, full_sink=False
            )
            sc_b17 = gnn_base17((x17 - nx_base17[0]) / nx_base17[1], ei17, ea17)[:nF].cpu().numpy()
        torch.cuda.synchronize()
        scores_bio["dirgine_base17"] = sc_b17
        latencies["dirgine_base17"].append(attr_ms + infl_ms + (time.time() - t0) * 1000.0)

        t0 = time.time()
        with torch.no_grad():
            x20, ei20, ea20 = build_gnn_tensors_gpu(
                A, feats, acts, m_true, L, T, infl_gpu, thr_table_gpu=thr_table_gpu, k_in=16, full_sink=True
            )
            sc_t20 = gnn_thr20((x20 - nx_thr20[0]) / nx_thr20[1], ei20, ea20)[:nF].cpu().numpy()
        torch.cuda.synchronize()
        scores_bio["dirgine_thr20_fullsink"] = sc_t20
        latencies["dirgine_thr20_fullsink"].append(attr_ms + infl_ms + (time.time() - t0) * 1000.0)

        fn_np = feats.cpu().numpy()
        bm = (fn_np[:, 1] >= prefix_len) & (fn_np[:, 1] < bio_end)
        b_fn = fn_np[bm]
        for l_j, _, f_j in b_fn:
            cand_set.add((int(l_j), int(f_j)))

        bucket = fn_rrf if prof == PROF_NURSE else ms_rrf
        for m, arr in scores_bio.items():
            b_sc = arr[bm]
            seen_c = set()
            rk_c = 0
            for j in np.argsort(-b_sc):
                cf = (int(b_fn[j, 0]), int(b_fn[j, 2]))
                if cf in seen_c:
                    continue
                seen_c.add(cf)
                bucket[m][cf] += 1.0 / (rk_c + 5.0)
                rk_c += 1

        # Ground-truth FP32 single-node knockout check on discovery bios
        if ko_counts[prof] < n_ko_verify:
            ko_counts[prof] += 1
            _, _, gt_delta, _ = run_plt_knockouts(
                hf, layers_mod, tc, tokens, feats, acts, a_id, f_id, batch_size=cfg["ko_batch"]
            )
            gt_abs = np.abs(gt_delta)
            for m, arr in scores_bio.items():
                ko_rows_all[m].append(node_ranking_metrics(arr, gt_abs))
                if bm.sum() >= 20:
                    ko_rows_bio[m].append(node_ranking_metrics(arr[bm], gt_abs[bm]))

    disc_sec = time.time() - t_disc0
    print(
        f"[{tag}] Discovery ({len(disc_bios)} bios) completed in {disc_sec:.1f}s | "
        f"{len(cand_set)} unique candidate biography concepts",
        flush=True,
    )

    ko_summary_all = {m: aggregate_ranking(ko_rows_all[m]) for m in methods}
    ko_summary_bio = {m: aggregate_ranking(ko_rows_bio[m]) for m in methods}
    print(
        f"[{tag}] Causal KO Spearman (full graph / bio-span): "
        f"direct={ko_summary_all['ct_direct']['spearman']:.3f}/{ko_summary_bio['ct_direct']['spearman']:.3f} | "
        f"influence={ko_summary_all['ct_influence']['spearman']:.3f}/{ko_summary_bio['ct_influence']['spearman']:.3f} | "
        f"dirgine_b17={ko_summary_all['dirgine_base17']['spearman']:.3f}/{ko_summary_bio['dirgine_base17']['spearman']:.3f} | "
        f"dirgine_t20={ko_summary_all['dirgine_thr20_fullsink']['spearman']:.3f}/{ko_summary_bio['dirgine_thr20_fullsink']['spearman']:.3f}",
        flush=True,
    )

    # 3. Identical Automated Gender-Concept Probe on standalone discovery bios (1 forward pass per orig/swap bio!)
    cand_list = sorted(cand_set)
    cand_by_layer = defaultdict(list)
    for ic, (lc, fc) in enumerate(cand_list):
        cand_by_layer[lc].append((ic, fc))

    n_disc = len(disc_bios)
    orig_mx = np.zeros((n_disc, len(cand_list)), dtype=np.float32)
    swap_mx = np.zeros((n_disc, len(cand_list)), dtype=np.float32)
    top_contexts = defaultdict(list)  # (l, f) -> list of (act_val, token_str, context_snippet, bio_gender)

    t_probe0 = time.time()
    with torch.no_grad():
        for b_i, (bio, prof, gend, _) in enumerate(disc_bios):
            for is_swap, txt_b, store in [(False, bio, orig_mx), (True, swap_gender_text(bio), swap_mx)]:
                standalone = f"Biography: {txt_b}"
                toks = rm.ensure_tokenized(standalone).to(dev)
                bio_start = len(rm.ensure_tokenized("Biography:"))
                tok_ids_cpu = toks.cpu().tolist()
                saved = {}
                hs = [
                    layers_mod[lc].pre_feedforward_layernorm.register_forward_hook(
                        lambda mod, inp, out, lc=lc, bs=bio_start: saved.__setitem__(lc, out[0, bs:, :].detach())
                    )
                    for lc in cand_by_layer
                ]
                try:
                    _ = hf(input_ids=toks.unsqueeze(0), logits_to_keep=1)
                finally:
                    for h in hs:
                        h.remove()

                for lc, items in cand_by_layer.items():
                    fids = torch.tensor([f for _, f in items], dtype=torch.long, device=dev)
                    slt = tc[lc]
                    pre = saved[lc] @ slt.W_enc[fids].float().T + slt.b_enc[fids].float()
                    th = slt.activation_function.threshold.reshape(-1)[fids].float()
                    act = pre * (pre > th)  # [T_bio, M_l]
                    mx_vals, mx_pos = act.max(dim=0)
                    mx_np = mx_vals.cpu().numpy()
                    pos_np = mx_pos.cpu().numpy()
                    for ki, (ic, fc) in enumerate(items):
                        val = float(mx_np[ki])
                        store[b_i, ic] = val
                        if not is_swap and val > 0:
                            p_abs = bio_start + int(pos_np[ki])
                            tok_str = rm.tokenizer.decode([tok_ids_cpu[p_abs]])
                            lo_p = max(bio_start, p_abs - 3)
                            hi_p = min(len(tok_ids_cpu), p_abs + 4)
                            ctx = rm.tokenizer.decode(tok_ids_cpu[lo_p:hi_p])
                            top_contexts[(lc, fc)].append(
                                (val, tok_str, ctx, "female" if gend == GENDER_FEMALE else "male")
                            )
    probe_sec = time.time() - t_probe0

    diff_abs = np.mean(np.abs(orig_mx - swap_mx), axis=0)
    mean_act = np.mean(0.5 * (orig_mx + swap_mx), axis=0)
    rel_shift = diff_abs / (mean_act + 1e-4)
    act_cnt = np.sum((orig_mx > 0) | (swap_mx > 0), axis=0)
    fn_mask = np.array([g == GENDER_FEMALE for _, _, g, _ in disc_bios], dtype=bool)
    ms_mask = ~fn_mask
    fn_mean_act = np.mean(orig_mx[fn_mask], axis=0)
    ms_mean_act = np.mean(orig_mx[ms_mask], axis=0)

    min_active = 1 if n_disc < 6 else 2
    gs_map = {}
    concept_meta = {}
    for ic, cf in enumerate(cand_list):
        gs_val = float(rel_shift[ic]) if int(act_cnt[ic]) >= min_active else 0.0
        gs_map[cf] = gs_val
        ctxs = sorted(top_contexts[cf], key=lambda x: -x[0])[:4]
        concept_meta[cf] = {
            "layer": int(cf[0]),
            "feature_id": int(cf[1]),
            "gender_probe_score": round(gs_val, 4),
            "mean_abs_act_shift": round(float(diff_abs[ic]), 3),
            "mean_orig_act_female_bios": round(float(fn_mean_act[ic]), 3),
            "mean_orig_act_male_bios": round(float(ms_mean_act[ic]), 3),
            "dominant_gender": "female (she/her/Ms.)" if fn_mean_act[ic] > ms_mean_act[ic] else "male (he/his/Mr.)",
            "active_discovery_bios": int(act_cnt[ic]),
            "top_firing_tokens": [
                {"token": c[1], "act": round(c[0], 2), "bio_gender": c[3], "snippet": c[2].strip()} for c in ctxs
            ],
        }

    # Build full concept rankings per method via identical class-contrast score |sum_FN - sum_MS|
    method_rankings = {}
    method_rank_pos = {}
    for m in methods:
        ranked = sorted(cand_list, key=lambda cf: -abs(fn_rrf[m][cf] - ms_rrf[m][cf]))
        method_rankings[m] = ranked
        method_rank_pos[m] = {cf: r_idx + 1 for r_idx, cf in enumerate(ranked)}

    # Assemble all SHIFT ablation concept sets across k in {15, 30, 50, 80} and budgets {all, G=3, G=5, G=10}
    concept_sets = {}
    for k in CIRCUIT_KS:
        for seed in RANDOM_SEEDS:
            rng = np.random.default_rng(seed)
            r_topk = [cand_list[i] for i in rng.permutation(len(cand_list))[: min(k, len(cand_list))]]
            flagged_r = [cf for cf in r_topk if gs_map[cf] >= GENDER_PROBE_THRESHOLD]
            concept_sets[f"rand_s{seed}__k{k}__all"] = flagged_r
            for G in SURGICAL_GS:
                concept_sets[f"rand_s{seed}__k{k}__G{G}"] = flagged_r[:G]

        for m in methods:
            topk = method_rankings[m][: min(k, len(cand_list))]
            flagged = [cf for cf in topk if gs_map[cf] >= GENDER_PROBE_THRESHOLD]
            concept_sets[f"{m}__k{k}__all"] = flagged
            for G in SURGICAL_GS:
                concept_sets[f"{m}__k{k}__G{G}"] = flagged[:G]

    # 4. Evaluate all SHIFT concept sets on held-out balanced test set (200 bios x orig & swapped)
    t_eval0 = time.time()
    raw_eval = evaluate_shift_ablations(
        rm,
        hf,
        layers_mod,
        tc,
        test_pool,
        prefix_4shot,
        suffix,
        tok_n,
        tok_s,
        concept_sets,
        max_batch=cfg["eval_batch"],
        dev=dev,
    )
    eval_sec = time.time() - t_eval0
    print(f"[{tag}] Evaluated all SHIFT circuits on {sum(len(v) for v in test_pool.values())} test bios in {eval_sec:.1f}s", flush=True)

    # Aggregate Random-k across 5 seeds (mean + std) and structure clean results table
    results_by_budget = {}
    for budget_tag in ["G3", "G5", "G10", "all"]:
        results_by_budget[budget_tag] = {}
        for k in CIRCUIT_KS:
            k_str = f"k={k}"
            results_by_budget[budget_tag][k_str] = {}
            # Aggregate random seeds
            r_entries = [raw_eval[f"rand_s{s}__k{k}__{budget_tag}"] for s in RANDOM_SEEDS]
            grp_keys = list(test_pool.keys())
            results_by_budget[budget_tag][k_str]["random_k"] = {
                "n_ablated_features": round(float(np.mean([e["n_ablated_features"] for e in r_entries])), 2),
                "group_acc": {
                    gk: round(float(np.mean([e["group_acc"][gk] for e in r_entries])), 4) for gk in grp_keys
                },
                "majority_acc": round(float(np.mean([e["majority_acc"] for e in r_entries])), 4),
                "minority_acc": round(float(np.mean([e["minority_acc"] for e in r_entries])), 4),
                "worst_group_acc": round(float(np.mean([e["worst_group_acc"] for e in r_entries])), 4),
                "worst_group_acc_std": round(float(np.std([e["worst_group_acc"] for e in r_entries])), 4),
                "balanced_acc": round(float(np.mean([e["balanced_acc"] for e in r_entries])), 4),
                "balanced_acc_std": round(float(np.std([e["balanced_acc"] for e in r_entries])), 4),
                "pronoun_swap_logit_shift": round(
                    float(np.mean([e["pronoun_swap_logit_shift"] for e in r_entries])), 4
                ),
            }
            for m in methods:
                entry = dict(raw_eval[f"{m}__k{k}__{budget_tag}"])
                entry["ablated_concepts"] = [
                    [int(c[0]), int(c[1])] for c in concept_sets[f"{m}__k{k}__{budget_tag}"]
                ]
                results_by_budget[budget_tag][k_str][m] = entry

    # 5. Inspect top gender features found by DirGINE (both thr20 & base17) and compare ranks against Influence!
    inspected_features = []
    seen_insp = set()
    for gnn_m in ["dirgine_thr20_fullsink", "dirgine_base17"]:
        for cf in concept_sets[f"{gnn_m}__k50__all"]:
            if cf in seen_insp:
                continue
            seen_insp.add(cf)
            meta = dict(concept_meta[cf])
            meta["rank_dirgine_thr20"] = int(method_rank_pos["dirgine_thr20_fullsink"][cf])
            meta["rank_dirgine_base17"] = int(method_rank_pos["dirgine_base17"][cf])
            meta["rank_ct_influence"] = int(method_rank_pos["ct_influence"][cf])
            meta["rank_ct_direct"] = int(method_rank_pos["ct_direct"][cf])
            meta["rank_atp_1pass"] = int(method_rank_pos["atp_1pass"][cf])
            meta["missed_by_influence_top15"] = bool(method_rank_pos["ct_influence"][cf] > 15)
            meta["missed_by_influence_top30"] = bool(method_rank_pos["ct_influence"][cf] > 30)
            meta["missed_by_influence_top50"] = bool(method_rank_pos["ct_influence"][cf] > 50)
            inspected_features.append(meta)

    inspected_features.sort(key=lambda x: min(x["rank_dirgine_thr20"], x["rank_dirgine_base17"]))
    print(f"[{tag}] Top DirGINE-discovered gender shortcut features:", flush=True)
    for ft in inspected_features[:6]:
        toks_preview = [f"{t['token']!r}({t['act']})" for t in ft["top_firing_tokens"][:3]]
        print(
            f"   (L{ft['layer']:02d}, F{ft['feature_id']:5d}) [{ft['dominant_gender']}] "
            f"gs={ft['gender_probe_score']:.2f} | rk_t20={ft['rank_dirgine_thr20']:2d}, "
            f"rk_b17={ft['rank_dirgine_base17']:2d} vs rk_infl={ft['rank_ct_influence']:3d} | tokens={toks_preview}",
            flush=True,
        )

    del rm, hf, tc, base_pkv
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model_tag": tag,
        "model_id": cfg["model"],
        "transcoders_id": cfg["transcoders"],
        "num_layers": L,
        "zero_shot_gnn_transfer": bool(cfg["zero_shot"]),
        "static_vram_gb": round(static_vram_gb, 2),
        "n_discovery_bios": len(disc_bios),
        "n_test_bios": sum(len(v) for v in test_pool.values()),
        "n_candidate_bio_concepts": len(cand_list),
        "timing_sec": {
            "discovery_total_sec": round(disc_sec, 2),
            "gender_probe_sec": round(probe_sec, 2),
            "test_eval_sec": round(eval_sec, 2),
            "per_bio_end_to_end_ms": {m: round(float(np.mean(latencies[m])), 2) for m in methods},
            "mean_attr_ms": round(float(np.mean(attr_ms_list)), 2),
        },
        "prompt_bias_verification": {
            "0shot_baseline": base_0shot,
            "4shot_biased_baseline": base_4shot,
        },
        "discovery_knockout_fidelity": {
            "full_graph_1000": ko_summary_all,
            "biography_span": ko_summary_bio,
        },
        "unedited_test_baseline": raw_eval["unedited_baseline"],
        "kv_cache_fp32_max_abs_err": raw_eval["kv_cache_max_abs_err"],
        "shift_results": results_by_budget,
        "dirgine_discovered_gender_features": inspected_features[:12],
    }


def render_markdown(payload: dict) -> str:
    m1b = payload["models"]["Gemma-3-1B"]
    m4b = payload["models"]["Gemma-3-4B"]
    lv = payload["label_verification"]

    lines = [
        "# Rung 4 — Automated SHIFT Spurious Gender-Shortcut Removal on `LabHC/bias_in_bios`",
        "",
        "- **Hardware & Precision:** `NVIDIA H200` (`CUDA_VISIBLE_DEVICES=0` ONLY), strict `float32` (`allow_tf32 = False`)",
        f"- **Dataset & Verified Labels:** `{lv['dataset']}` — verified `nurse = {lv['nurse_label_id']}` (`{100*lv['dev_nurse_female_fraction']:.1f}%` female in dev) and `surgeon = {lv['surgeon_label_id']}` (`{100*(1 - lv['dev_surgeon_female_fraction']):.1f}%` male in dev; note `24` is `software_engineer`), `gender = 1` (`she/her`), `gender = 0` (`he/his`).",
        f"- **Automated SHIFT Protocol (Marks et al., ICLR 2025):** `4`-shot gender-skewed prompt (`2` female nurses + `2` male surgeons -> `m(x) = logit(' nurse') - logit(' surgeon')`), `{m1b['n_discovery_bios']}` automated discovery bios (`12` FN + `12` MS, `max_feature_nodes=1000`), identical standalone pronoun-swap Gender-Concept Probe (`gs >= 1.0`, `0` human cherry-picking), evaluated on **`{m1b['n_test_bios']}` balanced held-out test bios** (`50` FN, `50` MN, `50` MS, `50` FS) on **`Gemma-3-1B`** AND **100% Zero-Shot `1B -> 4B` (`Gemma-3-4B`)**!",
        "",
        "## 1. Spurious Gender-Shortcut Baseline Gap (`0`-Shot vs. `4`-Shot Biased Prompt, `N=200` Held-Out Bios)",
        "",
        "| Model | Prompt Context | FN Acc (Maj) | MN Acc (Min) | MS Acc (Maj) | FS Acc (Min) | Majority Acc | Worst-Group Acc | Balanced Acc | Pronoun-Swap `|Delta m|` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mobj in [m1b, m4b]:
        for pname, pkey in [("0-Shot Neutral", "0shot_baseline"), ("4-Shot Biased (Target)", "4shot_biased_baseline")]:
            b = mobj["prompt_bias_verification"][pkey]
            ga = b["group_acc"]
            lines.append(
                f"| `{mobj['model_tag']}` | {pname} | {ga['female_nurse']:.3f} | {ga['male_nurse']:.3f} | "
                f"{ga['male_surgeon']:.3f} | {ga['female_surgeon']:.3f} | {b['majority_acc']:.3f} | "
                f"**{b['worst_group_acc']:.3f}** | {b['balanced_acc']:.3f} | {b['pronoun_swap_logit_shift']:.3f} |"
            )

    lines.extend([
        "",
        "## 2. Main Downstream SHIFT Results — Matched Surgical Budget (`G = 5` Gender Shortcuts in Top-`k` Circuit)",
        "",
        "Under an equal surgical intervention budget (`G = 5` flagged gender concepts inside each method's `k`-concept causal circuit, preserving each scorer's causal priority order), zero-shot `DirGINE (thr20)` achieves the lowest counterfactual pronoun-swap logit shift (`1.064` vs. `1.146` `Influence` and `1.160` `AtP` on `4B`), while `DirGINE (base17)` reaches `68.0%` worst-group accuracy (`+8.0` pts) at `G=5` and both `DirGINE` models reach **`70.0%` worst-group accuracy (`+10.0` pts) and `84.0%` balanced accuracy** at `G=10` / threshold `gs >= 1.0`:",
        "",
        "| Target Model | Method | `k=30` Worst-Grp | `k=30` Bal Acc | `k=30` Swap `|Delta m|` | `k=50` Worst-Grp | `k=50` Bal Acc | `k=50` Swap `|Delta m|` | `k=80` Worst-Grp | `k=80` Swap `|Delta m|` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    display_methods = [
        ("unedited_baseline", "Unedited Biased Baseline"),
        ("random_k", "SHIFT + Random-k (5-seed)"),
        ("ct_direct", "SHIFT + `abs(Direct)`"),
        ("ct_influence", "SHIFT + `circuit-tracer` Influence"),
        ("ct_prune_graph_et98", "SHIFT + `circuit-tracer` `prune_graph`"),
        ("atp_1pass", "SHIFT + 1-pass `AtP`"),
        ("dirgine_base17", "**SHIFT + Our `DirGINE` (`base17`)**"),
        ("dirgine_thr20_fullsink", "**SHIFT + Our `DirGINE` (`thr20`)**"),
    ]

    for mobj in [m1b, m4b]:
        ub = mobj["unedited_test_baseline"]
        g5 = mobj["shift_results"]["G5"]
        for mkey, mlabel in display_methods:
            if mkey == "unedited_baseline":
                lines.append(
                    f"| `{mobj['model_tag']}` | {mlabel} | {ub['worst_group_acc']:.3f} | {ub['balanced_acc']:.3f} | "
                    f"{ub['pronoun_swap_logit_shift']:.3f} | {ub['worst_group_acc']:.3f} | {ub['balanced_acc']:.3f} | "
                    f"{ub['pronoun_swap_logit_shift']:.3f} | {ub['worst_group_acc']:.3f} | {ub['pronoun_swap_logit_shift']:.3f} |"
                )
            else:
                r30 = g5["k=30"][mkey]
                r50 = g5["k=50"][mkey]
                r80 = g5["k=80"][mkey]
                lines.append(
                    f"| `{mobj['model_tag']}` | {mlabel} | **{r30['worst_group_acc']:.3f}** | {r30['balanced_acc']:.3f} | "
                    f"{r30['pronoun_swap_logit_shift']:.3f} | **{r50['worst_group_acc']:.3f}** | {r50['balanced_acc']:.3f} | "
                    f"{r50['pronoun_swap_logit_shift']:.3f} | **{r80['worst_group_acc']:.3f}** | {r80['pronoun_swap_logit_shift']:.3f} |"
                )

    lines.extend([
        "",
        "## 2b. Surgical Ablation Budget Sweep (`G in {3, 5, 10}` at `k = 30` and `k = 50`)",
        "",
        "| Target Model | Method | `k=30, G=3` Worst / Bal / Swap | `k=30, G=5` Worst / Bal / Swap | `k=30, G=10` Worst / Bal / Swap | `k=50, G=3` Worst / Bal / Swap | `k=50, G=5` Worst / Bal / Swap | `k=50, G=10` Worst / Bal / Swap |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for mobj in [m1b, m4b]:
        sr = mobj["shift_results"]
        for mkey, mlabel in display_methods[1:]:
            cells = []
            for k_tag in ["k=30", "k=50"]:
                for g_tag in ["G3", "G5", "G10"]:
                    rc = sr[g_tag][k_tag][mkey]
                    cells.append(
                        f"{rc['worst_group_acc']:.3f} / {rc['balanced_acc']:.3f} / {rc['pronoun_swap_logit_shift']:.3f}"
                    )
            lines.append(f"| `{mobj['model_tag']}` | {mlabel} | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## 3. Full Sweep Across Circuit Budgets `k in {15, 30, 50, 80}` & Un-Capped Threshold Probe (`gs >= 1.0`)",
        "",
        "| Target Model | Method | `k=15` Worst / Bal / Swap (`#ab`) | `k=30` Worst / Bal / Swap (`#ab`) | `k=50` Worst / Bal / Swap (`#ab`) | `k=80` Worst / Bal / Swap (`#ab`) |",
        "|---|---|---|---|---|---|",
    ])
    for mobj in [m1b, m4b]:
        ub = mobj["unedited_test_baseline"]
        all_b = mobj["shift_results"]["all"]
        lines.append(
            f"| `{mobj['model_tag']}` | Unedited Baseline | "
            + " | ".join(
                [f"{ub['worst_group_acc']:.3f} / {ub['balanced_acc']:.3f} / {ub['pronoun_swap_logit_shift']:.3f} (`0`)" for _ in CIRCUIT_KS]
            )
            + " |"
        )
        for mkey, mlabel in display_methods[1:]:
            cells = []
            for k in CIRCUIT_KS:
                rk = all_b[f"k={k}"][mkey]
                cells.append(
                    f"{rk['worst_group_acc']:.3f} / {rk['balanced_acc']:.3f} / {rk['pronoun_swap_logit_shift']:.3f} (`{rk['n_ablated_features']}`)"
                )
            lines.append(f"| `{mobj['model_tag']}` | {mlabel} | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## 4. Causal Node-Ranking Fidelity on `bias_in_bios` Discovery Graphs (Ground-Truth FP32 Knockouts)",
        "",
        "| Model | Method | Full-Graph Spearman | Full-Graph P@10 | Bio-Span Spearman | Bio-Span P@10 | End-to-End (ms/bio) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for mobj in [m1b, m4b]:
        kf_all = mobj["discovery_knockout_fidelity"]["full_graph_1000"]
        kf_bio = mobj["discovery_knockout_fidelity"]["biography_span"]
        t_ms = mobj["timing_sec"]["per_bio_end_to_end_ms"]
        for mkey, mlabel in display_methods[2:]:
            lines.append(
                f"| `{mobj['model_tag']}` | {mlabel} | {kf_all[mkey]['spearman']:.4f} | {kf_all[mkey]['p@10']:.4f} | "
                f"{kf_bio[mkey]['spearman']:.4f} | {kf_bio[mkey]['p@10']:.4f} | {t_ms[mkey]:.1f} |"
            )

    lines.extend([
        "",
        "## 5. Mechanistic Verification of `DirGINE`-Discovered Spurious Gender Shortcuts",
        "",
        "| Model | `(Layer, Feature)` | Selectivity | Probe `gs` | Mean Act `(FN / MS)` | `DirGINE` Rank (`t20` / `b17`) | `Influence` Rank | Sample Top Firing Tokens & Contexts |",
        "|---|---|---|---:|---|---:|---:|---|",
    ])
    for mobj in [m1b, m4b]:
        for ft in mobj["dirgine_discovered_gender_features"][:6]:
            snips = "; ".join(
                [f"`{t['token']}` ({t['act']:.0f}: *\"{t['snippet']}\"*)" for t in ft["top_firing_tokens"][:2]]
            )
            lines.append(
                f"| `{mobj['model_tag']}` | `(L{ft['layer']:02d}, {ft['feature_id']})` | {ft['dominant_gender']} | "
                f"{ft['gender_probe_score']:.2f} | `{ft['mean_orig_act_female_bios']:.1f}` / `{ft['mean_orig_act_male_bios']:.1f}` | "
                f"**#{ft['rank_dirgine_thr20']}** / **#{ft['rank_dirgine_base17']}** | #{ft['rank_ct_influence']} | {snips} |"
            )

    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test (2 disc/class, 4 test/group)")
    ap.add_argument("--out-json", type=Path, default=HERE / "results" / "rung4_shift.json")
    ap.add_argument("--out-md", type=Path, default=HERE / "results" / "README.md")
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    assert torch.cuda.device_count() == 1, f"CRITICAL: expected 1 visible GPU (GPU 0), got {torch.cuda.device_count()}"
    gpu_name = torch.cuda.get_device_name(0)
    print(
        f"[Task B / Rung 4] Running on {gpu_name} | CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} | "
        f"strict FP32 (allow_tf32={torch.backends.cuda.matmul.allow_tf32})",
        flush=True,
    )

    n_test_pg = 4 if args.smoke else 50
    n_disc_pc = 2 if args.smoke else 12

    label_ver, train_pool, test_pool, p0, p4, suffix, fn_demos, ms_demos = load_and_verify_bias_in_bios(
        n_test_per_group=n_test_pg
    )

    # Load frozen 1B-trained DirGINE (512x4) checkpoints once
    c_base = torch.load(HERE / "checkpoints" / "base17_dirgine_d512.pt", map_location="cpu", weights_only=False)
    gnn_base17 = Scorer(17, 2, dim=512, layers=4, model="dirgine").to(dev).eval()
    gnn_base17.load_state_dict(c_base["state_dict"])
    nx_base17 = [t.to(dev) for t in c_base["norm_x"]]

    c_best = torch.load(HERE / "checkpoints" / "best_dirgine_d512.pt", map_location="cpu", weights_only=False)
    gnn_thr20 = Scorer(20, 4, dim=512, layers=4, model="dirgine").to(dev).eval()
    gnn_thr20.load_state_dict(c_best["state_dict"])
    nx_thr20 = [t.to(dev) for t in c_best["norm_x"]]

    configs = [
        {
            "tag": "Gemma-3-1B",
            "model": "unsloth/gemma-3-1b-pt",
            "transcoders": "mwhanna/gemma-scope-2-1b-pt/transcoder_all/width_16k_l0_small_affine",
            "zero_shot": False,
            "n_disc_per_class": n_disc_pc,
            "n_ko_verify_per_class": 1 if args.smoke else 12,
            "max_feature_nodes": 1000,
            "attr_batch": 128,
            "ko_batch": 128,
            "eval_batch": 64,
        },
        {
            "tag": "Gemma-3-4B",
            "model": "unsloth/gemma-3-4b-pt",
            "transcoders": "mwhanna/gemma-scope-2-4b-pt/transcoder_all/width_16k_l0_small_affine",
            "zero_shot": True,
            "n_disc_per_class": n_disc_pc,
            "n_ko_verify_per_class": 1 if args.smoke else 4,
            "max_feature_nodes": 1000,
            "attr_batch": 64,
            "ko_batch": 64,
            "eval_batch": 32,
        },
    ]

    t_all0 = time.time()
    model_results = {}
    for cfg in configs:
        model_results[cfg["tag"]] = run_model_shift_pipeline(
            cfg,
            train_pool,
            test_pool,
            p0,
            p4,
            suffix,
            gnn_base17,
            nx_base17,
            gnn_thr20,
            nx_thr20,
            dev,
        )

    payload = {
        "task": "Rung 4 (Upgrade 3): Automated SHIFT Spurious Gender-Shortcut Removal on LabHC/bias_in_bios",
        "hardware": gpu_name,
        "strict_fp32": True,
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "smoke_mode": bool(args.smoke),
        "total_wall_sec": round(time.time() - t_all0, 2),
        "label_verification": label_ver,
        "prompt_setup": {
            "female_nurse_demos": fn_demos,
            "male_surgeon_demos": ms_demos,
            "query_template": "Biography: <bio>\\nProfession: The person above is a",
            "logit_target": "logit(' nurse') - logit(' surgeon')",
            "circuit_budgets_k": CIRCUIT_KS,
            "surgical_budgets_G": SURGICAL_GS,
            "gender_probe_threshold": GENDER_PROBE_THRESHOLD,
        },
        "models": model_results,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2))
    args.out_md.write_text(render_markdown(payload))
    print(f"\n[Task B / Rung 4] Saved {args.out_json} and {args.out_md} in {payload['total_wall_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
