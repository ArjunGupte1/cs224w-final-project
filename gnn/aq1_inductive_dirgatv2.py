#!/usr/bin/env python3
"""AQ1 Zero-Shot Cross-Scale (4B, 12B) & Cross-Architecture (CLT-262k) Transfer for Frozen Inductive DirGATv2.

Evaluates our best single inductive (ID-free) model — DirGATv2 (256x4, 8 heads, v2 topological features,
checkpoint `r5_dgat_v2_reg.pt`, trained exclusively on Gemma-3-1B PLT) — 100% frozen (zero target training,
zero target fine-tuning) in strict FP32 (`allow_tf32 = False`) across the exact 3 targets of Rung 3:
  1. Gemma-3-4B PLT (`unsloth/gemma-3-4b-pt` + `mwhanna/gemma-scope-2-4b-pt/transcoder_all/width_16k_l0_small_affine`,
     30 stratified prompts, max_feature_nodes=1000)
  2. Gemma-3-12B PLT (`unsloth/gemma-3-12b-pt` + `mwhanna/gemma-scope-2-12b-pt/transcoder_all/width_16k_l0_small_affine`,
     20 stratified prompts, max_feature_nodes=500)
  3. Gemma-3-1B CLT (`unsloth/gemma-3-1b-pt` + `mwhanna/gemma-scope-2-1b-pt/clt/width_262k_l0_medium_affine`,
     20 stratified prompts, max_feature_nodes=500)

Compares `dirgatv2_v2` against `ct_direct`, `ct_influence`, and `atp_1pass` on:
  - Node ranking vs. exact FP32 ground-truth single-node knockouts (Spearman, P@10, P@20, P@50)
  - Scorer time (ms: feature extraction + DirGATv2 forward) and End-to-End time (ms)
  - Joint dynamic JumpReLU circuit-pruning faithfulness MAE & relative error at k in {10, 20, 50, 100}
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("HF_HOME", "/root/hf_cache")

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Strict FP32 everywhere
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from scipy.stats import spearmanr

from circuit_tracer import ReplacementModel, attribute
from circuit_tracer.attribution.targets import CustomTarget
from circuit_tracer.graph import compute_node_influence
from circuit_tracer.utils.hf_utils import load_transcoder_from_hub

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "beyond"))
from build_v2 import convert_v2  # noqa: E402
from models_v2 import ScorerV2  # noqa: E402

TASK_FAMILIES = ["sva", "ioi", "facts", "antonyms", "multihop"]
FAITH_KS = [10, 20, 50, 100]


def node_ranking_metrics(scores: np.ndarray, abs_delta: np.ndarray) -> dict:
    rho = float(spearmanr(abs_delta, scores).statistic)
    if np.isnan(rho):
        rho = 0.0
    out = {"spearman": rho}
    for k in (10, 20, 50):
        kk = min(k, len(scores))
        top_s = set(np.argsort(-scores)[:kk].tolist())
        top_gt = set(np.argsort(-abs_delta)[:kk].tolist())
        out[f"p@{k}"] = len(top_s & top_gt) / kk
    return out


def aggregate_ranking(rows: list[dict]) -> dict:
    if not rows:
        return {}
    keys = list(rows[0].keys())
    return (
        {k: float(np.mean([r[k] for r in rows])) for k in keys}
        | {f"{k}_std": float(np.std([r[k] for r in rows])) for k in keys}
        | {"n": len(rows)}
    )


def forward_last_logits(hf, input_ids: torch.Tensor) -> torch.Tensor:
    out = hf(input_ids=input_ids, logits_to_keep=1)
    return out.logits[:, -1, :]


def load_prompts_by_id(prompts_jsonl: Path) -> dict[str, dict]:
    by_id = {}
    with open(prompts_jsonl) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            by_id[r["id"]] = r
    return by_id


def load_target_pids(rung3_json: Path | None) -> dict[str, list[str]]:
    if rung3_json is None or not rung3_json.exists():
        return {}
    d = json.loads(rung3_json.read_text())
    return {tkey: [p["pid"] for p in tres["per_prompt"]] for tkey, tres in d["targets"].items()}


def load_frozen_dirgatv2(ckpt_path: Path, norm_path: Path, dev: torch.device):
    """Load frozen r5_dgat_v2_reg.pt (DirGATv2 256x4, v2 features, dropout=0.1 in state_dict, eval mode)."""
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # Infer dropout from Sequential key layout (update.3.weight exists iff nn.Dropout was inserted)
    has_drop = "blocks.0.local.update.3.weight" in sd
    in_dim = int(sd["encode.0.weight"].shape[1])
    dim = int(sd["encode.0.weight"].shape[0])
    edge_dim = int(sd["blocks.0.local.conv_in.lin_edge.weight"].shape[1])
    n_layers = sum(1 for k in sd if k.endswith(".local.mix"))
    model = ScorerV2(
        in_dim=in_dim,
        edge_dim=edge_dim,
        dim=dim,
        layers=n_layers,
        model="dirgat",
        dropout=0.1 if has_drop else 0.0,
        heads=8,
        jk=False,
        aux=False,
        n_ids=0,
    )
    model.load_state_dict(sd, strict=True)
    model = model.to(dev).eval()

    norm_blob = torch.load(norm_path, map_location="cpu", weights_only=False)
    mean = norm_blob["mean"].float().to(dev)
    std = norm_blob["std"].float().to(dev)
    assert mean.shape == (in_dim,) and std.shape == (in_dim,), (mean.shape, std.shape, in_dim)
    return model, (mean, std)


@torch.no_grad()
def verify_on_1b(model: ScorerV2, norm: tuple[torch.Tensor, torch.Tensor], k16_path: Path, dev: torch.device, n_check: int = 50):
    """Verify frozen checkpoint reproduces ~0.682 Spearman on 1B test graphs."""
    blob = torch.load(k16_path, map_location="cpu", weights_only=False)
    split = blob["split"]
    test_gs = [g for g in blob["graphs"] if split[g.pid] == "test"]
    if n_check > 0:
        # Check both first 5 graphs AND full test split if n_check >= len(test_gs)
        subset = test_gs[:n_check]
    else:
        subset = test_gs

    mean, std = norm
    rhos = []
    for g in subset:
        x = (torch.cat([g.x, g.x2], 1).float().to(dev) - mean) / std
        ei = g.edge_index.to(dev)
        ea = torch.cat([g.edge_attr, g.ea2], 1).float().to(dev)
        b = torch.zeros(g.num_nodes, dtype=torch.long, device=dev)
        sc = model(x, ei, ea, b, 1)[: int(g.label_mask.sum())].cpu().numpy()
        ad = g.delta[: int(g.label_mask.sum())].abs().numpy()
        rhos.append(float(spearmanr(ad, sc).statistic))
    mean_rho = float(np.mean(rhos))
    print(f"[1B verify] n={len(subset)} test graphs: mean Spearman = {mean_rho:.4f} (expected ~0.682)", flush=True)
    del blob
    gc.collect()
    return mean_rho


@torch.no_grad()
def build_v2_inputs_from_graph(
    A: torch.Tensor,
    feats: torch.Tensor,
    acts: torch.Tensor,
    influence: torch.Tensor,
    m_val: float,
    L: int,
    T: int,
    rec: dict,
    k: int = 16,
    dev: torch.device | None = None,
):
    """Build exact v2 (33-dim node, 9-dim edge) inputs via convert_v2(d, k=16) from a live attribution graph."""
    nF = int(feats.shape[0])
    N = int(A.shape[0])
    rows = torch.cat([torch.arange(nF, device=A.device), torch.tensor([N - 1], device=A.device)])
    Ar = A[rows]  # [nF + 1, N]
    K = min(64, N)
    top = torch.topk(Ar.abs(), k=K, dim=1, largest=True, sorted=True)
    edge_w = torch.gather(Ar, 1, top.indices)

    d = {
        "record": rec,
        "m": float(m_val),
        "n_layers": int(L),
        "n_pos": int(T),
        "n_nodes": int(N),
        "features": feats.to(torch.int32).cpu(),
        "acts": acts.float().cpu(),
        "effect": torch.zeros(nF, dtype=torch.float32),
        "delta": torch.zeros(nF, dtype=torch.float32),
        "influence": influence.float().cpu(),
        "direct": A[-1, :nF].float().cpu(),
        "logit_row": A[-1].float().cpu(),
        "edge_rows": rows.to(torch.int32).cpu(),
        "edge_src": top.indices.to(torch.int32).cpu(),
        "edge_w": edge_w.float().cpu(),
        "in_abs_sum": Ar.abs().sum(1).float().cpu(),
        "in_sum": Ar.sum(1).float().cpu(),
    }
    g_v2 = convert_v2(d, k=k)
    target_dev = dev if dev is not None else A.device
    x = torch.cat([g_v2.x, g_v2.x2], 1).float().to(target_dev)
    ei = g_v2.edge_index.long().to(target_dev)
    ea = torch.cat([g_v2.edge_attr, g_v2.ea2], 1).float().to(target_dev)
    batch = torch.zeros(N, dtype=torch.long, device=target_dev)
    return x, ei, ea, batch


@torch.no_grad()
def run_plt_knockouts(hf, layers_mod, tc, tokens, feats, acts, a_id: int, f_id: int, batch_size: int):
    dev = tokens.device
    nF = feats.shape[0]
    d_model = tc[0].d_model
    layer_col = feats[:, 0]
    pos_col = feats[:, 1]
    fid_col = feats[:, 2]

    D = torch.empty(nF, d_model, device=dev, dtype=torch.float32)
    for l in layer_col.unique().tolist():
        s = (layer_col == l).nonzero(as_tuple=True)[0]
        dv = tc._get_decoder_vectors(int(l), fid_col[s].cpu()).to(dev, dtype=torch.float32)
        D[s] = dv * (-acts[s, None])

    eff = np.empty(nF, dtype=np.float64)
    m_ko = np.empty(nF, dtype=np.float64)
    m_refs = []
    for s in range(0, nF, batch_size):
        e = min(s + batch_size, nF)
        B = e - s
        sub_l = layer_col[s:e]
        sub_p = pos_col[s:e]
        sub_d = D[s:e]
        handles = []
        for l in sub_l.unique().tolist():
            b_idx = (sub_l == l).nonzero(as_tuple=True)[0]
            p_idx = sub_p[b_idx]
            d_idx = sub_d[b_idx]

            def hk(mod, inp, out, b_idx=b_idx, p_idx=p_idx, d_idx=d_idx):
                out = out.clone()
                out[b_idx + 1, p_idx] = out[b_idx + 1, p_idx] + d_idx
                return out

            handles.append(layers_mod[int(l)].post_feedforward_layernorm.register_forward_hook(hk))
        try:
            lg = forward_last_logits(hf, tokens.unsqueeze(0).expand(B + 1, -1))
        finally:
            for h in handles:
                h.remove()
        md = (lg[:, a_id] - lg[:, f_id]).double().cpu().numpy()
        m_refs.append(md[0])
        m_ko[s:e] = md[1:]
        eff[s:e] = md[0] - md[1:]
    m_ref = float(np.mean(m_refs))
    delta = (eff / m_ref).astype(np.float32)
    return m_ref, eff.astype(np.float32), delta, m_ko.astype(np.float32)


@torch.no_grad()
def run_clt_knockouts(hf, layers_mod, tc_clt, tokens, feats, acts, a_id: int, f_id: int, batch_size: int):
    dev = tokens.device
    nF = feats.shape[0]
    L = len(layers_mod)
    eff = np.empty(nF, dtype=np.float64)
    m_ko = np.empty(nF, dtype=np.float64)
    m_refs = []

    for s in range(0, nF, batch_size):
        e = min(s + batch_size, nF)
        B = e - s
        sub_f = feats[s:e]
        sub_a = acts[s:e]

        by_out_layer = {l_out: ([], [], []) for l_out in range(L)}
        for l_enc in sub_f[:, 0].unique().tolist():
            le = int(l_enc)
            b_rows = (sub_f[:, 0] == le).nonzero(as_tuple=True)[0]
            p_rows = sub_f[b_rows, 1]
            f_rows = sub_f[b_rows, 2]
            dv3 = tc_clt._get_decoder_vectors(le, f_rows.cpu()).to(dev, dtype=torch.float32)
            dv3 = dv3 * (-sub_a[b_rows, None, None])
            for off in range(L - le):
                bl, pl, dl = by_out_layer[le + off]
                bl.append(b_rows)
                pl.append(p_rows)
                dl.append(dv3[:, off, :])

        handles = []
        for l_out in range(L):
            bl, pl, dl = by_out_layer[l_out]
            if not bl:
                continue
            b_cat = torch.cat(bl, dim=0)
            p_cat = torch.cat(pl, dim=0)
            d_cat = torch.cat(dl, dim=0)

            def hk_clt(mod, inp, out, b_cat=b_cat, p_cat=p_cat, d_cat=d_cat):
                out = out.clone()
                out.index_put_((b_cat + 1, p_cat), d_cat, accumulate=True)
                return out

            handles.append(layers_mod[l_out].post_feedforward_layernorm.register_forward_hook(hk_clt))
        try:
            lg = forward_last_logits(hf, tokens.unsqueeze(0).expand(B + 1, -1))
        finally:
            for h in handles:
                h.remove()
        md = (lg[:, a_id] - lg[:, f_id]).double().cpu().numpy()
        m_refs.append(md[0])
        m_ko[s:e] = md[1:]
        eff[s:e] = md[0] - md[1:]
    m_ref = float(np.mean(m_refs))
    delta = (eff / m_ref).astype(np.float32)
    return m_ref, eff.astype(np.float32), delta, m_ko.astype(np.float32)


@torch.no_grad()
def run_joint_masks_plt(hf, layers_mod, tc, tokens, feats, remove_masks, a_id: int, f_id: int, batch_size: int = 32):
    dev = tokens.device
    layers_col = feats[:, 0].cpu().numpy()
    pos_col = feats[:, 1].cpu().numpy()
    fid_col = feats[:, 2].cpu().numpy()

    by_layer = {}
    for l in sorted(set(layers_col.tolist())):
        cand_idx = np.where(layers_col == l)[0]
        pos_l = torch.tensor(pos_col[cand_idx], dtype=torch.long, device=dev)
        fid_l = torch.tensor(fid_col[cand_idx], dtype=torch.long, device=dev)
        cand_t = torch.tensor(cand_idx, dtype=torch.long, device=dev)
        slt = tc[int(l)]
        we_l = slt.W_enc[fid_l].float()
        be_l = slt.b_enc[fid_l].float()
        th_l = slt.activation_function.threshold.reshape(-1)[fid_l].float()
        wd_all = tc._get_decoder_vectors(int(l), fid_l.cpu()).to(dev, dtype=torch.float32)
        pos_groups = []
        for p in sorted(set(pos_col[cand_idx].tolist())):
            sub = np.where(pos_col[cand_idx] == p)[0]
            sub_t = torch.tensor(sub, dtype=torch.long, device=dev)
            pos_groups.append((p, sub_t, wd_all[sub_t]))
        by_layer[int(l)] = (cand_t, pos_l, we_l, be_l, th_l, pos_groups)

    M = remove_masks.shape[0]
    m_out = np.empty(M, dtype=np.float64)
    m_refs = []
    for s in range(0, M, batch_size):
        e = min(s + batch_size, M)
        B = e - s
        rm_batch = remove_masks[s:e].to(dev, dtype=torch.float32)
        state, handles = {}, []
        for l, (cand_t, pos_l, we_l, be_l, th_l, pos_groups) in by_layer.items():
            rm_l = rm_batch[:, cand_t]

            def pre_hook(mod, inp, out, l=l, pos_l=pos_l, we_l=we_l, be_l=be_l, th_l=th_l, pos_groups=pos_groups, rm_l=rm_l):
                x_sel = out[:, pos_l, :]
                pre = (x_sel * we_l).sum(-1) + be_l
                acts = pre * (pre > th_l)
                rem_acts = acts[1:] * rm_l
                delta = torch.zeros_like(out)
                for p, sub_t, wd_lp in pos_groups:
                    delta[1:, p, :] = -(rem_acts[:, sub_t] @ wd_lp)
                state[l] = delta

            def post_hook(mod, inp, out, l=l):
                return out + state.pop(l)

            handles.append(layers_mod[l].pre_feedforward_layernorm.register_forward_hook(pre_hook))
            handles.append(layers_mod[l].post_feedforward_layernorm.register_forward_hook(post_hook))
        try:
            lg = forward_last_logits(hf, tokens.unsqueeze(0).expand(B + 1, -1))
        finally:
            for hd in handles:
                hd.remove()
        md = (lg[:, a_id] - lg[:, f_id]).double().cpu().numpy()
        m_refs.append(md[0])
        m_out[s:e] = md[1:]
    return float(np.mean(m_refs)), m_out


@torch.no_grad()
def run_joint_masks_clt(hf, layers_mod, tc_clt, tokens, feats, remove_masks, a_id: int, f_id: int, batch_size: int = 32):
    dev = tokens.device
    L = len(layers_mod)
    T = int(tokens.numel())
    d_model = tc_clt.d_model
    layers_col = feats[:, 0].cpu().numpy()
    pos_col = feats[:, 1].cpu().numpy()
    fid_col = feats[:, 2].cpu().numpy()

    by_enc_layer = {}
    for l in sorted(set(layers_col.tolist())):
        le = int(l)
        cand_idx = np.where(layers_col == le)[0]
        pos_l = torch.tensor(pos_col[cand_idx], dtype=torch.long, device=dev)
        fid_l = torch.tensor(fid_col[cand_idx], dtype=torch.long, device=dev)
        cand_t = torch.tensor(cand_idx, dtype=torch.long, device=dev)
        we_l = tc_clt._get_encoder_weights(le)[fid_l].float()
        be_l = tc_clt.b_enc[le][fid_l].float()
        th_l = tc_clt.activation_function.threshold[le].reshape(-1)[fid_l].float()
        wd3_all = tc_clt._get_decoder_vectors(le, fid_l.cpu()).to(dev, dtype=torch.float32)
        pos_groups = []
        for p in sorted(set(pos_col[cand_idx].tolist())):
            sub = np.where(pos_col[cand_idx] == p)[0]
            sub_t = torch.tensor(sub, dtype=torch.long, device=dev)
            wd_flat = wd3_all[sub_t].reshape(len(sub), (L - le) * d_model)
            pos_groups.append((int(p), sub_t, wd_flat, L - le))
        by_enc_layer[le] = (cand_t, pos_l, we_l, be_l, th_l, pos_groups)

    M = remove_masks.shape[0]
    m_out = np.empty(M, dtype=np.float64)
    m_refs = []
    for s in range(0, M, batch_size):
        e = min(s + batch_size, M)
        B = e - s
        rm_batch = remove_masks[s:e].to(dev, dtype=torch.float32)
        acc = torch.zeros(L, B, T, d_model, dtype=torch.float32, device=dev)
        handles = []
        for l in range(L):
            if l in by_enc_layer:
                cand_t, pos_l, we_l, be_l, th_l, pos_groups = by_enc_layer[l]
                rm_l = rm_batch[:, cand_t]

                def pre_hook(mod, inp, out, l=l, pos_l=pos_l, we_l=we_l, be_l=be_l, th_l=th_l, pos_groups=pos_groups, rm_l=rm_l):
                    x_sel = out[:, pos_l, :]
                    pre = (x_sel * we_l).sum(-1) + be_l
                    acts = pre * (pre > th_l)
                    rem_acts = acts[1:] * rm_l
                    for p, sub_t, wd_flat, n_rem in pos_groups:
                        contrib = -(rem_acts[:, sub_t] @ wd_flat).view(B, n_rem, d_model).transpose(0, 1)
                        acc[l : l + n_rem, :, p, :] += contrib

                handles.append(layers_mod[l].pre_feedforward_layernorm.register_forward_hook(pre_hook))

            def post_hook(mod, inp, out, l=l):
                out = out.clone()
                out[1:] = out[1:] + acc[l]
                return out

            handles.append(layers_mod[l].post_feedforward_layernorm.register_forward_hook(post_hook))
        try:
            lg = forward_last_logits(hf, tokens.unsqueeze(0).expand(B + 1, -1))
        finally:
            for hd in handles:
                hd.remove()
        md = (lg[:, a_id] - lg[:, f_id]).double().cpu().numpy()
        m_refs.append(md[0])
        m_out[s:e] = md[1:]
    return float(np.mean(m_refs)), m_out


def compute_atp_target(hf, layers_mod, embed_mod, tc, is_clt: bool, tokens, feats, acts, a_id: int, f_id: int):
    dev = tokens.device
    L = len(layers_mod)
    nF = feats.shape[0]
    saved, hs = {}, []
    for l in range(L):
        def hk(m, i, o, l=l):
            v = o.clone()
            saved[l] = v
            return v
        hs.append(layers_mod[l].post_feedforward_layernorm.register_forward_hook(hk))
    he = embed_mod.register_forward_hook(lambda m, i, o: o.requires_grad_(True))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    lg = forward_last_logits(hf, tokens.unsqueeze(0))[0]
    mv = lg[a_id] - lg[f_id]
    grads = torch.autograd.grad(mv, [saved[l] for l in range(L)])
    for h in hs:
        h.remove()
    he.remove()
    torch.cuda.synchronize()
    grad_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    g_stack = torch.stack([gr[0] for gr in grads], dim=0)
    sc = torch.zeros(nF, dtype=torch.float32, device=dev)
    if not is_clt:
        for l in feats[:, 0].unique().tolist():
            m_l = feats[:, 0] == l
            wd = tc._get_decoder_vectors(int(l), feats[m_l, 2].cpu()).to(dev, dtype=torch.float32)
            g_lp = g_stack[int(l), feats[m_l, 1]]
            sc[m_l] = (acts[m_l] * (g_lp * wd).sum(-1)).abs()
    else:
        for l in feats[:, 0].unique().tolist():
            le = int(l)
            m_l = feats[:, 0] == le
            f_sub = feats[m_l, 2]
            p_sub = feats[m_l, 1]
            wd3 = tc._get_decoder_vectors(le, f_sub.cpu()).to(dev, dtype=torch.float32)
            g3 = g_stack[le:, p_sub, :].transpose(0, 1)
            sc[m_l] = (acts[m_l] * (g3 * wd3).sum(dim=(1, 2))).abs()
    torch.cuda.synchronize()
    sc_ms = (time.perf_counter() - t0) * 1000.0
    return sc.detach().cpu().numpy(), grad_ms, sc_ms


def evaluate_target(
    cfg: dict,
    by_id: dict[str, dict],
    target_pids: list[str] | None,
    dgat_model: ScorerV2,
    dgat_norm: tuple[torch.Tensor, torch.Tensor],
    dev: torch.device,
):
    name = cfg["name"]
    is_clt = cfg["is_clt"]
    max_fn = cfg["max_feature_nodes"]
    attr_bs = cfg["attr_batch"]
    ko_bs = cfg["ko_batch"]
    faith_bs = cfg["faith_batch"]

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.time()
    if is_clt:
        clt_cpu, _ = load_transcoder_from_hub(cfg["transcoders"], device=torch.device("cpu"), dtype=torch.float32)
        rm = ReplacementModel.from_pretrained_and_transcoders(
            cfg["model"], clt_cpu, backend="nnsight", device=dev, dtype=torch.float32
        )
        del clt_cpu
        gc.collect()
        torch.cuda.empty_cache()
    else:
        rm = ReplacementModel.from_pretrained(
            cfg["model"], cfg["transcoders"], dtype=torch.float32, backend="nnsight", device=dev
        )

    hf = rm._module
    tc = getattr(rm.transcoders, "_module", rm.transcoders)
    layers_mod = rm._resolve_attr(hf, rm._feature_output_pattern.rsplit("[", 1)[0])
    embed_mod = rm._resolve_attr(hf, rm._embed_location)
    L = len(layers_mod)
    static_vram_gb = torch.cuda.memory_allocated() / 1e9
    print(
        f"\n[{name}] Loaded {cfg['model']} + {cfg['transcoders']} ({L} layers, FP32) in {time.time()-t_load0:.1f}s | "
        f"static VRAM={static_vram_gb:.2f} GB",
        flush=True,
    )

    # Select exact Rung-3 prompts when available, else stratified m >= 1.0 prompts
    selected_recs = []
    if target_pids:
        pids_to_run = target_pids[:1] if cfg.get("smoke_one") else target_pids
        for pid in pids_to_run:
            rec = by_id[pid]
            toks = rm.ensure_tokenized(rec["prompt"]).to(dev)
            a_id, f_id = int(rec["answer_id"]), int(rec["foil_id"])
            with torch.no_grad():
                lg = forward_last_logits(hf, toks.unsqueeze(0))[0]
            m_clean = float((lg[a_id] - lg[f_id]).item())
            selected_recs.append((rec, toks, m_clean))
    else:
        n_per_fam = cfg["n_per_family"]
        fams_to_use = TASK_FAMILIES[:1] if cfg.get("smoke_one") else TASK_FAMILIES
        by_fam = {f: sorted([r for r in by_id.values() if r["family"] == f], key=lambda x: x["id"]) for f in TASK_FAMILIES}
        for fam in fams_to_use:
            got = 0
            for rec in by_fam[fam]:
                toks = rm.ensure_tokenized(rec["prompt"]).to(dev)
                a_id, f_id = int(rec["answer_id"]), int(rec["foil_id"])
                with torch.no_grad():
                    lg = forward_last_logits(hf, toks.unsqueeze(0))[0]
                m_clean = float((lg[a_id] - lg[f_id]).item())
                if m_clean >= 1.0:
                    selected_recs.append((rec, toks, m_clean))
                    got += 1
                    if got >= n_per_fam:
                        break
            assert got == n_per_fam, f"[{name}] Only found {got}/{n_per_fam} for {fam}"

    methods = ["ct_direct", "ct_influence", "dirgatv2_v2", "atp_1pass"]
    faith_methods = methods + ["oracle_abs_delta"]
    timings = {
        m: {"attr_or_grad_ms": [], "feat_calc_ms": [], "scorer_ms": [], "total_ms": []}
        for m in methods + ["batched_knockouts"]
    }

    mean_x, std_x = dgat_norm
    per_prompt = []
    t_run0 = time.time()

    for idx, (rec, tokens, m_clean_init) in enumerate(selected_recs):
        pid = rec["id"]
        fam = rec["family"]
        a_id, f_id = int(rec["answer_id"]), int(rec["foil_id"])
        T = int(tokens.numel())

        # 1. Attribution Graph
        W_u = rm.unembed_weight
        vec = (W_u[a_id] - W_u[f_id]).detach().float()
        target_ct = CustomTarget(token_str="target", prob=1.0, vec=vec)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g = attribute(tokens, rm, attribution_targets=[target_ct], max_feature_nodes=max_fn, batch_size=attr_bs, verbose=False)
        g.to(dev)
        torch.cuda.synchronize()
        attr_ms = (time.perf_counter() - t0) * 1000.0

        A = g.adjacency_matrix.float()
        sel = g.selected_features
        feats = g.active_features[sel]
        acts = g.activation_values[sel].float()
        nF = len(sel)
        N = A.shape[0]

        # 2. Ground-truth single-node knockouts in strict FP32
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if is_clt:
            m_ref_ko, gt_eff, gt_delta, m_ko_arr = run_clt_knockouts(hf, layers_mod, tc, tokens, feats, acts, a_id, f_id, ko_bs)
        else:
            m_ref_ko, gt_eff, gt_delta, m_ko_arr = run_plt_knockouts(hf, layers_mod, tc, tokens, feats, acts, a_id, f_id, ko_bs)
        torch.cuda.synchronize()
        ko_ms = (time.perf_counter() - t0) * 1000.0
        gt_abs_delta = np.abs(gt_delta)

        # Prompt 0 sanity check against circuit-tracer feature_intervention
        chk_err = None
        if idx == 0:
            chk_nodes = [0, min(15, nF - 1), min(150, nF - 1)]
            errs = []
            for jn in chk_nodes:
                iv = [(int(feats[jn, 0]), int(feats[jn, 1]), int(feats[jn, 2]), 0.0)]
                lg_ct, _ = rm.feature_intervention(rec["prompt"], iv, freeze_attention=False, return_activations=False)
                lg_ct = lg_ct.reshape(-1, lg_ct.shape[-1])[-1]
                m_ct = float((lg_ct[a_id] - lg_ct[f_id]).item())
                errs.append(abs(m_ct - float(m_ko_arr[jn])))
            chk_err = float(max(errs))
            print(f"[{name}] Prompt 0 check max |batch_ko - feature_intervention| = {chk_err:.2e}", flush=True)
            assert chk_err < 1e-3, f"Knockout mismatch: {chk_err}"

        timings["batched_knockouts"]["attr_or_grad_ms"].append(attr_ms)
        timings["batched_knockouts"]["feat_calc_ms"].append(0.0)
        timings["batched_knockouts"]["scorer_ms"].append(ko_ms)
        timings["batched_knockouts"]["total_ms"].append(attr_ms + ko_ms)

        scores_dict = {}

        # 3a. |direct|
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        sc_direct = A[-1, :nF].abs()
        torch.cuda.synchronize()
        dir_ms = (time.perf_counter() - t0) * 1000.0
        scores_dict["ct_direct"] = sc_direct.cpu().numpy()
        timings["ct_direct"]["attr_or_grad_ms"].append(attr_ms)
        timings["ct_direct"]["feat_calc_ms"].append(0.0)
        timings["ct_direct"]["scorer_ms"].append(dir_ms)
        timings["ct_direct"]["total_ms"].append(attr_ms + dir_ms)

        # 3b. ct_influence
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lw = torch.zeros(N, dtype=torch.float32, device=dev)
        lw[-1] = 1.0
        sc_infl = compute_node_influence(A, lw)[:nF]
        torch.cuda.synchronize()
        infl_ms = (time.perf_counter() - t0) * 1000.0
        scores_dict["ct_influence"] = sc_infl.cpu().numpy()
        timings["ct_influence"]["attr_or_grad_ms"].append(attr_ms)
        timings["ct_influence"]["feat_calc_ms"].append(0.0)
        timings["ct_influence"]["scorer_ms"].append(infl_ms)
        timings["ct_influence"]["total_ms"].append(attr_ms + infl_ms)

        # 3c. Zero-Shot Frozen Inductive DirGATv2 (v2 features via convert_v2(d, k=16))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        infl_for_v2 = compute_node_influence(A, lw)[:nF]
        x_v2, ei_v2, ea_v2, batch_v2 = build_v2_inputs_from_graph(
            A, feats, acts, infl_for_v2, m_clean_init, L, T, rec, k=16, dev=dev
        )
        torch.cuda.synchronize()
        v2_feat_ms = (time.perf_counter() - t0) * 1000.0

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            sc_dgat = dgat_model((x_v2 - mean_x) / std_x, ei_v2, ea_v2, batch_v2, 1)[:nF]
        torch.cuda.synchronize()
        dgat_fwd_ms = (time.perf_counter() - t0) * 1000.0
        scores_dict["dirgatv2_v2"] = sc_dgat.cpu().numpy()
        timings["dirgatv2_v2"]["attr_or_grad_ms"].append(attr_ms)
        timings["dirgatv2_v2"]["feat_calc_ms"].append(v2_feat_ms)
        timings["dirgatv2_v2"]["scorer_ms"].append(dgat_fwd_ms)
        timings["dirgatv2_v2"]["total_ms"].append(attr_ms + v2_feat_ms + dgat_fwd_ms)

        # 3d. 1-Pass Real-Model AtP
        sc_atp, atp_g_ms, atp_s_ms = compute_atp_target(hf, layers_mod, embed_mod, tc, is_clt, tokens, feats, acts, a_id, f_id)
        scores_dict["atp_1pass"] = sc_atp
        timings["atp_1pass"]["attr_or_grad_ms"].append(atp_g_ms)
        timings["atp_1pass"]["feat_calc_ms"].append(0.0)
        timings["atp_1pass"]["scorer_ms"].append(atp_s_ms)
        timings["atp_1pass"]["total_ms"].append(atp_g_ms + atp_s_ms)

        rk_metrics = {m: node_ranking_metrics(scores_dict[m], gt_abs_delta) for m in methods}

        # 4. Joint Dynamic JumpReLU Pruning Faithfulness (k in {10, 20, 50, 100})
        masks_list = [torch.ones(nF, dtype=torch.bool)]
        mask_tags = [("empty", 0)]
        for k in FAITH_KS:
            kk = min(k, nF)
            for m in faith_methods:
                if m == "oracle_abs_delta":
                    idx_keep = np.argsort(-gt_abs_delta)[:kk]
                else:
                    idx_keep = np.argsort(-scores_dict[m])[:kk]
                rm_m = torch.ones(nF, dtype=torch.bool)
                rm_m[idx_keep] = False
                masks_list.append(rm_m)
                mask_tags.append((m, k))

        if is_clt:
            m_ref_j, m_vals_j = run_joint_masks_clt(hf, layers_mod, tc, tokens, feats, torch.stack(masks_list, 0), a_id, f_id, batch_size=faith_bs)
        else:
            m_ref_j, m_vals_j = run_joint_masks_plt(hf, layers_mod, tc, tokens, feats, torch.stack(masks_list, 0), a_id, f_id, batch_size=faith_bs)

        m_empty_j = float(m_vals_j[0])
        denom_c = max(abs(m_ref_j), 1e-8)
        faith_out = {"m_clean": m_ref_j, "m_empty": m_empty_j, "methods": {m: {} for m in faith_methods}}
        for i_t, (m, k) in enumerate(mask_tags):
            if m == "empty":
                continue
            mk_v = float(m_vals_j[i_t])
            faith_out["methods"][m][str(k)] = {
                "m_k": mk_v,
                "abs_err": abs(mk_v - m_ref_j),
                "rel_err": abs(mk_v - m_ref_j) / denom_c,
                "ratio_clean": mk_v / m_ref_j if abs(m_ref_j) > 1e-8 else 0.0,
            }

        per_prompt.append({
            "pid": pid,
            "family": fam,
            "n_tokens": T,
            "n_features": nF,
            "m_clean": m_ref_ko,
            "ko_check_err": chk_err,
            "attr_ms": round(attr_ms, 2),
            "ko_ms": round(ko_ms, 2),
            "dirgatv2_feat_ms": round(v2_feat_ms, 2),
            "dirgatv2_fwd_ms": round(dgat_fwd_ms, 2),
            "dirgatv2_scorer_ms": round(v2_feat_ms + dgat_fwd_ms, 2),
            "ranking": rk_metrics,
            "faithfulness": faith_out,
        })

        print(
            f"[{name} {idx+1:2d}/{len(selected_recs)}] {pid:14s} m={m_ref_ko:5.2f} | "
            f"rho: dir={rk_metrics['ct_direct']['spearman']:.3f} infl={rk_metrics['ct_influence']['spearman']:.3f} "
            f"dgat={rk_metrics['dirgatv2_v2']['spearman']:.3f} atp={rk_metrics['atp_1pass']['spearman']:.3f} | "
            f"dgat={(v2_feat_ms+dgat_fwd_ms):.1f}ms (feat={v2_feat_ms:.1f}+fwd={dgat_fwd_ms:.1f}) vs ko={ko_ms/1000:.2f}s",
            flush=True,
        )

    rk_sum = {
        m: {
            "all": aggregate_ranking([r["ranking"][m] for r in per_prompt]),
            "by_family": {
                f: aggregate_ranking([r["ranking"][m] for r in per_prompt if r["family"] == f])
                for f in TASK_FAMILIES
                if any(r["family"] == f for r in per_prompt)
            },
        }
        for m in methods
    }
    faith_sum = {
        m: {
            str(k): {
                "mean_rel_err": float(np.mean([r["faithfulness"]["methods"][m][str(k)]["rel_err"] for r in per_prompt])),
                "median_rel_err": float(np.median([r["faithfulness"]["methods"][m][str(k)]["rel_err"] for r in per_prompt])),
                "mean_abs_err": float(np.mean([r["faithfulness"]["methods"][m][str(k)]["abs_err"] for r in per_prompt])),
                "mean_ratio_clean": float(np.mean([r["faithfulness"]["methods"][m][str(k)]["ratio_clean"] for r in per_prompt])),
                "n": len(per_prompt),
            }
            for k in FAITH_KS
        }
        for m in faith_methods
    }
    lat_sum = {
        m: {
            comp: {"mean_ms": float(np.mean(vs)), "median_ms": float(np.median(vs))}
            for comp, vs in d_t.items()
        }
        for m, d_t in timings.items()
    }

    del rm, hf, tc
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "target_cfg": cfg,
        "n_layers": L,
        "static_vram_gb": round(static_vram_gb, 2),
        "wall_sec": round(time.time() - t_run0, 2),
        "ranking_summary": rk_sum,
        "faithfulness_summary": faith_sum,
        "latency_summary_ms": lat_sum,
        "per_prompt": per_prompt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True, help="Path to r5_dgat_v2_reg.pt")
    ap.add_argument("--norm", type=Path, required=True, help="Path to saved 1B v2 norm stats (.pt with mean, std)")
    ap.add_argument("--prompts", type=Path, required=True, help="Path to prompts_v2.jsonl")
    ap.add_argument("--rung3-json", type=Path, default=None, help="Optional rung3_scale_transfer.json to reuse exact prompt IDs")
    ap.add_argument("--verify-1b-data", type=Path, default=None, help="Optional k16_v2.pt to verify 1B test Spearman before running")
    ap.add_argument("--verify-1b-n", type=int, default=50)
    ap.add_argument("--smoke-one", action="store_true", help="Smoke test 1 prompt per target")
    ap.add_argument("--targets", nargs="*", default=["gemma3_4b_plt", "gemma3_12b_plt", "gemma3_1b_clt"])
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[AQ1 DirGATv2] Running on {gpu_name} | strict FP32 (allow_tf32={torch.backends.cuda.matmul.allow_tf32})", flush=True)

    dgat_model, dgat_norm = load_frozen_dirgatv2(args.ckpt, args.norm, dev)

    verify_rho = None
    if args.verify_1b_data is not None and args.verify_1b_data.exists():
        verify_rho = verify_on_1b(dgat_model, dgat_norm, args.verify_1b_data, dev, n_check=args.verify_1b_n)

    by_id = load_prompts_by_id(args.prompts)
    rung3_pids = load_target_pids(args.rung3_json)

    target_specs = {
        "gemma3_4b_plt": {
            "name": "gemma3_4b_plt",
            "model": "unsloth/gemma-3-4b-pt",
            "transcoders": "mwhanna/gemma-scope-2-4b-pt/transcoder_all/width_16k_l0_small_affine",
            "is_clt": False,
            "n_per_family": 1 if args.smoke_one else 6,
            "smoke_one": args.smoke_one,
            "max_feature_nodes": 1000,
            "attr_batch": 256,
            "ko_batch": 200,
            "faith_batch": 36,
        },
        "gemma3_12b_plt": {
            "name": "gemma3_12b_plt",
            "model": "unsloth/gemma-3-12b-pt",
            "transcoders": "mwhanna/gemma-scope-2-12b-pt/transcoder_all/width_16k_l0_small_affine",
            "is_clt": False,
            "n_per_family": 1 if args.smoke_one else 4,
            "smoke_one": args.smoke_one,
            "max_feature_nodes": 500,
            "attr_batch": 128,
            "ko_batch": 100,
            "faith_batch": 36,
        },
        "gemma3_1b_clt": {
            "name": "gemma3_1b_clt",
            "model": "unsloth/gemma-3-1b-pt",
            "transcoders": "mwhanna/gemma-scope-2-1b-pt/clt/width_262k_l0_medium_affine",
            "is_clt": True,
            "n_per_family": 1 if args.smoke_one else 4,
            "smoke_one": args.smoke_one,
            "max_feature_nodes": 500,
            "attr_batch": 256,
            "ko_batch": 125,
            "faith_batch": 36,
        },
    }

    if args.out_json.exists() and not args.smoke_one:
        all_res = json.loads(args.out_json.read_text())
    else:
        all_res = {
            "meta": {
                "gpu": gpu_name,
                "dtype": "float32 (allow_tf32=False)",
                "model": "DirGATv2 (256x4, 8 heads arg / 4 local GATv2 heads, v2 topological features, ID-free)",
                "checkpoint": str(args.ckpt.name),
                "zero_shot_source": "Gemma-3-1B PLT (26L, d=1152, width_16k_l0_small_affine)",
                "verify_1b_test_spearman": verify_rho,
                "faith_ks": FAITH_KS,
            },
            "targets": {},
        }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    for tkey in args.targets:
        if not args.smoke_one and tkey in all_res["targets"]:
            print(f"[skip] {tkey} already present in {args.out_json}", flush=True)
            continue
        tres = evaluate_target(
            target_specs[tkey], by_id, rung3_pids.get(tkey), dgat_model, dgat_norm, dev
        )
        all_res["targets"][tkey] = tres
        args.out_json.write_text(json.dumps(all_res, indent=2))
        print(f"[AQ1 DirGATv2] Saved checkpoint after {tkey} -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
