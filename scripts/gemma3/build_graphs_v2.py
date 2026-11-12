"""Attribution graphs + knockout labels for Gemma-3-1B with Gemma Scope 2 transcoders (circuit-tracer, nnsight backend).

Everything runs in float32 (asserted on every model / transcoder parameter); nothing is cast to bf16/fp16.

Per resolved prompt (from resolve_prompts.py; answer_id / foil_id fixed there):
  1. clean pass of the real model: m = logit(answer) - logit(foil)
  2. attribution graph targeted at the direction W_U[answer] - W_U[foil], --max-feature-nodes feature nodes
  3. knockout of every feature node, one node per batch row, real model, attention NOT frozen:
       subtract act * W_dec[feature] from the MLP-output location at (layer, pos), rerun, read logits
       effect   = m_ref - m_ko      (m_ref = un-ablated row of the same batch, so batch-shape float noise cancels)
       delta    = effect / m_ref    main label
       dlogprob = logp_ref(answer) - logp_ko(answer)   second label
  4. checks on --n-check nodes (only every --check-every-th prompt):
       circuit-tracer's own feature_intervention (unfrozen) must match; frozen-attention variant for reference
     --f64-check: rerun all knockouts with a float64 copy of the model to measure float32 round-off in the labels
  5. saved per prompt: out/data/<id>.pt (labels, node table, top-K incoming edges per node, baselines)
     (+ dense graph if --save-dense)
"""

import argparse
import copy
import json
import os
import time

import numpy as np
import torch
from scipy.stats import spearmanr

from circuit_tracer import ReplacementModel, attribute
from circuit_tracer.attribution.targets import CustomTarget
from circuit_tracer.graph import compute_node_influence


class Knockout:
    """Batched forward passes of the plain HF model with per-row additive deltas at MLP-output locations."""

    def __init__(self, hf):
        self.hf = hf
        self.layers = hf.model.layers

    @torch.no_grad()
    def run(self, tokens, layer, pos, deltas):
        """tokens (T,), layer/pos (B,), deltas (B, d_model). Row 0 of the output is an un-ablated reference."""
        B = len(layer)
        handles = []
        for l in layer.unique().tolist():
            b = (layer == l).nonzero(as_tuple=True)[0]
            p, d = pos[b], deltas[b]

            def hook(mod, inp, out, b=b, p=p, d=d):
                out = out.clone()
                out[b + 1, p] = out[b + 1, p] + d.to(out.dtype)
                return out

            handles.append(self.layers[l].post_feedforward_layernorm.register_forward_hook(hook))
        try:
            # unembed only the last position: logits for all positions would cost B*T*|V| memory
            h = self.hf.model(input_ids=tokens.unsqueeze(0).expand(B + 1, -1)).last_hidden_state[:, -1]
            logits = self.hf.lm_head(h)
        finally:
            for h in handles:
                h.remove()
        return logits


def all_knockouts(ko, tokens, layer, pos, D, a, f, bs):
    nF = len(layer)
    eff = torch.empty(nF, dtype=torch.float64)
    m_ko = torch.empty(nF, dtype=torch.float64)
    dlp = torch.empty(nF, dtype=torch.float64)
    m_refs = []
    for s in range(0, nF, bs):
        idx = slice(s, min(s + bs, nF))
        out = ko.run(tokens, layer[idx], pos[idx], D[idx])
        md = (out[:, a] - (out.mean(-1) if f is None or f < 0 else out[:, f])).double().cpu()
        lp = torch.log_softmax(out, -1)[:, a].double().cpu()
        eff[idx], m_ko[idx], dlp[idx] = md[0] - md[1:], md[1:], lp[0] - lp[1:]
        m_refs.append(md[0].item())
    return eff, m_ko, dlp, m_refs


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def precision_at_k(t, p, k):
    k = min(k, len(t))
    return len(set(t.topk(k).indices.tolist()) & set(p.topk(k).indices.tolist())) / k


def sp(x, y):
    return float(spearmanr(np.asarray(x), np.asarray(y)).statistic)


def process(model, tc, ko, ko64, rec, args, dev, do_check):
    a, f = rec["answer_id"], rec["foil_id"]
    tokens = model.ensure_tokenized(rec["prompt"])
    T = tokens.numel()
    with torch.no_grad():
        clean = ko.hf(input_ids=tokens.unsqueeze(0)).logits[0, -1]
    nofoil = f is None or f < 0
    m = (clean[a] - clean.mean()).item() if nofoil else (clean[a] - clean[f]).item()
    logp_clean = torch.log_softmax(clean, -1)[a].item()
    top1 = clean.argmax().item()
    if m < args.min_margin:
        return None, f"margin_below_min(m={m:.3f})"

    # ---- attribution graph aimed at logit(answer) - logit(foil)
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    W = model.unembed_weight
    vec = (W[a] - (W.mean(0) if nofoil else W[f])).detach().float()
    target = CustomTarget(token_str=f"logit({rec['answer']})-" + ("mean" if nofoil else f"logit({rec['foil']})"), prob=1.0, vec=vec)
    graph = attribute(tokens, model, attribution_targets=[target], max_feature_nodes=args.max_feature_nodes,
                      batch_size=args.attr_batch, verbose=False)
    t_attr = time.time() - t0
    assert graph.adjacency_matrix.dtype == torch.float32
    A = graph.adjacency_matrix.to(dev)
    sel = graph.selected_features.to(dev)
    nF = len(sel)
    feats = graph.active_features.to(dev)[sel]  # (nF, 3) layer, pos, feature id
    acts = graph.activation_values.to(dev)[sel]
    assert acts.dtype == torch.float32, acts.dtype
    N = A.shape[0]
    lw = torch.zeros(N, device=dev)
    lw[-1] = 1.0
    influence = compute_node_influence(A, lw)[:nF]
    direct = A[-1, :nF]

    # ---- knockouts
    layer, pos, fid = feats[:, 0], feats[:, 1], feats[:, 2]
    D = torch.empty(nF, vec.numel(), device=dev, dtype=torch.float32)
    for l in layer.unique().tolist():
        s = (layer == l).nonzero(as_tuple=True)[0]
        dv = tc._get_decoder_vectors(l, fid[s])
        assert dv.dtype == torch.float32 and dv.ndim == 2
        D[s] = dv.to(dev)
    D *= -acts[:, None]
    sync(dev)
    t0 = time.time()
    eff, m_ko, dlp, m_refs = all_knockouts(ko, tokens, layer, pos, D, a, f, args.ko_batch)
    sync(dev)
    t_ko = time.time() - t0
    m_ref = float(np.mean(m_refs))
    delta = (eff / m_ref).float()

    stats = {"m": m, "m_ref_spread": float(max(m_refs) - min(m_refs)), "p_answer": float(np.exp(logp_clean)),
             "top1": model.tokenizer.decode([top1]), "answer_is_top1": top1 == a, "n_tokens": T,
             "n_active": len(graph.active_features), "n_feature_nodes": nF, "n_nodes": N,
             "nonzero_edges": int((A != 0).sum().item()), "attr_sec": t_attr, "ko_sec": t_ko,
             "attr_peak_gb": torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0}

    # ---- label resolution: is the label spread over many values or stuck on a few float steps?
    e = eff.abs()
    stats.update({"n_unique_delta": int(delta.unique().numel()), "n_unique_effect": int(eff.unique().numel()),
                  "abs_effect_median": e.median().item(), "abs_effect_min": e.min().item(),
                  "abs_effect_max": e.max().item(), "frac_effect_exact_zero": (eff == 0).double().mean().item()})

    extra = {}
    if ko64 is not None:
        eff64, _, _, _ = all_knockouts(ko64, tokens, layer, pos, D.double(), a, f, args.ko_batch)
        err = (eff - eff64).abs()
        stats.update({"f64_abs_err_median": err.median().item(), "f64_abs_err_max": err.max().item(),
                      "f64_rel_err_median": (err / eff64.abs().clamp_min(1e-30)).median().item(),
                      "f64_frac_rel_err_gt_10pct": (err > 0.1 * eff64.abs()).double().mean().item(),
                      "f64_frac_sign_flip": (torch.sign(eff) != torch.sign(eff64)).double().mean().item(),
                      "f64_spearman": sp(eff, eff64), "f64_abs_effect_median": eff64.abs().median().item()})
        extra["effect_f64"] = eff64

    if do_check:
        chk = torch.linspace(0, nF - 1, min(args.n_check, nF)).long().tolist()
        su, sf = [], []
        for j in chk:
            iv = [(int(layer[j]), int(pos[j]), int(fid[j]), 0.0)]
            for frozen, store in [(False, su), (True, sf)]:
                lg, _ = model.feature_intervention(rec["prompt"], iv, freeze_attention=frozen, return_activations=False)
                lg = lg.reshape(-1, lg.shape[-1])[-1]
                store.append((lg[a] - (lg.mean() if nofoil else lg[f])).item())
        su, sf = torch.tensor(su, dtype=torch.float64), torch.tensor(sf, dtype=torch.float64)
        stats["check_rel_err"] = ((su - m_ko[chk]).abs() / abs(m)).max().item()
        stats["check_abs_err"] = (su - m_ko[chk]).abs().max().item()
        stats["rho_unfrozen_vs_frozen"] = sp(m - su, m - sf)
        extra.update({"check_idx": chk, "m_ko_ct_unfrozen": su, "m_ko_ct_frozen": sf})

    ad, infl, dr = delta.abs(), influence.cpu(), direct.cpu()
    stats.update({
        "rho_absdelta_influence": sp(ad, infl), "rho_absdelta_absdirect": sp(ad, dr.abs()),
        "rho_delta_direct_signed": sp(delta, dr), "rho_delta_vs_dlogprob": sp(delta, dlp),
        **{f"p@{k}_influence": precision_at_k(ad, infl, k) for k in (10, 20, 50)},
        **{f"p@{k}_absdirect": precision_at_k(ad, dr.abs(), k) for k in (10, 20, 50)},
        "absdelta_median": ad.median().item(), "absdelta_max": ad.max().item(),
        "frac_absdelta_lt_0.01": (ad < 0.01).float().mean().item(),
        "frac_delta_negative": (delta < 0).float().mean().item(),
        "sum_logit_row": A[-1].sum().item(),
    })

    # ---- sparse graph: top-K incoming edges (by |weight|) for every feature node and the logit node
    K = min(args.topk_in, N)
    rows = torch.cat([torch.arange(nF, device=dev), torch.tensor([N - 1], device=dev)])
    Ar = A[rows]
    top = Ar.abs().topk(K, dim=1)
    out = {
        "record": rec, "tokens": tokens.cpu(), "answer_id": a, "foil_id": f, "m": m, "m_ref": m_ref,
        "logp_clean": logp_clean, "n_layers": model.cfg.n_layers, "n_pos": T, "n_nodes": N,
        "features": feats.to(torch.int32).cpu(), "acts": acts.cpu(),
        "effect": eff.float(), "delta": delta, "m_ko": m_ko.float(), "dlogprob": dlp.float(),
        "influence": infl, "direct": dr, "logit_row": A[-1].cpu(),
        "edge_rows": rows.to(torch.int32).cpu(), "edge_src": top.indices.to(torch.int32).cpu(),
        "edge_w": torch.gather(Ar, 1, top.indices).cpu(),
        "in_abs_sum": Ar.abs().sum(1).cpu(), "in_sum": Ar.sum(1).cpu(),
        "in_nnz": (Ar != 0).sum(1).to(torch.int32).cpu(), "stats": stats, **extra,
    }
    for k in ("effect", "delta", "acts", "edge_w", "influence", "direct", "dlogprob"):
        assert out[k].dtype == torch.float32, (k, out[k].dtype)
    tmp = os.path.join(args.out, "data", f"{rec['id']}.pt.tmp")
    torch.save(out, tmp)
    os.replace(tmp, tmp[:-4])
    if args.save_dense:
        graph.to_pt(os.path.join(args.out, "dense", f"{rec['id']}.pt"))
    return stats, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="google/gemma-3-1b-pt")
    ap.add_argument("--transcoders", default="mwhanna/gemma-scope-2-1b-pt/transcoder_all/width_16k_l0_small_affine")
    ap.add_argument("--limit-per-family", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--min-margin", type=float, default=1.0)
    ap.add_argument("--max-feature-nodes", type=int, default=1000)
    ap.add_argument("--attr-batch", type=int, default=256)
    ap.add_argument("--ko-batch", type=int, default=250)
    ap.add_argument("--topk-in", type=int, default=64)
    ap.add_argument("--n-check", type=int, default=16)
    ap.add_argument("--check-every", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--f64-check", action="store_true")
    ap.add_argument("--f64-every", type=int, default=1)
    ap.add_argument("--save-dense", action="store_true")
    args = ap.parse_args()
    for sub in ("data", "dense") if args.save_dense else ("data",):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    si, sn = map(int, args.shard.split("/"))

    dev = torch.device(args.device)
    t0 = time.time()
    model = ReplacementModel.from_pretrained(args.model, args.transcoders, dtype=torch.float32, backend="nnsight",
                                             device=dev)
    hf = model._module
    tc = getattr(model.transcoders, "_module", model.transcoders)
    bad = [n for n, p in hf.named_parameters() if p.dtype != torch.float32]
    bad += [n for n, p in tc.named_parameters() if p.dtype != torch.float32]
    bad += [n for n, b in tc.named_buffers() if b.is_floating_point() and b.dtype != torch.float32]
    assert not bad, f"non-float32 tensors: {bad[:5]}"
    softcap = getattr(hf.config, "final_logit_softcapping", None)
    assert softcap is None, f"final_logit_softcapping={softcap}: logits are not linear in the unembed direction"
    print(f"{torch.cuda.get_device_name() if dev.type == 'cuda' else 'cpu'} | torch {torch.__version__} | load {time.time() - t0:.1f}s | "
          f"all float32: model {sum(p.numel() for p in hf.parameters()) / 1e9:.2f}B params, transcoders "
          f"{sum(p.numel() for p in tc.parameters()) / 1e9:.2f}B params | device {next(hf.parameters()).device}",
          flush=True)
    ko = Knockout(hf)
    ko64 = Knockout(copy.deepcopy(hf).double()) if args.f64_check else None

    prompts = [json.loads(l) for l in open(args.prompts)]
    if args.limit_per_family:
        seen, keep = {}, []
        for r in prompts:
            seen[r["family"]] = seen.get(r["family"], 0) + 1
            if seen[r["family"]] <= args.limit_per_family:
                keep.append(r)
        prompts = keep
    prompts = [r for i, r in enumerate(prompts) if i % sn == si]
    rec_f = open(os.path.join(args.out, f"records.{si}.jsonl"), "a")
    skip_f = open(os.path.join(args.out, f"skipped.{si}.jsonl"), "a")
    n_done, t_start = 0, time.time()
    for i, rec in enumerate(prompts):
        if os.path.exists(os.path.join(args.out, "data", f"{rec['id']}.pt")):
            continue
        stats, reason = None, "oom"
        for attempt in range(4):  # another process shares the GPU: free the cache, wait, retry
            try:
                stats, reason = process(model, tc, ko, ko64 if i % args.f64_every == 0 else None, rec, args, dev,
                                        do_check=(i % args.check_every == 0))
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                time.sleep(2 + 5 * attempt)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if reason:
            skip_f.write(json.dumps({"id": rec["id"], "prompt": rec["prompt"], "reason": reason}) + "\n")
            skip_f.flush()
            print(f"skip {rec['id']}: {reason}", flush=True)
            continue
        n_done += 1
        row = {k: rec[k] for k in ("id", "family", "subfamily", "prompt", "answer", "foil")}
        row.update(stats)
        rec_f.write(json.dumps(row) + "\n")
        rec_f.flush()
        if n_done <= 5 or n_done % 20 == 0 or "check_rel_err" in stats:
            print(f"[{si}:{i + 1}/{len(prompts)}] {rec['id']} {rec['prompt'][:50]!r} {rec['answer']!r}/{rec['foil']!r} "
                  f"m={stats['m']:.2f} nF={stats['n_feature_nodes']} attr={stats['attr_sec']:.1f}s ko={stats['ko_sec']:.1f}s "
                  f"uniq={stats['n_unique_delta']} |eff|med={stats['abs_effect_median']:.1e} "
                  f"rho={stats['rho_absdelta_influence']:.2f}"
                  + (f" chk={stats['check_rel_err']:.1e}" if "check_rel_err" in stats else "")
                  + (f" f64err={stats['f64_abs_err_median']:.1e}" if "f64_abs_err_median" in stats else "")
                  + f" | {(time.time() - t_start) / n_done:.1f}s/prompt", flush=True)
    print("BUILD_DONE", si, n_done, flush=True)


if __name__ == "__main__":
    main()
