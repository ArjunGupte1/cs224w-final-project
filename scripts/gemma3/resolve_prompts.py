"""Run the model over the prompt pool, pick each record's (answer, foil) and drop records that fail.

Checks (all on float32 logits of the real model, last position):
  1. answer and foil are single tokens and differ
  2. counterfactual check: on the counterfactual prompt the model prefers the foil,
         logit(foil) - logit(answer) >= --min-margin
  3. margin: on the prompt, m = logit(answer) - logit(foil) >= --min-margin
Selection among a record's candidates (see make_prompts_v2.py):
  only        the single candidate
  max_answer  valid candidate with the highest answer logit        (SVA verb pair)
  max_foil    candidate passing check 2 with the highest foil logit (confusable foil)

Outputs: <out>.jsonl (kept, capped per family, round-robin over subfamilies), <out>.dropped.jsonl,
<out>.stats.json
"""

import argparse
import json
from collections import Counter, defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="google/gemma-3-1b-pt")
    ap.add_argument("--min-margin", type=float, default=1.0)
    ap.add_argument("--caps", default="sva=1500,ioi=1500,facts=1000,antonyms=500,multihop=500")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()
    caps = {k: int(v) for k, v in (x.split("=") for x in args.caps.split(","))}

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).to(args.device).eval()
    assert all(p.dtype == torch.float32 for p in model.parameters())
    print("softcap:", getattr(model.config, "final_logit_softcapping", None), flush=True)

    pool = [json.loads(l) for l in open(args.pool)]

    # ---- single-token ids for every answer / foil string
    strs = sorted({c[k] for r in pool for c in r["candidates"] for k in ("answer", "foil")})
    tid = {}
    for s in strs:
        ids = tok(s, add_special_tokens=False).input_ids
        tid[s] = ids[0] if len(ids) == 1 else None
    need = sorted({v for v in tid.values() if v is not None})
    col = {v: i for i, v in enumerate(need)}
    need_t = torch.tensor(need, device=args.device)
    print(f"{len(strs)} answer/foil strings, {sum(v is None for v in tid.values())} not single-token: "
          f"{[s for s in strs if tid[s] is None]}", flush=True)

    # ---- last-position logits for every unique prompt (batches of equal token length, no padding)
    prompts = sorted({r["prompt"] for r in pool} | {c["counterfactual_prompt"] for r in pool for c in r["candidates"]})
    enc = {p: tok(p).input_ids for p in prompts}
    assert all(e[0] == tok.bos_token_id for e in enc.values())
    by_len = defaultdict(list)
    for p in prompts:
        by_len[len(enc[p])].append(p)
    L, LSE, TOP1 = {}, {}, {}
    for n, ps in sorted(by_len.items()):
        for i in range(0, len(ps), args.batch):
            chunk = ps[i:i + args.batch]
            x = torch.tensor([enc[p] for p in chunk], device=args.device)
            lg = model(x).logits[:, -1].float()
            sub, lse, top = lg[:, need_t].cpu(), lg.logsumexp(-1).cpu(), lg.argmax(-1).cpu()
            for j, p in enumerate(chunk):
                L[p], LSE[p], TOP1[p] = sub[j], lse[j].item(), top[j].item()
    print(f"{len(prompts)} unique prompts scored", flush=True)

    def lg(p, s):
        return L[p][col[tid[s]]].item()

    kept, dropped = defaultdict(list), []
    for r in pool:
        p = r["prompt"]
        cands = []
        for c in r["candidates"]:
            a, f = c["answer"], c["foil"]
            if tid[a] is None or tid[f] is None or tid[a] == tid[f]:
                continue
            cf = c["counterfactual_prompt"]
            cands.append({**c, "m": lg(p, a) - lg(p, f), "cf_m": lg(cf, f) - lg(cf, a),
                          "la": lg(p, a), "lf": lg(p, f)})
        reason, best = None, None
        if not cands:
            reason = "not_single_token"
        elif r["select"] == "max_foil":
            ok = [c for c in cands if c["cf_m"] >= args.min_margin]
            if not ok:
                reason = "counterfactual_check_failed"
            else:
                best = max(ok, key=lambda c: c["lf"])
        else:
            best = max(cands, key=lambda c: c["la"])
            if best["cf_m"] < args.min_margin:
                reason = "counterfactual_check_failed"
        if best is not None and reason is None and best["m"] < args.min_margin:
            reason = "margin_below_min"
        base = {k: r[k] for k in ("id", "family", "subfamily", "prompt", "meta")}
        if best is not None:
            a_id = tid[best["answer"]]
            base.update({"answer": best["answer"], "foil": best["foil"], "answer_id": a_id,
                         "foil_id": tid[best["foil"]], "counterfactual_prompt": best["counterfactual_prompt"],
                         "m_resolve": best["m"], "cf_m_resolve": best["cf_m"],
                         "p_answer": float(torch.tensor(best["la"] - LSE[p]).exp()),
                         "top1": tok.decode([TOP1[p]]), "answer_is_top1": TOP1[p] == a_id,
                         "n_tokens": len(enc[p])})
        if reason:
            dropped.append({**base, "reason": reason})
        else:
            kept[r["family"]].append(base)

    # ---- cap per family, round-robin over subfamilies (pool order is already random within a subfamily)
    final = []
    stats = {"args": vars(args), "families": {}}
    for fam, recs in kept.items():
        by_sub = defaultdict(list)
        for r in recs:
            by_sub[r["subfamily"]].append(r)
        chosen, cap = [], caps.get(fam, len(recs))
        while len(chosen) < cap and any(by_sub.values()):
            for sub in sorted(by_sub):
                if by_sub[sub] and len(chosen) < cap:
                    chosen.append(by_sub[sub].pop(0))
        final += chosen
    pool_n = Counter(r["family"] for r in pool)
    for fam in pool_n:
        ch = [r for r in final if r["family"] == fam]
        m = sorted(r["m_resolve"] for r in ch)
        psub = Counter(r["subfamily"] for r in pool if r["family"] == fam)
        ksub = Counter(r["subfamily"] for r in kept[fam])
        stats["families"][fam] = {
            "pool": pool_n[fam], "passed": len(kept[fam]), "pass_rate": round(len(kept[fam]) / pool_n[fam], 3),
            "chosen": len(ch),
            "drop_reasons": dict(Counter(d["reason"] for d in dropped if d["family"] == fam)),
            "pass_rate_by_subfamily": {s: f"{ksub[s]}/{psub[s]}" for s in sorted(psub)},
            "chosen_by_subfamily": dict(Counter(r["subfamily"] for r in ch)),
            "median_m": m[len(m) // 2] if m else None,
            "answer_is_top1": round(sum(r["answer_is_top1"] for r in ch) / max(1, len(ch)), 3),
            "answer_foil_pairs": dict(Counter(f"{r['answer']}|{r['foil']}" for r in ch).most_common(12)),
        }
    with open(args.out + ".jsonl", "w") as f:
        for r in final:
            f.write(json.dumps(r) + "\n")
    with open(args.out + ".dropped.jsonl", "w") as f:
        for r in dropped:
            f.write(json.dumps(r) + "\n")
    with open(args.out + ".stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats["families"], indent=1))
    print("RESOLVE_DONE", len(final))


if __name__ == "__main__":
    main()
