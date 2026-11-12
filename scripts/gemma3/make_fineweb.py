"""Out-of-distribution test prompts from FineWeb: natural-text prefixes whose true next token the model predicts.

One prefix per document: the first --min-tok..--max-tok tokens (random length). Kept if the true next token is
the model's top-1 prediction with probability >= --min-p and is a word-like token (letters, leading space).
There is no foil: foil_id = -1, and build_graphs_v2.py then uses m = logit(answer) - mean(logits).
"""

import argparse
import json
import random

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="google/gemma-3-1b-pt")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--min-tok", type=int, default=10)
    ap.add_argument("--max-tok", type=int, default=24)
    ap.add_argument("--min-p", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(args.device).eval()
    ds = load_dataset("HuggingFaceFW/fineweb", "sample-10BT", split="train", streaming=True)
    kept, seen_docs, seen_answers = [], 0, {}
    with open(args.out, "w") as f:
        for doc in ds:
            seen_docs += 1
            text = doc["text"]
            if not text.isascii() or len(text) < 400:
                continue
            ids = tok(text[:600], add_special_tokens=False).input_ids
            n = rng.randint(args.min_tok, args.max_tok)
            if len(ids) < n + 1:
                continue
            prefix, nxt = ids[:n], ids[n]
            s = tok.decode([nxt])
            if not (s.startswith(" ") and s[1:].isalpha() and len(s) >= 3):
                continue
            prompt = tok.decode(prefix)
            if "\n" in prompt or tok(prompt, add_special_tokens=False).input_ids != prefix:
                continue
            lg = model(torch.tensor([[tok.bos_token_id] + prefix], device=args.device)).logits[0, -1].float()
            p = torch.softmax(lg, -1)
            if lg.argmax().item() != nxt or p[nxt].item() < args.min_p:
                continue
            if seen_answers.get(nxt, 0) >= 15:  # do not let " the"/" of" dominate
                continue
            seen_answers[nxt] = seen_answers.get(nxt, 0) + 1
            rec = {"id": f"fineweb_{len(kept):05d}", "family": "fineweb", "subfamily": "next_token", "prompt": prompt,
                   "meta": {"fineweb_id": doc.get("id"), "url": doc.get("url")}, "answer": s, "foil": "",
                   "answer_id": nxt, "foil_id": -1, "counterfactual_prompt": None,
                   "m_resolve": (lg[nxt] - lg.mean()).item(), "cf_m_resolve": None, "p_answer": p[nxt].item(),
                   "top1": s, "answer_is_top1": True, "n_tokens": n + 1}
            kept.append(rec)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if len(kept) >= args.n:
                break
    print(f"FINEWEB_DONE kept {len(kept)} of {seen_docs} documents; distinct answers {len(seen_answers)}")


if __name__ == "__main__":
    main()
