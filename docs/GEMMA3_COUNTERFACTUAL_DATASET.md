# Gemma-3-1B counterfactual-foil knockout dataset

Owner: Mridul. This is a **separate protocol** from the Gemma-2-2B pipeline in `src/ag_pruning`
(see [FIRST_KNOCKOUT_PROTOCOL.md](FIRST_KNOCKOUT_PROTOCOL.md)); nothing in that pipeline was changed.
Per-family numbers are in `artifacts/gemma3-1b-counterfactual/measurements.json` and `families.tex`.

## What differs from the Gemma-2-2B pipeline

| | `src/ag_pruning` (existing) | this dataset |
|---|---|---|
| Model | Gemma-2-2B | `google/gemma-3-1b-pt` |
| Transcoders | GemmaScope per-layer | Gemma Scope 2 per-layer, `mwhanna/gemma-scope-2-1b-pt/transcoder_all/width_16k_l0_small_affine` |
| circuit-tracer | PyPI 0.5.0, TransformerLens backend | GitHub `safety-research/circuit-tracer@255d989`, `backend="nnsight"` |
| Margin | answer minus strongest baseline runner-up | answer minus **counterfactual foil** (below) |
| Attribution target | answer logit, plus margin adaptations | the margin direction `W_U[answer] - W_U[foil]` directly |
| Precision | FP32 | FP32 (asserted on every model and transcoder parameter) |
| Knockout | zero-ablate one feature's decoder contribution, downstream recomputed, attention not frozen | same |
| Graph budget | 1,024 feature nodes | 1,000 feature nodes |

## Prompts and foils

`scripts/gemma3/make_prompts_v2.py` writes an over-sized pool; `scripts/gemma3/resolve_prompts.py` runs the
model over it and keeps a prompt only if

1. answer and foil are single, different tokens;
2. the model prefers the foil on the counterfactual prompt by at least 1 logit;
3. the model prefers the answer on the prompt by at least 1 logit.

The foil is the correct answer of a minimally changed counterfactual prompt:

| Family | Example | Answer vs foil | Counterfactual prompt | Foil choice |
|---|---|---|---|---|
| `sva` | The manager that the guards praised | is / are | The manager**s** that the guards praised | verb pair (is/are, was/were, has/have) whose correct form the model ranks highest |
| `ioi` | When John and Mary went to the store, John gave a drink to | Mary / John | ... **Mary** gave a drink to | the other name |
| `facts` | The capital of Latvia is | Riga / Vilnius | The capital of **Lithuania** is | confusable: the same-relation answer the model ranks highest |
| `antonyms` | (3 shots) The opposite of slow is | fast / dead | (same shots) The opposite of **alive** is | confusable, as above |
| `multihop` | The capital of the state where Dallas is located is | Austin / Atlanta | ... where **Savannah** is located is | confusable, as above |
| `fineweb` | first 10-24 tokens of a FineWeb document | true next token | none | no foil: margin is answer logit minus mean logit |

Resolved prompts: `data/prompts/gemma3_counterfactual/prompts.jsonl` (4,752) and `prompts_fineweb.jsonl`
(500, out-of-distribution test only). Screening pass rates and the most common answer/foil pairs are in
`screening_stats.json`.

## Labels

For feature node `v` at `(layer, position, feature)` with activation `a_v`, the batched knockout adds
`-a_v * W_dec[v]` to the MLP output at that site in the real model and reruns it. With
`m = logit(answer) - logit(foil)`:

- `effect = m - m_without_v` (logits), stored float32; `delta = effect / m`; `dlogprob` is the change in
  log P(answer).
- Each batch carries one un-ablated reference row, and `effect` is measured against that row, so
  batch-shape floating-point noise cancels.

Checks recorded per prompt in `records.jsonl`:

- every 25th prompt: 16 nodes re-measured with circuit-tracer's own `feature_intervention`
  (`check_rel_err`), plus the frozen-attention variant for reference;
- every 10th prompt: all knockouts rerun with a float64 copy of the model (`f64_*` fields), which measures
  the float32 round-off in the labels.

## Files per prompt (`data/<id>.pt`)

`features` (layer, position, feature id), `acts`, `effect`, `delta`, `dlogprob`, `m_ko`, baselines
`influence` and `direct`, `logit_row` (all incoming edges of the margin node), and the 64 strongest incoming
edges of every feature node and of the margin node (`edge_rows`, `edge_src`, `edge_w`). Node order is
circuit-tracer's: features, error nodes (`n_layers * n_pos`), token nodes (`n_pos`), margin node.

Hosted at https://huggingface.co/datasets/mridulag/gemma3-1b-attribution-knockouts (public).

## Reproduce

```bash
pip install "git+https://github.com/safety-research/circuit-tracer@255d989" scipy datasets
python scripts/gemma3/make_prompts_v2.py --out pool.jsonl
python scripts/gemma3/resolve_prompts.py --pool pool.jsonl --out prompts          # needs a GPU
python scripts/gemma3/build_graphs_v2.py --prompts prompts.jsonl --out out/full \
    --f64-check --f64-every 10 --check-every 25                                  # resumable; --shard i/n
python scripts/family_charts.py --data out/full/data --out artifacts/gemma3-1b-counterfactual
```

`family_charts.py` needs only CPU, `torch`, `matplotlib` and the tokenizer.

## Run record (2026-11-12 UTC)

- 4,752 task-family prompts and 500 FineWeb prompts labelled; none skipped. 4,735,296 node labels in the five families.
- Hardware: one H100, two shards, about 1.9 s per prompt for attribution plus knockouts.
- Knockout forward passes unembed only the last position (all-position logits ran out of GPU memory on long prompts).
- circuit-tracer cross-check on 191 prompts: largest deviation 2.6e-5 of the margin.
- Float64 rerun on 470 prompts: Spearman with the float32 labels at least 0.99999; median absolute difference
  1.1e-5 logits against a median effect of 0.017 logits; a median of 0.5% of nodes per prompt differ by more than 10%.
- Model weights were loaded from the ungated mirror `unsloth/gemma-3-1b-pt`; its `model.safetensors` SHA-256 equals
  `google/gemma-3-1b-pt`'s, and the two tokenizers agree on every pool prompt.
- Median per-prompt Spearman between |effect| and circuit-tracer influence: sva 0.55, ioi 0.49, facts 0.60,
  antonyms 0.58, multihop 0.62, fineweb 0.50.
