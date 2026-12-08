# Beyond DirGINE: attention and feature-identity models for knockout prediction (2026-12-08)

All runs were trained on one A100-80GB (VM deleted after the copy). The setup matches the earlier experiments: the
`mridulag/gemma3-1b-attribution-knockouts` graphs, k = 16 incoming edges, and the same 70/15/15 split by prompt
within each family (3,326 / 712 / 714, plus 500 FineWeb graphs used only as OOD test). `gnn/beyond/build_v2.py` calls
`gnn/build_dataset.convert`, and I checked that its `x`, `edge_index`, `edge_attr`, `delta` and split are
bit-identical to `gnn/build_dataset.py`. Metrics come from `gnn/train.py::graph_metrics`: Spearman, P@10 and P@50 on
each graph's feature nodes, averaged over graphs. The model is the epoch with the best validation Spearman.

Training budget for every number below: 25-epoch cosine, patience 6, AdamW lr 1e-3, batch 8, lam = 0.9 objective
(0.1 MSE + 0.9 RankNet with 4,096 pairs), unless the row says otherwise. The report's DirGINE 256x4 number (0.674)
used up to 80 epochs. On this budget DirGINE 256x4 gets 0.659. With 40 epochs (`r1_dirgine`) it gets 0.667.

## Headline (3 seeds each, mean ± std; paired Wilcoxon over test graphs, seed-averaged)

| model | test Spearman | P@10 | P@50 | FineWeb Spearman | Δ test vs DirGINE | Δ FineWeb vs DirGINE |
|---|---|---|---|---|---|---|
| DirGINE 256x4 (reference) | 0.6590 ± 0.0006 | 0.587 | 0.595 | 0.582 | — | — |
| DirGATv2 256x4 + v2 features + reg | 0.6817 ± 0.0005 | **0.647** | 0.643 | **0.586** | +0.023 (p=7e-116) | +0.004 (p=8e-12) |
| Node MLP 512 + feature-ID | 0.7125 ± 0.0003 | 0.639 | 0.650 | 0.542 | +0.054 (p=7e-112) | −0.040 |
| **DirGATv2 + v2 + feature-ID + Pearson** | **0.7194 ± 0.0005** | 0.642 | **0.655** | 0.549 | **+0.061 (p=2e-114)** | −0.033 |

Graph message passing on top of feature-ID, compared with Node MLP + feature-ID (`final_vs_mlpid.md`): test +0.0069
(p=2e-83), FineWeb +0.0074 (p=6e-23). Per-family numbers are in `final.md`. With feature-ID the gain shows up in all
five families, and most in sva and ioi (+0.07 over DirGINE).

Ensembles (rank-averaged; members picked greedily on **validation** only, `ens_*.json`):

| ensemble | test Spearman | P@10 | P@50 | FineWeb |
|---|---|---|---|---|
| 3 seeds of DirGINE 256x4 | 0.663 | 0.596 | 0.599 | 0.587 |
| 3 seeds of DirGATv2 + v2 + ID + Pearson | 0.727 | 0.659 | 0.665 | 0.559 |
| **greedy over all runs (8 members)** | **0.732** | **0.670** | **0.676** | 0.580 |
| greedy, no identity information at all | 0.696 | 0.661 | 0.665 | **0.597** |
| blend: 3 ID models + 3 non-ID DirGATv2 | 0.724 | 0.664 | 0.670 | 0.591 |

## What helped, and what didn't (single seed; `summary.md` lists every run)

1. **Feature identity (the large effect).** A 32/64-d embedding of (layer, transcoder feature id) is added to the node
   input. Ids with fewer than 2 training occurrences map to an "unknown" slot, with 10–40% id dropout during
   training. 99.4% of test nodes (96.6% seen ≥ 5 times) have ids that appear in training. FineWeb coverage is only
   59.6%. This takes every architecture from about 0.68 to 0.71–0.72. Train-only target-encoding statistics (mean
   percentile rank and count of the id, leave-one-graph-out) are weaker: 0.696 with DirGATv2.
2. **Limits of feature identity.** It does not transfer, and the effect is consistent:
   - FineWeb drops by 0.03–0.04 against the same models without ID.
   - Leave-one-family-out, where the family is removed from train and val: the held-out family gets *worse* with
     ID. facts goes from 0.654 to 0.636, sva from 0.597 to 0.587.

   So the embedding learns family- and prompt-distribution-specific priors over features, not a transferable
   property of the transcoder features. It is a legitimate input from the attribution graph and was learned only
   from training prompts, but present it as an in-distribution gain. Raising id dropout from 0.1 to 0.4 recovers
   only about 0.01 on FineWeb. To keep both, rank-blend ID and non-ID models: 0.724 in-distribution and 0.591
   FineWeb.
3. **Directed edge-aware attention.** DirGATv2 and DirTransformerConv beat DirGINE at equal budget: about 0.676 vs
   0.659–0.667, and P@10 0.63 vs 0.59–0.61. They learn faster per epoch but overfit sooner (train probe 0.72–0.74 vs
   val 0.68).
4. **GraphGPS** (DirGINE local + global attention over all nodes) reaches the same level as DirGATv2 (0.675 base,
   0.716 with ID) at about 3x the training cost. Global attention adds nothing measurable here.
5. **v2 features** (`build_v2.py`): linearised signed total effect through the top-64 edges, within-graph z-scores
   and ranks, peer counts, top-64 out-edge stats, and edge sign / log|w| / layer and position deltas. They give
   +0.008 test with DirGINE at equal budget (0.668 vs 0.659 on seed 0; FineWeb 0.587 vs 0.582), and +0.003 test and
   +0.011 P@10 with DirGATv2.
6. **Objectives and regularisation** (on DirGATv2 + v2, base 0.678):
   - dropout 0.1 + weight decay 0.05 + EMA 0.999: 0.682
   - Pearson-on-ranks auxiliary loss (0.5): 0.681
   - signed-target auxiliary head: 0.679
   - ListNet started below the baseline and was stopped early.

   The Pearson loss carried over to the best ID model.
7. **k = 32 edges** with the best ID model: 0.7216 vs 0.7201 at k = 16 (one seed, within noise).

## Latency (`latency.json`, `figs/latency.png`, `figs/scaling.png`)

Measured with the GPU otherwise idle. Each number is the median time to score all feature nodes of one prompt
(1,214 test + FineWeb graphs on GPU, 150 graphs on CPU). It includes the host-to-device copy and normalisation, at
batch size 1.

| model | GPU (A100) ms | CPU (4 threads) ms |
|---|---|---|
| DirGINE 32x4* | 2.2 | 6 |
| DirGINE 256x4 | 2.5 | 60 |
| DirGINE 512x4* | 3.5 | 130 |
| Node MLP 512 + ID | 1.0 | 15 |
| DirGATv2 + v2 | 6.8 | 191 |
| DirGATv2 + v2 + ID | 7.0 | 197 |
| GraphGPS + v2 + ID | 7.3 | 104 |
| LLM knockouts of all nodes (H100, from `records.jsonl`) | 876 | — |

\* untrained weights; the timing does not depend on them. All models stay flat in prompt length (3–44 tokens),
while knockout time grows from about 0.3 s to 2.7 s. The best model is about 125x faster than knockouts on a GPU.
Attribution itself (median about 1.5 s on the H100) is needed by both pipelines and is excluded.

## Files

- `final.md`, `final_vs_mlpid.md`: multi-seed tables with Wilcoxon tests and per-family breakdown. `summary.md` has
  every run.
- `runs/*.json`, `runs/*.log`: full history, args, per-graph test metrics, val/test/FineWeb summaries.
- `ens_*.json`, `latency.json`, `figs/*.png`.
- `checkpoints/`: the best ID model (`r7_dgat_v2_id64_pr.pt`), the best non-ID model (`r5_dgat_v2_reg.pt`) and the
  reference DirGINE (`f_dirgine_base_s0.pt`). Load them with `gnn/beyond/models_v2.ScorerV2`.
- `local_only/` (git-ignored, 427 MB): every other checkpoint and per-node predictions for all runs (`*.preds.pt`,
  used by `ensemble.py`).
- Code: `gnn/beyond/` (`build_v2.py`, `models_v2.py`, `train_v2.py`, `ensemble.py`, `bench_latency.py`, `plots.py`,
  `final_report.py`, `summarize.py`, `runq.sh`, `queues/*.txt` = exact commands of every round).

Caveats: single-seed rows in the ablation list differ by 0.001–0.003, which is at the seed noise level (seed std
about 0.0005 on test). Training-time latency numbers inside the run JSONs were measured while up to 8 runs shared
the GPU; use `latency.json` instead. Round-1 runs `r1_dirpna`, `r1_gps_pna` and `r1_mlp512`, plus the ListNet and
k = 32 DirGINE probes, were killed for GPU time and have no results.
