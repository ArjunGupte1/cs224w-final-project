# Follow-up experiments (2026-11-25)

All runs: Directed GINE or node MLP, width 32, 16 incoming edges per node, loss weight lambda = 0.75, same split as
`artifacts/rq1-loss-ablation` (test = 714 graphs). Runs were launched with `gnn/run_suite.sh`. Per-run JSON has val/test/FineWeb metrics
by family and the training history. The 30-epoch Directed GINE checkpoint (`long_dirgine_lam0.75_seed0.pt`) is kept because
the blog's circuit figures use it.

## 1. Training longer (30 epochs, cosine learning-rate decay; best epoch 24-27)

| Model | Epochs | Spearman | P@10 | P@50 | R^2 | FineWeb Spearman |
|---|---|---|---|---|---|---|
| Influence baseline | - | 0.549 | 0.360 | 0.412 | - | 0.497 |
| Node MLP | 8 | 0.616 | 0.521 | 0.512 | 0.36 | 0.559 |
| Node MLP | 30 | 0.624 | 0.553 | 0.535 | 0.36 | 0.555 |
| Directed GINE | 8 | 0.630 | 0.532 | 0.540 | 0.38 | 0.570 |
| Directed GINE | 30 | 0.642 | 0.567 | 0.568 | 0.41 | 0.577 |

(mean of 2 seeds; seed spread <= 0.003)

## 2. One model per family vs one pooled model (test Spearman / P@10 / P@50)

| Family (train graphs) | Influence | Pooled GINE | Family-only GINE | Pooled MLP | Family-only MLP |
|---|---|---|---|---|---|
| SVA (1,050) | 0.550 / 0.330 | 0.642 / 0.629 / 0.598 | 0.645 / 0.628 / 0.609 | 0.628 / 0.622 / 0.586 | 0.639 / 0.635 / 0.591 |
| IOI (1,050) | 0.493 / 0.364 | 0.615 / 0.582 / 0.551 | 0.617 / 0.596 / 0.561 | 0.588 / 0.547 / 0.482 | 0.598 / 0.561 / 0.506 |
| Facts (700) | 0.604 / 0.355 | 0.667 / 0.509 / 0.547 | 0.667 / 0.484 / 0.543 | 0.652 / 0.505 / 0.527 | 0.658 / 0.497 / 0.520 |
| Antonyms (350) | 0.576 / 0.404 | 0.662 / 0.479 / 0.573 | 0.658 / 0.468 / 0.571 | 0.648 / 0.483 / 0.563 | 0.660 / 0.479 / 0.565 |
| Multi-hop (176) | 0.613 / 0.451 | 0.658 / 0.509 / 0.550 | 0.650 / 0.477 / 0.538 | 0.651 / 0.500 / 0.522 | 0.650 / 0.495 / 0.537 |

Pooled = mean of 2 seeds; family-only = 1 seed.

## 3. Clipping the training target at its 99th percentile (t <= 2.26), 8 epochs, seed 0

| lambda | Target | Spearman | P@10 | P@50 | FineWeb |
|---|---|---|---|---|---|
| 0 | full | 0.623 | 0.532 | 0.523 | 0.555 |
| 0 | clipped | 0.625 | 0.494 | 0.520 | 0.559 |
| 0.75 | full | 0.631 | 0.541 | 0.541 | 0.570 |
| 0.75 | clipped | 0.632 | 0.522 | 0.541 | 0.574 |

## 4. Circuits

These per-family circuit plots were superseded by the blog's labelled circuit figures (Figures 3 and 10,
`blog/make_train_example_fig.py` and `blog/make_ioi_semantic_fig.py`), which use the same 30-epoch GINE checkpoint.
