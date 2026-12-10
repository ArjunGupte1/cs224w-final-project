# RQ1 findings: can learned models predict causal importance better than linear attribution?

**Yes.** A node-only MLP sees the same attribution-graph features as the baselines and no message passing. Trained on
measured knockout effects, it ranks feature importance much better than circuit-tracer influence and |direct
effect|. On the 714 held-out test prompts:

- Spearman goes from **0.549 → 0.653** (+0.104, 95% CI [+0.100, +0.108], Wilcoxon p = 3e-118).
- P@10 goes from **0.360 → 0.595** (+0.235).
- The MLP beats influence on **98.6%** of test prompts.

Sarthak's numbers reproduce to within 0.004 on every metric.

All numbers are means over the 714 test prompts. Trained models are reported as mean ± std over 3 seeds, each seed
evaluated independently with no ensembling. Spearman uses tie-averaged ranks. The original ordinal-rank version
agrees to 4 decimals, because |delta| ties are rare.

## Q1. Do learned models beat attribution at ranking knockout effects? (`ranking_metrics.csv`, Fig. 1-2)

| Method | Spearman | P@10 | P@50 | Sarthak's report |
|---|---|---|---|---|
| Random (10 seeds) | 0.000 ± 0.001 | 0.010 ± 0.001 | 0.050 ± 0.002 | −0.002 / 0.007 / 0.047 |
| \|Direct effect\| | 0.411 | 0.459 | 0.418 | 0.411 / 0.459 / 0.418 |
| Circuit-tracer influence | 0.549 | 0.360 | 0.412 | 0.549 / 0.360 / 0.412 |
| **Node MLP 256 (λ = 0.9)** | **0.653 ± 0.001** | **0.595 ± 0.005** | **0.589 ± 0.000** | 0.653 / 0.595 / 0.589 |
| Node MLP 512 (λ = 0.9) | 0.655 ± 0.000 | 0.592 ± 0.003 | 0.592 ± 0.000 | 0.655 / 0.596 / 0.591 |
| Node MLP 256, pure regression (λ = 0) | 0.644 ± 0.000 | 0.605 ± 0.002 | 0.590 ± 0.001 | (not in report) |

The MLP is ahead at every k on the precision curve (Fig. 2):

- P@5: 0.600 vs 0.277 (influence) and 0.470 (direct)
- P@100: 0.600 vs 0.451
- P@500: 0.741 vs 0.699

Influence is the best linear baseline for the global ranking (Spearman). |Direct effect| is better at the very top of
the list (P@5–P@20). The learned model beats both on both.

## Q2. Is the gain consistent across prompts, or driven by a few? (`per_prompt_metrics.csv`, `statistical_tests.md`, Fig. 3)

The gain is consistent across prompts:

- **Spearman:** Node MLP 256 beats influence on **98.6%** (704/714) of test prompts, with a mean per-prompt gain of
  +0.104.
- **The 10 losses** are tiny (−0.001 to −0.024): 5 multihop, 4 facts and 1 ioi.
- **P@10:** the MLP wins on 86.3% of prompts. The rest are mostly ties, since P@10 moves in steps of 0.1.
- **P@50:** the MLP wins on 97.1% of prompts.
- **Against |direct effect|:** the MLP has higher Spearman on 100% of prompts (+0.243).

Every primary comparison has p < 1e-77 (paired Wilcoxon), and every 95% paired-bootstrap CI excludes 0.

## Q3. Does it hold in every prompt family? (`per_family_metrics.csv`, Fig. 5)

Yes. Node MLP 256 vs influence, Spearman and P@10:

| Family (n test) | Influence ρ | MLP ρ | Δρ | Win rate (ρ) | Influence P@10 | MLP P@10 |
|---|---|---|---|---|---|---|
| sva (225) | 0.550 | 0.656 | +0.106 | 100% | 0.330 | 0.668 |
| ioi (225) | 0.493 | 0.636 | +0.143 | 99.6% | 0.364 | 0.619 |
| facts (150) | 0.604 | 0.673 | +0.069 | 97.3% | 0.355 | 0.531 |
| antonyms (75) | 0.576 | 0.661 | +0.085 | 100% | 0.404 | 0.481 |
| multihop (39) | 0.613 | 0.654 | +0.041 | 87.2% | 0.451 | 0.497 |

The gain is largest where attribution is worst (ioi, sva) and smallest where influence is already good (multihop,
facts). The MLP's own Spearman is nearly flat across families (0.636–0.673).

## Q4. Does more capacity help the node MLP? (`statistical_tests.md`)

It barely helps. Going from width 512 to 256 changes:

- **Spearman:** +0.002, CI [+0.001, +0.002]. Statistically significant but negligible.
- **P@10:** −0.003, p = 0.29, so no difference.
- **P@50:** +0.003.

Both widths stop early around epoch 50 of the 80-epoch budget. The train-probe Spearman keeps rising (0.68–0.70)
while validation flattens at 0.653–0.656 (`figures/training_curves.png`). The no-edge MLP is therefore limited by
what is in its per-node features, not by its width. That leaves room for RQ2's message passing.

## Q5. Does a model trained for ranking also predict the effect *size*, and does the objective matter? (`regression_metrics.csv`, Fig. 4)

Test set: 711,136 feature nodes. R² is pooled over nodes. Calibrations were fit on training nodes only.

| Model | Space | R² | MAE | RMSE | Spearman | P@10 | P@50 |
|---|---|---|---|---|---|---|---|
| MLP 256, ranking (λ = 0.9), raw output | log t | 0.069 ± 0.017 | 0.360 | 0.464 | 0.653 | 0.595 | 0.589 |
| MLP 256, ranking + isotonic (train) | log t | 0.582 | 0.214 | 0.311 | 0.653 | 0.595 | 0.589 |
| **MLP 256, regression (λ = 0)** | log t | **0.603 ± 0.001** | **0.209** | **0.303** | 0.644 | 0.605 | 0.590 |
| Influence + isotonic (train) | log t | 0.314 | 0.275 | 0.398 | 0.549 | 0.360 | 0.412 |
| \|Direct\| + isotonic (train) | log t | 0.278 | 0.289 | 0.409 | 0.411 | 0.459 | 0.418 |
| Constant (train mean) | log t | 0.000 | 0.343 | 0.481 | – | – | – |
| MLP 256, regression | raw \|Δ\| | 0.647 | 0.0049 | 0.0146 | | | |
| MLP 256, ranking + isotonic | raw \|Δ\| | 0.637 | 0.0050 | 0.0148 | | | |
| Influence + isotonic | raw \|Δ\| | 0.147 | 0.0067 | 0.0227 | | | |
| \|Direct\| + isotonic | raw \|Δ\| | 0.254 | 0.0067 | 0.0212 | | | |

R² in the normalised space z = (t − μ_train)/σ_train equals the log-space R² (affine map with train statistics).
MAE and RMSE scale by 1/σ_train = 2.10. All three spaces are in the CSV. A linear-on-log10 calibration of the
baselines is also there: influence 0.298, |direct| 0.230.

What this shows:

- **The ranking objective gives scores, not effect sizes.** The raw λ = 0.9 output has R² ≈ 0.07, and its mean
  per-graph R² is −0.16, as in the original `train.py`. A monotone calibration fit on train recovers R² = 0.58
  without changing the ranking.
- **The learned model is far better at predicting effect sizes than calibrated attribution:** log-space R² 0.60 vs
  0.31. Monotone calibration cannot fix attribution's ranking errors.
- **Objective trade-off:** ranking (λ = 0.9) vs pure regression gives Spearman +0.010 (p = 4e-104, better on 91% of
  prompts) but P@10 −0.010 (p = 2e-5). P@50 is the same.

  At width 256 and an 80-epoch budget, pure regression is slightly better at the top-10. This differs from the width-32
  loss ablation (`artifacts/gnn-loss-ablation`), where P@10 peaked at λ = 0.75–0.9. The 0.1 RankNet weight therefore
  buys global rank order, not top-k precision, at this scale.

## Discrepancies and caveats

- **Node MLP 512 P@10** is 0.592 ± 0.003 vs 0.596 in the report, which is within ~1 std of the seed noise. Sarthak's
  sweep used seeds 0 and 1; we used 0, 1 and 2. Our seed-0 and seed-1 runs give 0.589 and 0.594. The original sweep
  JSONs were never committed, so per-seed equality cannot be checked. Every other headline number matches to 3
  decimals.
- **Random baseline:** the original `train.py --baselines` draws one random vector per batch of 8 graphs with a fixed
  seed: P@10 0.0074, P@50 0.0466, reproduced exactly in `baselines.json`. Our 10 independent seeds give 0.0103 ±
  0.0013 and 0.0499 ± 0.0015, close to the k/n ≈ 0.01 and 0.05 you would expect. The report's 0.007 is a single
  low draw, not a bug in the metric.
- **R² convention:** `train.py` reports the *mean per-graph* R². Our tables use the *pooled* R² over all test nodes.
  Both are in `regression_metrics.csv` (`r2_mean_per_graph`): regression MLP 0.563 per graph, which matches
  `train.py`'s 0.563.
- **Training budget:** all 9 runs early-stopped (patience 12) between epochs 59 and 70 of 80. The regression runs
  were selected on validation R² (new `--select r2` flag in `gnn/train.py`, default unchanged).
- **The 500 FineWeb graphs were not analysed** (reserved for later). Their `train.py` summaries are in
  `runs/*.json` (`test_ood`), e.g. Node MLP 256 at 0.551.
- **Single-seed figure:** Fig. 4 shows seed 0. The metrics tables average 3 seeds.
