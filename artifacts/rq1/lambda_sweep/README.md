# RQ1 loss-weight (λ) sweep: Node MLP 256

Loss = (1 − λ)·MSE + λ·RankNet, λ ∈ {0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0}, seeds 0, 1, 2. The training config is the
same as the RQ1 MLP runs (`gnn/train.py --model mlp --dim 256 --layers 4 --epochs 80 --patience 12 --cosine
--batch-size 8 --lr 1e-3 --pairs 4096`, 17 base features, the 3,326 / 712 / 714 split of
`mridulag/gemma3-1b-attribution-knockouts` @ `e97cec3f`). Only `--lam` changes.

* λ = 0 reuses `../runs/mlp_d256_reg_seed*`, selected on val R² (`--select r2`).
* λ = 0.9 reuses `../runs/mlp_d256_rank_seed*`.
* λ ∈ {0.1, 0.25, 0.5, 0.75, 1.0} are new: `runs/mlp_d256_lam{λ}_seed{s}.json/.log`, and the state dicts are in
  `checkpoints/`. They were selected on val Spearman, the train.py default. The input normalisation is identical to
  `../checkpoints/input_norm.pt`.

## Results (714 test prompts, mean ± std over 3 seeds)

| λ | Spearman ρ | P@10 | P@50 | Pooled R² (log target) | Mean per-graph R² |
|---|---|---|---|---|---|
| 0 | 0.6439 ± 0.0003 | 0.6050 ± 0.0018 | 0.5896 ± 0.0009 | 0.603 ± 0.001 | 0.563 ± 0.000 |
| 0.1 | 0.6445 ± 0.0003 | 0.6004 ± 0.0021 | 0.5873 ± 0.0020 | 0.602 ± 0.001 | 0.562 ± 0.001 |
| 0.25 | 0.6452 ± 0.0003 | 0.6015 ± 0.0012 | 0.5903 ± 0.0027 | 0.602 ± 0.001 | 0.560 ± 0.003 |
| 0.5 | 0.6476 ± 0.0005 | 0.6010 ± 0.0018 | 0.5906 ± 0.0005 | 0.587 ± 0.003 | 0.539 ± 0.006 |
| 0.75 | 0.6506 ± 0.0004 | 0.6032 ± 0.0010 | 0.5905 ± 0.0012 | 0.495 ± 0.008 | 0.412 ± 0.012 |
| 0.9 | 0.6535 ± 0.0007 | 0.5950 ± 0.0046 | 0.5891 ± 0.0002 | 0.069 ± 0.017 | −0.163 ± 0.024 |
| 1.0 | 0.6548 ± 0.0004 | 0.5356 ± 0.0021 | 0.5672 ± 0.0000 | −38.4 ± 9.0 | −53.8 ± 12.3 |
| *Influence* | 0.5494 | 0.3602 | 0.4116 | 0.314 (isotonic) | 0.232 (isotonic) |
| *\|Direct effect\|* | 0.4105 | 0.4594 | 0.4177 | | |

The metric conventions are those of `gnn/rq1/analyze.py`: tie-averaged Spearman and stable-sort P@k per prompt,
averaged over prompts. R² uses the raw model output against t = log(1 + 100·|Δ|), pooled over all 711,136 test
feature nodes, and also as the mean of per-graph R². The λ = 0 and 0.9 rows reproduce `../ranking_metrics.csv` and
`../regression_metrics.csv` exactly.

Reading the table:
* Spearman rises steadily with λ, but the whole range is only +0.011 (0.644 → 0.655).
* P@10 and P@50 stay flat (about 0.60 and 0.59) up to λ = 0.75. P@10 falls at 0.9, and both fall sharply at λ = 1
  (P@10 −0.07).
* Calibration lasts much longer than the R² at λ = 0.9 suggests. R² holds to λ ≈ 0.5 and is still 0.50 at 0.75. It
  collapses only at λ = 0.9 and becomes meaningless at λ = 1, where the output has no scale anchor.
* λ = 0.75 gets nearly the top Spearman (0.651), keeps the full top-k precision, and has R² = 0.50, which is above
  calibrated influence (0.31).

Files: `lambda_sweep_metrics.csv` (mean/std per λ), `lambda_sweep_per_seed.csv`, `runs/`, `checkpoints/`, and
`../figures/fig6_lambda_sweep.{png,svg}`.

## Reproduce

The runs used one L4 GPU VM (16 vCPU, 96 GB) with all 15 runs in parallel at `--threads 1`, about 88 s per epoch and
about 105 min of wall time. The VM was deleted after the copy.

```bash
# on the VM, after gnn/rq1/run_rq1.sh's download + build steps
python gnn/train.py --data graphs_k16.pt --out lam/mlp_d256_lam{λ}_seed{s}.json --model mlp --layers 4 --epochs 80 \
    --patience 12 --cosine --batch-size 8 --lr 1e-3 --pairs 4096 --device cuda --threads 1 --dim 256 --lam {λ} --seed {s}
python gnn/rq1/export_preds.py --data graphs_k16.pt --runs lam --out lambda_bundle.npz --norm-out lam_norm.pt
# locally
uv run --with numpy,scipy,pandas,scikit-learn,matplotlib python gnn/rq1/lambda_sweep.py \
    --rq1-bundle artifacts/rq1/local_only/bundle.npz --sweep-bundle artifacts/rq1/local_only/lambda_bundle.npz --out artifacts/rq1
```
