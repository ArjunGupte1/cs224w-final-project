# RQ1: can learned models predict causal importance better than linear attribution?

This folder holds the reproduction and completion of RQ1 on branch `exp/beyond-dirgine`. It covers Sarthak's
node-only MLP (no message passing), compared against random, |direct effect| and circuit-tracer influence on the
714 in-distribution test prompts. The answers are in `FINDINGS.md`.

## Reproduce

All training ran on one L4 GPU VM (8 vCPU, 64 GB RAM). The VM was deleted after the copy.

```bash
# on a CUDA machine with torch + torch_geometric + huggingface_hub
bash gnn/rq1/run_rq1.sh /root/rq1            # download (pinned rev) -> build -> baselines -> validate -> 9 runs -> export
#   = python gnn/build_dataset.py --data /root/rq1/hf/data --out graphs_k16.pt --k 16 --seed 0 --workers 8
#     python gnn/train.py --data graphs_k16.pt --out runs/baselines.json --baselines --seed 0
#     python gnn/rq1/validate_dataset.py --raw hf/data --graphs graphs_k16.pt --out validation.json
#     python gnn/train.py --data graphs_k16.pt --model mlp --layers 4 --epochs 80 --patience 12 --cosine \
#            --batch-size 8 --lr 1e-3 --pairs 4096 --dim {256,512} --lam 0.9 --seed {0,1,2}          # ranking MLPs
#     python gnn/train.py ... --dim 256 --lam 0 --select r2 --seed {0,1,2}                            # regression MLPs
#     python gnn/rq1/export_preds.py --data graphs_k16.pt --runs runs --out bundle.npz --norm-out runs/input_norm.pt
# locally (CPU), from the copied bundle:
uv run --with numpy,scipy,pandas,scikit-learn,matplotlib python gnn/rq1/analyze.py \
    --bundle artifacts/rq1/local_only/bundle.npz --runs artifacts/rq1/runs --out artifacts/rq1
```

Dataset: `mridulag/gemma3-1b-attribution-knockouts`, revision `e97cec3f433068af2e0258339c6e305a2664a4fc`. The
5,252 `data/*.pt` files were used as-is. No graphs or labels were regenerated.

## Audited configuration (what produced Sarthak's node-MLP numbers)

The report and blog numbers (Node MLP 256x4: 0.653 / 0.595 / 0.589; 512x4: 0.655 / 0.596 / 0.591) come from the
`sweep` group of `gnn/run_suite.sh` (lines 66-72). It was launched through `gnn/slurm_pool.sh` (`SWEEP_SEEDS` default
"0 1"), and its result JSONs were never committed. Every setting below was read from the code.

| Item | Value | Where |
|---|---|---|
| Graph | k = 16 strongest incoming edges per feature / output node (irrelevant to the MLP, which ignores edges) | `gnn/README.md`, `build_dataset.py --k` |
| Node inputs (17) | is_feature, is_error, is_token, is_output, layer/L, position/(T-1), is_last_position, log1p(act), symlog(100·direct/|m|), rank01(|direct|), log10(influence)/8+1, rank01(influence), log1p(in_deg), symlog(in_sum), symlog(in_abs_sum), log1p(out_deg), symlog(out_abs_sum) | `build_dataset.py` `FEATURES`, `convert()` |
| Input normalisation | z-score with mean and std over all nodes of the 3,326 training graphs (std clamped at 1e-6) | `train.py` (`norm`). Saved as `checkpoints/input_norm.pt` |
| No feature-ID / v2 / messages | `--model mlp` = `NoGraphLayer`: edges unused | `model.py` |
| Architecture | encoder Linear(17,d)–ReLU–Linear(d,d), then 4 × [h ← LayerNorm(h + Linear(d,d)–ReLU–Linear(d,d)(h))], then head Linear(d,1). No dropout (0.0) | `model.py` `Scorer`, `NoGraphLayer`, `mlp()` |
| Params | d=256: 599,041; d=512: 2,377,729 | run JSONs `n_params` |
| Optimiser | AdamW, lr 1e-3, weight decay 0 | `train.py` (`--lr`, `--wd` defaults) |
| Schedule | CosineAnnealingLR, T_max = 80 epochs (stepped per epoch) | `--cosine --epochs 80` |
| Batch | 8 graphs per step (shuffled, generator seed = 1000·seed + epoch) | `--batch-size 8` |
| Budget / early stop | up to 80 epochs, patience 12 on the selection metric | sweep `LONG` |
| Selection | epoch with the best mean per-graph **validation Spearman** (ranking runs). RQ1 regression runs use `--select r2` (best mean per-graph val R²) | `train.py`. The `--select` flag was added in RQ1 and its default keeps the original behaviour |
| Seeds | `torch.manual_seed(seed)`, pair sampler `Generator(seed)`. Original sweep used seeds 0 and 1. RQ1 uses 0, 1, 2 | `run_suite.sh` `SWEEP_SEEDS` |
| Target | t = log(1 + 100·|delta|), delta = knockout effect / clean logit gap. No per-graph normalisation of t | `build_dataset.py` |
| Regression loss | MSE(s, t) on feature nodes / Var(t over all training feature nodes) | `train.py` `reg_const` |
| Ranking loss | RankNet: for each graph, 4,096 pairs (i, j) of feature nodes drawn uniformly with replacement (i = j possible), loss softplus(−(s_i − s_j)·sign(t_i − t_j)) weighted by |t_i − t_j|, normalised by Σ|t_i − t_j|, then divided by log 2. Tied targets get weight 0, so they drop out | `train.py` `rank_loss` |
| Objective | L = (1 − λ)·L_reg + λ·L_rank, with λ = 0.9 (= 0.1·reg + 0.9·rank). Regression control: λ = 0 | `--lam` |
| Split | by prompt, stratified by family, 70/15/15 with `random.Random(0)` over sorted ids. FineWeb (500) is test-only OOD | `build_dataset.py` |
| Eval mask | `label_mask` = feature nodes only. Error, token and logit nodes are never scored | `build_dataset.py`, `train.py evaluate` |
| Original metrics | per graph: Spearman with ordinal ranks (argsort, ties by order), P@k by `torch.topk`, then mean over graphs | `train.py graph_metrics` |

## Files

| Path | Content |
|---|---|
| `FINDINGS.md` | answers to the RQ1 questions, discrepancies |
| `dataset_validation.md` / `.json` | split, eligibility, missing / non-finite, ties, duplicates, leakage |
| `ranking_metrics.csv` | per method: Spearman (tie-averaged and original ordinal), P@{5..500}, ±std over seeds, 95% bootstrap CI |
| `per_seed_results.csv` | the same per seed (trained models: 0-2; random: 10 seeds) |
| `per_prompt_metrics.csv` | every method × seed × test prompt |
| `per_family_metrics.csv` | Spearman / P@10 / P@50 per family |
| `regression_metrics.csv` (+ `_per_seed.csv`) | R², MAE, RMSE in log-target, normalised-target and raw-|Δ| space. Calibrated baselines |
| `statistical_tests.json` / `.md` | paired bootstrap CIs and Wilcoxon signed-rank tests |
| `training_curves.csv`, `figures/training_curves.*` | per-epoch loss, train-probe and val metrics of all 9 runs |
| `figures/fig1..fig5.*` | blog figures (PNG 300 dpi + SVG) |
| `configs/*.json` | exact args of every run (from the run JSONs) |
| `runs/*.json, *.log` | the `train.py` outputs: history, val/test/FineWeb summaries, per-graph test metrics |
| `checkpoints/` | state dicts + `index.json` + `input_norm.pt` (see below) |
| `baselines.json` | original `train.py --baselines` output on the rebuilt data |
| `local_only/` (git-ignored) | `bundle.npz`: per-node predictions of all 9 checkpoints for all 5,252 graphs |
| `test_predictions.npz` | per-node test predictions (714 graphs) of all 9 checkpoints + delta / target / influence / direct |

### Loading a checkpoint (for RQ2)

```python
import sys, torch; sys.path.insert(0, 'gnn')
from model import Scorer
norm = torch.load('artifacts/rq1/checkpoints/input_norm.pt')
m = Scorer(17, 2, dim=256, layers=4, model='mlp'); m.load_state_dict(torch.load('artifacts/rq1/checkpoints/mlp_d256_rank_seed0.pt'))
score = m(((g.x - norm['mean']) / norm['std']), g.edge_index, g.edge_attr)[g.label_mask]   # g from graphs_k16.pt
```
