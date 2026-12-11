# GNN: predicting knockout effects from attribution graphs

Trains directed, edge-aware GNNs (`DirGINE`, `DirGAT`) to score every feature node of a Gemma-3-1B
attribution graph by its knockout effect, and compares it with the attribution baselines and a node MLP that sees
the same node features but no edges. Data: https://huggingface.co/datasets/mridulag/gemma3-1b-attribution-knockouts
(see `docs/GEMMA3_COUNTERFACTUAL_DATASET.md`).

| File | Purpose |
|---|---|
| `build_dataset.py` | per-prompt `.pt` files -> PyG graphs (17 base node features, edge features, labels) + fixed split |
| `model.py` | `Scorer`: encoder -> 4 `DirGINE` layers (or node-only / standard PyG layers) -> linear head |
| `train.py` | training with `L = (1 - lam) * regression + lam * ranking`, evaluation, `--baselines` (RQ1, RQ3) |
| `run_ablation.sh`, `summarize_ablation.py` | loss-weight grid and its table/figure (RQ1) |
| `run_suite.sh`, `slurm_suite.sh`, `slurm_pool.sh`, `summarize_suite.py`, `summarize_sweep.py` | architecture / direction / depth suite and summaries (RQ3) |
| `rq2_rq3_feature_ablation.py` | intrinsic-features-only vs. all-features ablation and JumpReLU margin features (RQ2, RQ3) |
| `dirgat/` | `DirGAT`: signed-path features (`features.py`), JumpReLU threshold features (`threshold_features.py`), model (`models.py`), training (`train_dirgat.py`), joint-pruning faithfulness (`eval_dirgat_faithfulness.py`), latency (`bench_latency.py`) |
| `aq1_generalization.py` | leave-one-family-out training and zero-shot DirGAT transfer (AQ1) |
| `aq1_scale_transfer.py`, `attribution_baselines.py` | zero-shot transfer to Gemma-3-4B/12B and cross-layer transcoders; attribution baselines it compares against (AQ1) |
| `eval_faithfulness.py`, `pack_faithfulness_inputs.py`, `plot_faithfulness.py` | joint circuit-pruning faithfulness for DirGINE (AQ2) |
| `aq2_shift_debias.py` | downstream use: GNN-selected features for gender-shortcut removal on Bias-in-Bios (AQ2) |
| `bench_speed.py`, `plot_speed.py` | wall-clock benchmark vs. knockouts (AQ3) |
| `aq4_mask_surrogate.py` | mask-conditioned GNN for small circuits (AQ4) |
| `visualize_circuit.py`, `plot_label_distribution.py` | helpers for the circuit and label-distribution figures |

```bash
python gnn/build_dataset.py --data <dir of data/*.pt> --out graphs_k16.pt --k 16
bash gnn/run_ablation.sh graphs_k16.pt runs "0 1" "0 0.1 0.25 0.5 0.75 0.9 1" --dim 32 --epochs 8 --patience 3
```

## Setup used for the loss-weight ablation (2026-11-24)

- **Split:** by prompt within each family, 70/15/15: 3,326 train, 712 validation, 714 test graphs.
  The 500 FineWeb graphs are test-only (out of distribution).
- **Graph:** each feature node's and the output node's 16 strongest incoming edges (the proposal says 32; 16 halves
  CPU time).
- **Node inputs:** type, layer, position, activation, direct effect, influence (raw and within-graph rank), and
  in/out degree and weight sums.
- **Edge inputs:** signed weight, and its share of the target's total |input|.
- **Target:** `t = log(1 + 100 |delta|)`, the knockout effect in percent of the logit gap, log-compressed.
- **Regression loss:** mean squared error on `t`.
- **Ranking loss:** RankNet on 4,096 random same-graph node pairs per graph, weighted by `|t_i - t_j|`.
- **Loss normalisation:** each loss is divided by its value for a constant predictor, so `lam` mixes two
  quantities that both start near 1.
- **Model and training:** width 32, 4 layers, Adam with lr 1e-3, 4 graphs per batch, up to 8 epochs. The kept epoch
  is the one with the best validation Spearman.
- **Repeats:** 2 seeds per setting. "+-" is the spread between the two seeds.
- **Metrics:** computed on each test graph's 1,000 feature nodes, then averaged over graphs.
  Spearman(score, |delta|); P@k = overlap of the top-k nodes by score and by |delta|.

Results: `artifacts/rq1-loss-ablation/ablation.md` and `loss_weight.png`.

## Experiment suite for the final report

All runs use the ranking weight settled by the loss ablation (lambda = 0.9), width 128 unless the group varies it,
up to 40 epochs with cosine decay and early stopping on validation Spearman, and 3 seeds. Every learned
configuration is also trained as a node MLP, so each graph model has a same-settings no-edge control.

```bash
python gnn/build_dataset.py --data <dir of data/*.pt> --out graphs_k16.pt --k 16
bash gnn/run_suite.sh graphs_k16.pt runs/suite baselines archs feat     # start with these
JOBS=4 DEVICE=cuda bash gnn/run_suite.sh graphs_k16.pt runs/suite scale lofo only curve
```

| Group | Runs (x 3 seeds) | Question |
|---|---|---|
| `baselines` | influence, \|direct effect\|, random | the floor to beat |
| `scale` | width 32/64/128/256 at 4 layers; depth 2/6/8 at width 128 (GINE and MLP) | does capacity help? |
| `archs` | `dirgine`, `dirgine_in`, `dirgine_out`, `gine_undirected`, `gcn`, `sage`, `gatv2`, `mlp` | does the directed, edge-aware design matter? |
| `lofo` | leave each family out of train + val (GINE and MLP) | does it transfer to an unseen family? |
| `only` | train on one family (170 graphs each, equal sizes), test on all | the train-family x test-family grid |
| `feat` | all features vs. no attribution features (`--drop-features attribution`) | can message passing recover what attribution encodes? |
| `curve` | 100 / 300 / 1000 / all training graphs | how many labelled graphs are needed? |

`feat` and `curve` reuse the `arch_dirgine` / `arch_mlp` runs for their "all" settings. Outputs land in
`<runs_dir>/<name>__seed<k>.{json,log,pt}`; `summarize_suite.py` writes `suite.md`. Each results JSON carries
per-graph test metrics (`per_graph`) so any two runs can be compared with a paired test.

Environment knobs: `SEEDS`, `JOBS` (parallel runs), `THREADS`, `DEVICE` (auto picks cuda, then mps, then cpu),
`DIM`, `COMMON` (extra `train.py` arguments for every run), `ONLY_MAX_TRAIN`.

Cost: the loss-ablation runs (width 32) took about 4 minutes per epoch on 2 CPU threads. Width 128 is several
times slower on CPU, so the full suite (about 150 runs) wants a GPU; `baselines archs feat` alone is 30 runs.
To try k = 32 edges per node (the proposal's setting), rebuild with `--k 32` and point the suite at that file.

### On a SLURM cluster

```bash
ACCOUNT=<account> PARTITION=<partition> SETUP='source ~/envs/attrgnn/bin/activate' \
  bash gnn/slurm_suite.sh /abs/path/graphs_k16.pt /abs/path/runs/suite scale lofo only curve
```

If the cluster caps *jobs* per account rather than GPUs (Negishi's gpu QOS allows 2 running jobs), use
`slurm_pool.sh` instead: a few multi-GPU jobs, `SLOTS` runs per GPU, every slot pulling the next command from one
shared queue, so no GPU idles behind a slow chunk. Submit all pool jobs in one call (re-running it resets the queue).

```bash
ACCOUNT=<account> PARTITION=gpu QOS=normal JOBS=2 GPUS=2 SLOTS=5 BASELINES=1 DATA_K32=/abs/graphs_k32.pt \
  SETUP='source /abs/venv/bin/activate' bash gnn/slurm_pool.sh /abs/graphs_k16.pt /abs/runs sweep archs feat
python gnn/summarize_sweep.py --runs /abs/runs   # sweep.md, sweep_capacity.png, sweep_curves.png
```

The `sweep` group is the scaling study: Directed GINE width {128, 256, 512} x depth {4, 6, 8} (2 seeds), node MLP
width {256, 512}, lr x batch size at 256x6, dropout x weight decay at 512x8, 16k ranking pairs, and k = 32 edges
(with `DATA_K32`), all with up to 80 epochs / patience 12. Training now logs Spearman on a fixed 300-graph probe of
the training set every epoch (`train_spearman` in `history`), so under- and overfitting can be told apart.
`build_dataset.py --workers N` converts files in parallel (identical output). AMD GPUs need the ROCm torch wheel.

Each array task runs `PER_TASK` (default 4) queue entries in parallel on one GPU, with `MEM` (default 8G) of RAM
per run, since every run loads the whole dataset. Resubmitting the same command queues only the runs without a
results JSON. Copy the `*.json` files from several machines into one directory and `summarize_suite.py` merges them.
