# GNN: predicting knockout effects from attribution graphs

Trains a directed, edge-aware GINE (the model in the proposal) to score every feature node of a Gemma-3-1B
attribution graph by its knockout effect, and compares it with the attribution baselines and a node MLP that sees
the same node features but no edges. Data: https://huggingface.co/datasets/mridulag/gemma3-1b-attribution-knockouts
(see `docs/GEMMA3_COUNTERFACTUAL_DATASET.md`).

| File | Purpose |
|---|---|
| `build_dataset.py` | per-prompt `.pt` files -> PyG graphs (node/edge features, labels) + fixed split |
| `model.py` | `Scorer`: encoder -> 4 Directed-GINE layers (or node-only layers) -> linear head |
| `train.py` | training with `L = (1 - lam) * regression + lam * ranking`, evaluation, `--baselines` |
| `run_ablation.sh` | the loss-weight grid, 2 runs at a time on CPU, resumable |
| `summarize_ablation.py` | table (`ablation.md`) and figure (`loss_weight.pdf`) |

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

Results: `artifacts/gnn-loss-ablation/ablation.md` and `loss_weight.png`.
