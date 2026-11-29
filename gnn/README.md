# GNN knockout-effect prediction

Trains a directed, edge-aware GINE (the model in the proposal) to score every feature node of a Gemma-3-1B
attribution graph by its knockout effect, and compares it with the attribution baselines and a node MLP that sees
the same node features but no edges. Data: https://huggingface.co/datasets/mridulag/gemma3-1b-attribution-knockouts
(see `docs/GEMMA3_COUNTERFACTUAL_DATASET.md`).

| File | Purpose |
|---|---|
| `build_dataset.py` | Per-prompt `.pt` files and optional conditional labels to PyG graphs and a fixed split |
| `model.py` | `Scorer`: encoder -> 4 Directed-GINE layers (or node-only layers) -> linear head |
| `train.py` | Individual knockout MSE with optional conditional weighting, evaluation, and `--baselines` |
| `run_ablation.sh` | Matched individual-only and conditional DirGINE runs, two at a time on CPU |
| `plot_conditional_ablation.py` | Validates the saved run settings and plots the 30-epoch comparison |
| `summarize_ablation.py` | Reads the archived ranking-weight ablation results |

## Conditional knockout loss

For each retained feature edge \(U \to A\), measure the logit margin with \(U\) knocked out and with
both \(U\) and \(A\) knocked out. The signed conditional effect is \(m_{-U} - m_{-U,-A}\). The second row
zeros A's live feature contribution after U is removed. Both measurements use FP32 with downstream Gemma
computation enabled. The full collector puts the two measurements in one forward batch and reuses the
upstream-only row for pairs with the same upstream feature. With `--engine cached`, a joint row starts from
the upstream-only activations at A's layer, applies the decoder patch, and runs through the remaining layers.
The cached engine keeps at most `32 * --pair-batch` pairs' hidden states on the device at once. Reducing
`--pair-batch` reduces that bound as well as the forward batch size. Edge selection uses the same top-`k`
nonzero incoming edges as the GNN, with one intervention per feature-node predecessor. Token, error, and
output nodes serve as graph context.

For each A, average the signed effects over its incoming feature edges, divide by the clean reference margin,
and apply `log1p(100 * abs(delta))`, the same transform used for the individual knockout target. This gives a
nonnegative conditional weight \(c_i\). Opposite signed effects can cancel in the mean. Nodes with no
incoming feature edge use \(c_i=0\).

The score \(\hat y_i\) predicts the individual knockout target \(y_i\). The conditional objective adds
\(c_i(\hat y_i-y_i)^2\) to the ordinary squared error, giving a total loss of
\(\operatorname{mean}_i[(1+c_i)(\hat y_i-y_i)^2]\) across feature nodes. Larger conditional effects put
more weight on the individual prediction error. Both terms reach zero when the score matches the individual
target. The control uses ordinary MSE.

## Prepare the data and run the ablation

Use the original [Gemma-3 dataset environment](../docs/GEMMA3_COUNTERFACTUAL_DATASET.md#reproduce) for
collection and `torch-geometric` for building and training. `GEMMA3_GRAPH_DIR` points to the existing
per-prompt graph files. `AG_SCRATCH_ROOT` points to your scratch project directory.

```bash
out="$AG_SCRATCH_ROOT/conditional-knockout-loss-ablation"
python scripts/gemma3/collect_conditional_knockouts.py --data "$GEMMA3_GRAPH_DIR" \
    --out "$out/labels-k16" --k 16
python gnn/build_dataset.py --data "$GEMMA3_GRAPH_DIR" --conditional-dir "$out/labels-k16" \
    --out "$out/graphs-k16.pt" --k 16
```

The collector writes `provenance.json` into the label directory. It resolves Hub checkpoints to immutable
revisions and hashes local model files. Before skipping a completed sidecar, it verifies that the checkpoint
identities, prompt tokens, answer and foil, activations, reference margin, and measured pairs still match.
The dataset builder applies the same checks when joining labels. Use a new label directory for changed
checkpoints or graph inputs. A trusted pre-provenance archive can be rebuilt with
`--allow-legacy-conditional-labels`; its checkpoints and original graph inputs cannot be reverified. Existing
packed datasets can be used directly for training.

Use `--ids` with a newline-delimited prompt ID file to collect on the training split only. Use `--shard i/n`
for disjoint shards with a shared output directory. The `--check-pairs` option compares sampled pairs with
Circuit Tracer. Training with the conditional objective requires complete labels for the selected training
graphs. Evaluation uses the original individual knockout metrics and validation Spearman for checkpoint
selection.

When ready to start training, use the same architecture and schedule in both arms.

```bash
bash gnn/run_ablation.sh "$out/graphs-k16.pt" "$out/runs" "0 1" \
    --dim 32 --epochs 30 --patience 6 --cosine
```

The launcher sets the dataset, output, model, objective, seed, and thread count. Pass shared settings such
as width and epoch budget as extra options. The comparison plotter checks the saved run settings before
applying its model, loss, and architecture labels.

## Archived ranking-weight ablation (2026-11-24)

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
