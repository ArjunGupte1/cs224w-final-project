# RQ2: does message passing improve causal prediction over node features alone?

Trained Dec 10, 2026, on one L40S GPU VM (deleted after the copy). Data, split, graph (k = 16) and metrics are
identical to RQ1 (`artifacts/rq1/README.md`): 3,326 / 712 / 714 prompts, plus 500 FineWeb out-of-distribution
prompts.

## Design

The node MLP and four standard GNNs share the same encoder, depth, residual + LayerNorm block and linear head
(`gnn/model.py`). Only the message-passing step differs:

| Model | Message passing (on the undirected graph) |
|---|---|
| Node MLP | none: each node sees only its own features |
| GCN | `GCNConv`, degree-normalised mean, no edge features |
| GraphSAGE | `SAGEConv`, mean aggregation, no edge features |
| GATv2 | `GATv2Conv`, 4 heads, edge features (signed weight, input share) |
| GINE | GINE-style sum of ReLU(h_u + W e_uv), edge features, direction discarded |

There are two input sets:

* **All 17 features**: the RQ1 node features.
* **Intrinsic only (8)**: node type (×4), layer, position, last-position flag, log activation. This set drops the 9
  precomputed graph summaries: direct effect (+ rank), influence (+ rank), in/out degree, and input/output weight
  sums. Without them, any graph information has to come from message passing.

Training is width 256, 4 layers, λ = 0.9 (0.1 MSE + 0.9 RankNet, 4,096 pairs), AdamW lr 1e-3, batch 8, cosine
schedule, **40 epochs, patience 6**, and checkpoint selection on validation Spearman. The runs use **seed 0 only**.

> Because of the deadline, these runs use 1 seed and a 40-epoch budget instead of RQ1's 3 seeds and 80 epochs. The
> node MLP was retrained with the same budget, so every comparison here is matched. For reference, the 40-epoch MLP
> (0.651) is 0.003 below RQ1's 80-epoch MLP (0.653), and the base-17 GNN numbers match Sarthak's 80-epoch runs to
> within 0.002 (SAGE 0.677 vs 0.678, GATv2 0.674 vs 0.675, GCN 0.662 vs 0.664). RQ1's 3-seed std for the MLP is
> under 0.001, so seed noise is far smaller than every effect reported here.

## Results (714 test prompts)

| Inputs | Model | Spearman | P@10 | P@50 | Calibrated R² | FineWeb Spearman |
|---|---|---|---|---|---|---|
| — | Circuit-tracer influence | 0.549 | 0.360 | 0.412 | 0.314 | 0.497 |
| — | \|Direct effect\| | 0.411 | 0.459 | 0.418 | 0.278 | 0.393 |
| All 17 | Node MLP | 0.651 | 0.593 | 0.585 | 0.582 | 0.552 |
| All 17 | GCN | 0.662 | 0.602 | 0.604 | 0.606 | 0.568 |
| All 17 | **GraphSAGE** | **0.677** | **0.621** | 0.621 | **0.624** | 0.571 |
| All 17 | GATv2 | 0.674 | 0.618 | **0.622** | 0.618 | 0.575 |
| All 17 | GINE | 0.663 | 0.596 | 0.605 | 0.608 | **0.578** |
| Intrinsic | Node MLP | 0.508 | 0.296 | 0.375 | 0.274 | 0.498 |
| Intrinsic | GCN | 0.624 | 0.572 | 0.567 | 0.508 | 0.552 |
| Intrinsic | GraphSAGE | 0.637 | 0.590 | 0.587 | 0.529 | 0.548 |
| Intrinsic | **GATv2** | **0.644** | **0.593** | **0.596** | **0.550** | 0.557 |
| Intrinsic | GINE | 0.631 | 0.570 | 0.574 | 0.520 | **0.567** |

Calibrated R² is an isotonic fit of each score to t = log(1 + 100|Δ|) on the training nodes, pooled over all 711,136
test feature nodes. The raw R² of λ = 0.9 outputs is not meaningful (0.03–0.14), because ranking-trained scores have
no fixed scale (see the RQ1 λ-sweep). Both are in `main_metrics.csv`.

**Paired gain over the node MLP with the same inputs** (`paired_tests.csv`; 95% bootstrap CI over prompts; Wilcoxon):

| Inputs | GNN | Δ Spearman [95% CI] | wins | Δ P@10 [95% CI] |
|---|---|---|---|---|
| All 17 | GCN | +0.011 [+0.010, +0.012] | 83% | +0.010 [+0.001, +0.018] |
| All 17 | GraphSAGE | +0.026 [+0.025, +0.027] | 95% | +0.029 [+0.020, +0.037] |
| All 17 | GATv2 | +0.023 [+0.022, +0.024] | 91% | +0.025 [+0.015, +0.034] |
| All 17 | GINE | +0.013 [+0.012, +0.014] | 86% | +0.003 [−0.005, +0.011] (n.s.) |
| Intrinsic | GCN | +0.117 [+0.114, +0.119] | 100% | +0.276 [+0.260, +0.293] |
| Intrinsic | GraphSAGE | +0.129 [+0.126, +0.132] | 100% | +0.295 [+0.278, +0.311] |
| Intrinsic | GATv2 | +0.137 [+0.134, +0.140] | 100% | +0.298 [+0.281, +0.315] |
| Intrinsic | GINE | +0.123 [+0.120, +0.126] | 100% | +0.275 [+0.259, +0.291] |

Every Spearman difference has a Wilcoxon p below 1e-77. The intrinsic-only node MLP scores *below* influence (−0.042
Spearman, −0.065 P@10).

## Takeaways

1. **With all 17 features, message passing helps modestly but consistently.** The gain is +0.011 to +0.026 Spearman,
   and the best GNN (GraphSAGE) wins on 95% of prompts. It also holds on FineWeb (+0.016 to +0.026).
2. **The 17-feature node MLP is strong because we handed it precomputed graph summaries.** Remove them and the node
   MLP collapses from 0.651 to 0.508, below influence. P@10 halves, from 0.593 to 0.296.
3. **Message passing recovers almost all of that information from the raw graph.** On intrinsic features alone,
   every GNN reaches 0.62–0.64 Spearman and 0.57–0.59 P@10. That is above influence and close to the
   17-feature node MLP, and each GNN beats the intrinsic node MLP on all 714 prompts. GATv2, the only standard model
   that weighs neighbours with learned attention over edge features, recovers the most.
4. **Message passing helps on every family** (`fig6_per_family`), most on antonyms, SVA and IOI.

## Figures (`figures/`, PNG 300 dpi + SVG)

| File | Shows |
|---|---|
| `fig1_gnn_vs_mlp` | Spearman, P@10, P@50 and calibrated R² for the node MLP and the four GNNs (all 17 features), with baseline reference lines |
| `fig2_graph_summary_ablation` | **Key figure**: all 17 features vs intrinsic only, per model |
| `fig3_gain_over_mlp` | paired gain over the node MLP with 95% CIs, for both input sets |
| `fig4_precision_at_k` | P@k for k = 5 to 500, for both input sets |
| `fig5_per_prompt` | per-prompt Spearman, best GNN vs node MLP |
| `fig6_per_family` | GNN gain over the node MLP by task family |
| `fig7_fineweb` | in-distribution vs FineWeb Spearman |

Other files: `main_metrics.csv`, `paired_tests.csv`, `per_family_metrics.csv`, `per_prompt_metrics.csv`,
`per_seed_results.csv`, `regression_metrics_per_seed.csv`, `training_curves.csv`, `runs/*.json|log` (train.py
output) and `checkpoints/*.pt`. `local_only/` (git-ignored) holds the per-node prediction bundle.

## Earlier evidence on the same question (DirGINE, not re-verified here)

| Source | Comparison | Result | Raw runs in repo? |
|---|---|---|---|
| `artifacts/gnn-loss-ablation/ablation.md` | DirGINE vs node MLP, width 32, every λ in {0, …, 1}, 2 seeds | GNN ahead at every λ (+0.013 to +0.018 Spearman) | yes |
| `gnn-next/RESULTS.md` (final-submission branch) | DirGINE vs MLP, 30 epochs; per-family models | gap persists (0.642 vs 0.624) and holds for every family | yes |
| Sarthak's report (PDF, Dec 3) | DirGINE 512×4 vs MLP 512, 80 epochs | 0.677 vs 0.655, GNN wins on 95.5% of prompts | no |
| `gnn-thresholds/THRESHOLDS.md` (Mridul, final-submission branch) | DirGINE vs MLP on intrinsic features (2 seeds, "fullsink" output edges) | 0.644 vs 0.518 | no: summary only |

The new runs reproduce Mridul's intrinsic-feature result with four standard GNNs on the unmodified graph (node MLP
0.508 vs his 0.518; GNNs 0.624–0.644 vs his DirGINE 0.644).

## Reproduce

```bash
SEEDS=0 EPOCHS=40 PATIENCE=6 BASE_MLP=mlp JOBS=10 bash gnn/rq2/run_rq2.sh /root/rq2   # 10 runs, ~2 h on one L40S
uv run --with numpy,scipy,pandas,scikit-learn,matplotlib python gnn/rq2/analyze_rq2.py \
    --rq1-bundle artifacts/rq1/local_only/bundle.npz --rq2-bundle artifacts/rq2/local_only/rq2_bundle.npz \
    --runs artifacts/rq2/runs --out artifacts/rq2
```

`gnn/rq1/export_preds.py` now applies each run's `--drop-features` column selection. Earlier runs are unaffected,
because their JSONs list all 17 features.
