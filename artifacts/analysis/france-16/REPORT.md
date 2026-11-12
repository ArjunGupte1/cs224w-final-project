# Attribution versus knockout: preliminary diagnostic

Both graph baselines score the target logit; knockouts measure the fixed target-minus-competitor margin. These descriptive results are not a matched-metric benchmark. Subset results rank only labeled nodes and may reflect selection bias.

Coverage: **16/1024** selected graph features. All reported baselines rank the same labeled nodes.

| Baseline | Spearman vs knockout magnitude |
| --- | ---: |
| Direct attribution (target only) | 0.7545177540029121 |
| Circuit-tracer node influence (target only) | 0.8214867854232889 |

| Baseline | k | Shared top-k nodes | Overlap fraction |
| --- | ---: | ---: | ---: |
| Direct attribution (target only) | 1 | 0 | 0.0 |
| Direct attribution (target only) | 5 | 3 | 0.6 |
| Direct attribution (target only) | 10 | 7 | 0.7 |
| Direct attribution (target only) | 25 | N/A | N/A: insufficient labels |
| Direct attribution (target only) | 50 | N/A | N/A: insufficient labels |
| Circuit-tracer node influence (target only) | 1 | 0 | 0.0 |
| Circuit-tracer node influence (target only) | 5 | 3 | 0.6 |
| Circuit-tracer node influence (target only) | 10 | 8 | 0.8 |
| Circuit-tracer node influence (target only) | 25 | N/A | N/A: insufficient labels |
| Circuit-tracer node influence (target only) | 50 | N/A | N/A: insufficient labels |

Direct attribution uses absolute direct edge weight. Knockout importance uses absolute margin change.

circuit-tracer compute_node_influence: absolute adjacency normalized by incoming-edge sums, propagated backward over graph paths. Single output seeded with weight 1; probability weighting would rescale all node scores equally. This is node-influence ranking, not the complete threshold-and-edge prune_graph procedure.

average ranks for Spearman; graph row then node ID for top-k

Correlation is undefined for constant scores or fewer than two nodes; reported as null.

No GNN is trained or evaluated. These results do not evaluate jointly selected circuits.

![Attribution and knockout scatterplots](comparison.png)

Input SHA256: `8e3356aa49b4bc6dd4cb0f7ffeca031d39d6e938ff351caae835da8e8dda9dd1`.
