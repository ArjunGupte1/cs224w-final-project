# Joint feature-mask sanity check

Baseline target-versus-competitor margin: **5.250000**.

All-kept mask maximum full-logit error: **0** (tolerance 0.0001).

Top-64 selected mask margin: **5.250000**; retained-margin ratio **1.000000**; signed margin change **+0.000000**.

Mask only selected graph feature candidates; features outside this set remain in the original network. Error/input/output nodes are untouched. At intervention sites preserve current-input MLP residual error; downstream original computation recomputes.

Top64 is an exploratory graph-selected mask; graph ranks target-logit edges while faithfulness is measured on the fixed target-versus-competitor margin. This is not full-network feature ablation or proof the displayed graph is a complete circuit.
