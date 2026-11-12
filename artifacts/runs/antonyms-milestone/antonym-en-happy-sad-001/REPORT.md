# One-prompt knockout validation

Baseline: 'sad' (37968) versus 'un' (549); margin **1.250000**.

1024 labeled nodes; 16 received repeated/independent/restoration checks. All recorded checks passed.

Graph score below is the signed direct edge into the target logit. It is not a margin-matched attribution baseline.

| Node (layer_feature_position) | Token | Target graph edge | Baseline margin | Knockout margin | Signed change | Normalized effect | log1p magnitude |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0_1903_1 | "The" | 0.000603 | 1.250000 | 1.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_2455_1 | "The" | -0.002426 | 1.250000 | 1.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_6101_1 | "The" | -0.024170 | 1.250000 | 1.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_6113_1 | "The" | 0.020996 | 1.250000 | 1.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_8008_1 | "The" | -0.014893 | 1.250000 | 1.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_8397_1 | "The" | 0.011902 | 1.250000 | 1.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_8404_1 | "The" | 0.022217 | 1.250000 | 1.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_8722_1 | "The" | -0.017334 | 1.250000 | 1.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_10317_1 | "The" | -0.011047 | 1.250000 | 1.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_12163_1 | "The" | -0.022339 | 1.250000 | 1.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_12698_1 | "The" | 0.005188 | 1.250000 | 1.125000 | +0.125000 | +0.100000 | 0.095310 |
| 0_13076_1 | "The" | -0.030396 | 1.250000 | 1.125000 | +0.125000 | +0.100000 | 0.095310 |
| 0_13905_1 | "The" | -0.022095 | 1.250000 | 1.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_16061_1 | "The" | -0.014343 | 1.250000 | 1.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_400_2 | " opposite" | 0.008240 | 1.250000 | 1.125000 | +0.125000 | +0.100000 | 0.095310 |
| 0_423_2 | " opposite" | -0.009155 | 1.250000 | 1.125000 | +0.125000 | +0.100000 | 0.095310 |

Mean single-knockout forward time: 0.0331s. Measurement loop including repeats, independent patches, restoration, and disk writes: 38.40s.

Primary operation: original MLP output minus selected activation times decoder vector; attention and downstream original computation recompute. Current-input reconstruction residual at intervention site preserved.

Checks: baseline and graph activation alignment; baseline repeat; empty and set-to-original no-ops; repeats, independent decoder patch, and restoration on the declared validation sample; hook-state cleanup on all forwards.

Limitations: one prompt; candidate selection and validation coverage recorded in config/summary; bfloat16 can quantize small effects to zero; this operation does not evaluate joint masking or train a model.
