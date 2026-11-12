# One-prompt knockout validation

Baseline: 'cold' (41132) versus 'cool' (17792); margin **2.250000**.

1024 labeled nodes; 16 received repeated/independent/restoration checks. All recorded checks passed.

Graph score below is the signed direct edge into the target logit. It is not a margin-matched attribution baseline.

| Node (layer_feature_position) | Token | Target graph edge | Baseline margin | Knockout margin | Signed change | Normalized effect | log1p magnitude |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0_354_1 | "The" | 0.014038 | 2.250000 | 2.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_478_1 | "The" | -0.023682 | 2.250000 | 2.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_1903_1 | "The" | 0.034912 | 2.250000 | 2.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_2364_1 | "The" | -0.013428 | 2.250000 | 2.125000 | +0.125000 | +0.055556 | 0.054067 |
| 0_2455_1 | "The" | -0.002502 | 2.250000 | 2.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_6101_1 | "The" | -0.013916 | 2.250000 | 2.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_8008_1 | "The" | -0.049072 | 2.250000 | 2.125000 | +0.125000 | +0.055556 | 0.054067 |
| 0_8404_1 | "The" | -0.007568 | 2.250000 | 2.125000 | +0.125000 | +0.055556 | 0.054067 |
| 0_8569_1 | "The" | 0.012512 | 2.250000 | 2.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_8722_1 | "The" | 0.010742 | 2.250000 | 2.125000 | +0.125000 | +0.055556 | 0.054067 |
| 0_9147_1 | "The" | -0.025391 | 2.250000 | 2.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_9348_1 | "The" | 0.016479 | 2.250000 | 2.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_10317_1 | "The" | -0.020020 | 2.250000 | 2.125000 | +0.125000 | +0.055556 | 0.054067 |
| 0_12163_1 | "The" | -0.007416 | 2.250000 | 2.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_12698_1 | "The" | 0.050781 | 2.250000 | 2.125000 | +0.125000 | +0.055556 | 0.054067 |
| 0_13076_1 | "The" | -0.018433 | 2.250000 | 2.250000 | +0.000000 | +0.000000 | 0.000000 |

Mean single-knockout forward time: 0.0329s. Measurement loop including repeats, independent patches, restoration, and disk writes: 37.51s.

Primary operation: original MLP output minus selected activation times decoder vector; attention and downstream original computation recompute. Current-input reconstruction residual at intervention site preserved.

Checks: baseline and graph activation alignment; baseline repeat; empty and set-to-original no-ops; repeats, independent decoder patch, and restoration on the declared validation sample; hook-state cleanup on all forwards.

Limitations: one prompt; candidate selection and validation coverage recorded in config/summary; bfloat16 can quantize small effects to zero; this operation does not evaluate joint masking or train a model.
