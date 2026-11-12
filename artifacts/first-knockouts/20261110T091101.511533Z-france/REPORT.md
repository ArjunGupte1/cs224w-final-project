# One-prompt knockout validation

Baseline: ' Paris' (7127) versus ' France' (6081); margin **5.250000**.

All sanity checks passed for 16 sampled nodes from 1024 candidates.

Graph score below is the signed direct edge into the Paris logit. It is not a margin-matched attribution baseline.

| Node (layer_feature_position) | Token | Paris graph edge | Baseline margin | Knockout margin | Signed change | Normalized effect | log1p magnitude |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24_476_26 | ":" | -3.000000 | 5.250000 | 5.687500 | -0.437500 | -0.083333 | 0.080043 |
| 19_712_26 | ":" | 2.921875 | 5.250000 | 4.312500 | +0.937500 | +0.178571 | 0.164303 |
| 24_6394_26 | ":" | -2.796875 | 5.250000 | 5.875000 | -0.625000 | -0.119048 | 0.112478 |
| 21_5943_26 | ":" | 2.421875 | 5.250000 | 3.500000 | +1.750000 | +0.333333 | 0.287682 |
| 24_3772_26 | ":" | 2.156250 | 5.250000 | 5.687500 | -0.437500 | -0.083333 | 0.080043 |
| 25_8906_26 | ":" | -1.992188 | 5.250000 | 4.375000 | +0.875000 | +0.166667 | 0.154151 |
| 25_6085_26 | ":" | -1.625000 | 5.250000 | 6.062500 | -0.812500 | -0.154762 | 0.143894 |
| 18_3495_26 | ":" | 1.132812 | 5.250000 | 5.125000 | +0.125000 | +0.023810 | 0.023530 |
| 12_2082_13 | " Berlin" | 0.057861 | 5.250000 | 5.312500 | -0.062500 | -0.011905 | 0.011834 |
| 0_8316_6 | " capital" | -0.033691 | 5.250000 | 5.250000 | +0.000000 | +0.000000 | 0.000000 |
| 0_6078_3 | " What" | -0.022461 | 5.250000 | 5.375000 | -0.125000 | -0.023810 | 0.023530 |
| 1_13886_11 | "A" | -0.013428 | 5.250000 | 5.312500 | -0.062500 | -0.011905 | 0.011834 |
| 5_12821_13 | " Berlin" | 0.009766 | 5.250000 | 5.375000 | -0.125000 | -0.023810 | 0.023530 |
| 1_2609_22 | " France" | 0.020264 | 5.250000 | 5.250000 | +0.000000 | +0.000000 | 0.000000 |
| 7_11973_26 | ":" | -0.018311 | 5.250000 | 5.250000 | +0.000000 | +0.000000 | 0.000000 |
| 18_5424_13 | " Berlin" | 0.030884 | 5.250000 | 5.375000 | -0.125000 | -0.023810 | 0.023530 |

Mean single-knockout forward time: 0.0506s. Measurement loop including repeats, independent patches, restoration, and disk writes: 5.42s.

Primary operation: original MLP output minus selected activation times decoder vector; attention and downstream original computation recompute. Current-input reconstruction residual at intervention site preserved.

Checks: saved baseline alignment; live graph activation alignment; baseline repeat; empty and set-to-original no-ops; two knockout repetitions; independent decoder patch; unmodified restoration after every knockout; hook-state cleanup.

Limitations: one exploratory prompt; nonuniform 16-node sample; bfloat16 can quantize small effects to zero; no joint masking, full-graph ranking, pilot, or training.
