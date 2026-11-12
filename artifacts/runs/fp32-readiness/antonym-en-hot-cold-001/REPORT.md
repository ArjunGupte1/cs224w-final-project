# One-prompt knockout validation

Baseline: 'cold' (41132) versus 'cool' (17792); margin **2.203184**.

64 labeled nodes; 16 received repeated/independent/restoration checks. All recorded checks passed.

Graph score below is the signed direct edge into the target logit. It is not a margin-matched attribution baseline.

| Node (layer_feature_position) | Token | Target graph edge | Baseline margin | Knockout margin | Signed change | Normalized effect | log1p magnitude |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0_15366_5 | "hot" | 0.118167 | 2.203184 | 2.134251 | +0.068933 | +0.031288 | 0.030809 |
| 2_4693_5 | "hot" | -0.329196 | 2.203184 | 2.225485 | -0.022301 | -0.010122 | 0.010071 |
| 3_339_3 | " of" | -0.172763 | 2.203184 | 2.174570 | +0.028614 | +0.012988 | 0.012904 |
| 3_15843_5 | "hot" | -0.358644 | 2.203184 | 2.192669 | +0.010515 | +0.004773 | 0.004761 |
| 4_7879_5 | "hot" | -0.446181 | 2.203184 | 2.132231 | +0.070953 | +0.032205 | 0.031697 |
| 4_11626_5 | "hot" | 0.295498 | 2.203184 | 2.206532 | -0.003347 | -0.001519 | 0.001518 |
| 5_614_5 | "hot" | -0.155326 | 2.203184 | 2.200903 | +0.002281 | +0.001035 | 0.001035 |
| 6_4328_5 | "hot" | 0.168108 | 2.203184 | 2.217503 | -0.014318 | -0.006499 | 0.006478 |
| 6_7601_5 | "hot" | -0.255777 | 2.203184 | 2.202312 | +0.000872 | +0.000396 | 0.000396 |
| 6_15037_5 | "hot" | 1.330816 | 2.203184 | 2.167170 | +0.036015 | +0.016347 | 0.016214 |
| 7_3548_5 | "hot" | -0.673700 | 2.203184 | 2.259579 | -0.056395 | -0.025597 | 0.025275 |
| 8_11858_5 | "hot" | -0.425491 | 2.203184 | 2.182665 | +0.020519 | +0.009313 | 0.009270 |
| 8_1988_7 | " is" | 0.222214 | 2.203184 | 2.223713 | -0.020529 | -0.009318 | 0.009275 |
| 9_9502_5 | "hot" | -0.170901 | 2.203184 | 2.176472 | +0.026712 | +0.012124 | 0.012052 |
| 15_14178_5 | "hot" | 1.582615 | 2.203184 | 2.174362 | +0.028822 | +0.013082 | 0.012997 |
| 15_15591_5 | "hot" | 0.196310 | 2.203184 | 2.313019 | -0.109835 | -0.049853 | 0.048650 |

Mean single-knockout forward time: 0.0325s. Measurement loop including repeats, independent patches, restoration, and disk writes: 4.00s.

Primary operation: original MLP output minus selected activation times decoder vector; attention and downstream original computation recompute. Current-input reconstruction residual at intervention site preserved.

Checks: baseline and graph activation alignment; baseline repeat; empty and set-to-original no-ops; repeats, independent decoder patch, and restoration on the declared validation sample; hook-state cleanup on all forwards.

Limitations: one prompt; candidate selection and validation coverage recorded in config/summary; FP32 measurements still require numerical sensitivity checks; this operation does not evaluate joint masking or train a model.
