# Paired statistical tests (714 test prompts)

Per-prompt metric of a trained model = mean over 3 seeds (no prediction ensembling). Bootstrap: 10,000 prompt resamples, 95% CI of the mean difference. Wilcoxon: two-sided signed-rank.

| A | B | metric | mean A | mean B | Δ (A−B) | 95% bootstrap CI | Wilcoxon p | A better on |
|---|---|---|---|---|---|---|---|---|
| Node MLP 256 (rank) | Circuit-tracer influence | spearman | 0.653 | 0.549 | +0.104 | [+0.100, +0.108] | 3.1e-118 | 98.6% |
| Node MLP 256 (rank) | Circuit-tracer influence | p@10 | 0.595 | 0.360 | +0.235 | [+0.220, +0.250] | 2.1e-95 | 86.3% |
| Node MLP 256 (rank) | Circuit-tracer influence | p@50 | 0.589 | 0.412 | +0.177 | [+0.171, +0.184] | 1.1e-116 | 97.1% |
| Node MLP 256 (rank) | |Direct effect| | spearman | 0.653 | 0.411 | +0.243 | [+0.238, +0.248] | 1.5e-118 | 100.0% |
| Node MLP 256 (rank) | |Direct effect| | p@10 | 0.595 | 0.459 | +0.136 | [+0.125, +0.146] | 1.1e-77 | 81.7% |
| Node MLP 256 (rank) | |Direct effect| | p@50 | 0.589 | 0.418 | +0.171 | [+0.165, +0.178] | 1.5e-117 | 98.0% |
| Node MLP 512 (rank) | Circuit-tracer influence | spearman | 0.655 | 0.549 | +0.106 | [+0.102, +0.109] | 4.0e-118 | 98.6% |
| Node MLP 512 (rank) | Circuit-tracer influence | p@10 | 0.592 | 0.360 | +0.232 | [+0.217, +0.247] | 5.1e-94 | 85.7% |
| Node MLP 512 (rank) | Circuit-tracer influence | p@50 | 0.592 | 0.412 | +0.180 | [+0.174, +0.187] | 5.6e-117 | 97.2% |
| Node MLP 512 (rank) | Node MLP 256 (rank) | spearman | 0.655 | 0.653 | +0.002 | [+0.001, +0.002] | 5.8e-19 | 64.1% |
| Node MLP 512 (rank) | Node MLP 256 (rank) | p@10 | 0.592 | 0.595 | -0.003 | [-0.007, +0.002] | 2.9e-01 | 36.7% |
| Node MLP 512 (rank) | Node MLP 256 (rank) | p@50 | 0.592 | 0.589 | +0.003 | [+0.001, +0.005] | 8.0e-04 | 52.8% |
| Node MLP 256 (rank) | Node MLP 256 (regression) | spearman | 0.653 | 0.644 | +0.010 | [+0.009, +0.010] | 3.9e-104 | 91.3% |
| Node MLP 256 (rank) | Node MLP 256 (regression) | p@10 | 0.595 | 0.605 | -0.010 | [-0.014, -0.006] | 1.6e-05 | 31.5% |
| Node MLP 256 (rank) | Node MLP 256 (regression) | p@50 | 0.589 | 0.590 | -0.001 | [-0.002, +0.001] | 4.7e-01 | 42.6% |
| Circuit-tracer influence | |Direct effect| | spearman | 0.549 | 0.411 | +0.139 | [+0.134, +0.144] | 7.4e-117 | 97.2% |
| Circuit-tracer influence | |Direct effect| | p@10 | 0.360 | 0.459 | -0.099 | [-0.115, -0.084] | 8.5e-29 | 23.8% |
| Circuit-tracer influence | |Direct effect| | p@50 | 0.412 | 0.418 | -0.006 | [-0.013, +0.000] | 7.5e-02 | 42.9% |
| Node MLP 256 (regression) | Circuit-tracer influence | spearman | 0.644 | 0.549 | +0.094 | [+0.091, +0.098] | 4.7e-118 | 97.8% |
| Node MLP 256 (regression) | Circuit-tracer influence | p@10 | 0.605 | 0.360 | +0.245 | [+0.230, +0.259] | 3.4e-99 | 87.8% |
| Node MLP 256 (regression) | Circuit-tracer influence | p@50 | 0.590 | 0.412 | +0.178 | [+0.172, +0.184] | 1.7e-117 | 97.5% |
