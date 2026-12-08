# Joint-Pruning Faithfulness Evaluation (Gemma-3-1B, FP32)

- Prompts evaluated: **714** in-distribution test + **200** FineWeb OOD.
- Parity checks across all 914 prompts: max clean activation error `5.08e-02`, max clean margin diff `1.45e-04`, max 1-node knockout diff vs dataset `5.63e-05`.
- **Exact faithfulness** = `1 - |m_clean - m_kept_k| / |m_clean|` (1.0 = exact match to full model; penalizes both drops and overshoots).
- **Retained margin ratio** = `m_kept_k / m_clean`.
- **Necessity disruption** = `|m_clean - m_drop_k| / |m_clean|` when ablating *only* the top-k nodes (higher = those k nodes mattered more).

## In-distribution test set (mean exact faithfulness by k)

| Method | k=0 | k=10 | k=20 | k=50 | k=100 | k=200 | k=500 |
|---|---|---|---|---|---|---|---|
| True |knockout| (oracle) | 0.470 | 0.507 | 0.564 | 0.645 | 0.723 | 0.813 | 0.941 |
| True signed knockout (+ first) | 0.470 | 0.467 | 0.384 | 0.100 | -0.252 | -0.715 | -1.239 |
| Directed GINE (ours) | 0.470 | 0.495 | 0.585 | 0.675 | 0.730 | 0.814 | 0.919 |
| Node MLP (no edges) | 0.470 | 0.482 | 0.568 | 0.649 | 0.712 | 0.807 | 0.918 |
| Influence (circuit-tracer) | 0.470 | 0.550 | 0.596 | 0.651 | 0.703 | 0.767 | 0.898 |
| |Direct effect| | 0.470 | 0.445 | 0.467 | 0.546 | 0.598 | 0.656 | 0.799 |
| Random | 0.470 | 0.472 | 0.475 | 0.480 | 0.492 | 0.507 | 0.606 |

## In-distribution test set (mean retained margin ratio `m_kept / m_clean`)

| Method | k=0 | k=10 | k=20 | k=50 | k=100 | k=200 | k=500 |
|---|---|---|---|---|---|---|---|
| True |knockout| (oracle) | 0.649 | 0.596 | 0.647 | 0.740 | 0.815 | 0.892 | 0.979 |
| True signed knockout (+ first) | 0.649 | 1.054 | 1.290 | 1.740 | 2.181 | 2.697 | 3.237 |
| Directed GINE (ours) | 0.649 | 0.586 | 0.702 | 0.800 | 0.839 | 0.929 | 0.990 |
| Node MLP (no edges) | 0.649 | 0.576 | 0.675 | 0.747 | 0.824 | 0.921 | 0.983 |
| Influence (circuit-tracer) | 0.649 | 0.740 | 0.769 | 0.780 | 0.816 | 0.871 | 0.958 |
| |Direct effect| | 0.649 | 0.552 | 0.564 | 0.636 | 0.689 | 0.743 | 0.909 |
| Random | 0.649 | 0.647 | 0.652 | 0.661 | 0.689 | 0.730 | 0.872 |

## In-distribution test set (necessity: mean `|m_clean - m_drop_k| / |m_clean|`)

| Method | drop 5 | drop 10 | drop 20 | drop 50 | drop 100 |
|---|---|---|---|---|---|
| True |knockout| (oracle) | 0.348 | 0.360 | 0.405 | 0.452 | 0.459 |
| True signed knockout (+ first) | 0.549 | 0.746 | 0.966 | 1.246 | 1.417 |
| Directed GINE (ours) | 0.302 | 0.317 | 0.361 | 0.403 | 0.422 |
| Node MLP (no edges) | 0.289 | 0.319 | 0.353 | 0.389 | 0.420 |
| Influence (circuit-tracer) | 0.252 | 0.327 | 0.357 | 0.409 | 0.441 |
| |Direct effect| | 0.263 | 0.283 | 0.310 | 0.345 | 0.384 |
| Random | 0.031 | 0.049 | 0.070 | 0.118 | 0.169 |

## FineWeb OOD (mean exact faithfulness by k)

| Method | k=0 | k=10 | k=20 | k=50 | k=100 | k=200 | k=500 |
|---|---|---|---|---|---|---|---|
| True |knockout| (oracle) | 0.747 | 0.761 | 0.786 | 0.830 | 0.880 | 0.934 | 0.984 |
| True signed knockout (+ first) | 0.747 | 0.833 | 0.855 | 0.853 | 0.770 | 0.653 | 0.512 |
| Directed GINE (ours) | 0.747 | 0.772 | 0.795 | 0.842 | 0.890 | 0.934 | 0.974 |
| Node MLP (no edges) | 0.747 | 0.772 | 0.797 | 0.837 | 0.878 | 0.932 | 0.976 |
| Influence (circuit-tracer) | 0.747 | 0.789 | 0.814 | 0.869 | 0.906 | 0.939 | 0.979 |
| |Direct effect| | 0.747 | 0.765 | 0.780 | 0.810 | 0.839 | 0.876 | 0.942 |
| Random | 0.747 | 0.748 | 0.749 | 0.759 | 0.770 | 0.795 | 0.874 |
