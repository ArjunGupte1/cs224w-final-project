# JumpReLU Threshold-Margin & Intrinsic Message-Passing Ablation

> Configuration names used by `gnn/rq2_rq3_feature_ablation.py` and its result files: `intrinsic8` = the 8 intrinsic node features only (type, layer, position, activation; no precomputed graph summaries); `jumprelu` = the 17 base features plus 3 JumpReLU threshold-margin features; `fullsink` = keep every edge into the output node instead of only its 16 strongest.

Controlled 32-run ablation (`2` seeds × `80` epochs, $\lambda = 0.9$, cosine schedule, batch size `8`) on `714` held-out test graphs + `500` FineWeb OOD graphs (`gnn/rq2_rq3_feature_ablation.py`, MatX L40S jobs `18950393`, `18951523`, `18952796`).

## 1. Decomposing Precomputed Graph Summaries vs. Learned Message Passing (`256 × 4`, 2 seeds)

| Node & Edge Features | Model | Test Spearman | P@10 | P@50 | FineWeb OOD |
|---|---|---:|---:|---:|---:|
| `circuit-tracer` influence (linear baseline) | — | 0.5490 | 0.3600 | 0.4120 | 0.4970 |
| `intrinsic8` (type, layer, pos, `log_act` — zero graph summaries) | Node MLP | 0.5184 ± 0.0024 | 0.3047 | 0.3835 | 0.4905 |
| `intrinsic8` + directed edges (`fullsink`) | **DirGINE** | **0.6439 ± 0.0007** | **0.5616** | **0.5872** | **0.5565** |
| `intrinsic8` + 3 JumpReLU threshold-margin features (`11` dims) | Node MLP | 0.5583 ± 0.0009 | 0.3818 | 0.4567 | 0.4773 |
| `intrinsic8` + 3 JumpReLU margins + cliff-flip edges (`fullsink`) | **DirGINE** | **0.6467 ± 0.0005** | **0.5631** | **0.5883** | 0.5543 |
| `base` (adds precomputed `influence`, `direct`, degrees, sums) | Node MLP | 0.6531 ± 0.0003 | 0.5947 | 0.5904 | 0.5498 |
| `base` + 2 edges (`orig`) | **DirGINE** | **0.6743 ± 0.0000** | **0.6183** | **0.6230** | **0.5728** |
| `jumprelu` (`base` + `log_thr`, `log_margin`, `log(act/thr)`) | Node MLP | 0.6606 ± 0.0004 | 0.5980 | 0.6046 | 0.5464 |
| `jumprelu` + 4 cliff-flip edges + `fullsink` | **DirGINE** | **0.6762 ± 0.0006** | **0.6197** | **0.6272** | **0.5780** |

## 2. Scaled `512 × 4` Comparison (2 seeds)

| Node & Edge Features (`512 × 4`, 2 seeds) | Model | Test Spearman | P@10 | P@50 | FineWeb OOD |
|---|---|---:|---:|---:|---:|
| `base` | Node MLP | 0.6549 ± 0.0001 | 0.5927 | 0.5933 | 0.5519 |
| `jumprelu` | Node MLP | 0.6625 ± 0.0001 | 0.6073 | 0.6078 | 0.5448 |
| `base` + 2 edges (`orig`) | DirGINE | 0.6774 ± 0.0001 | 0.6261 | 0.6287 | 0.5712 |
| **`jumprelu` + 4 cliff-flip edges + `fullsink`** | **DirGINE** | **0.6795 ± 0.0003** | **0.6314** | **0.6321** | **0.5758** |

- **Intrinsic message passing (`intrinsic8`):** Without precomputed `influence`/`direct`/degree summaries, `DirGINE` beats `Node MLP` by **`+0.1255` Spearman** and **`+25.7 pts` P@10**, winning on **`100.0%` of test prompts** (`714 / 714`, paired $z = +91.3$).
- **JumpReLU threshold margins + cliff-flip edges + `fullsink` (`512 × 4`):** Lifts `DirGINE` to **`0.6795` Spearman**, **`63.14%` P@10**, **`63.21%` P@50**, and **`0.5758` FineWeb OOD** (`0.5780` at `256 × 4`), statistically significant on both ID ($z = +6.45, +5.92$) and FineWeb OOD ($z = +4.76, +6.97$).
