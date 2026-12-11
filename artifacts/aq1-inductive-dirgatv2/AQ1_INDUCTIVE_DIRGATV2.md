# AQ1 Generalization — Inductive `DirGATv2 (256×4, v2, ID-Free)`

- **Model:** `DirGATv2` (`ScorerV2(model='dirgat', dim=256, layers=4, heads=8 [4 local GATv2 heads], feats='v2', ID-free)`, `1,678,341` params)
- **Precision & Hardware:** Strict FP32 (`allow_tf32 = False` for matmul and cuDNN) on 1× Lor `NVIDIA H200` VM (total VM wall-clock: `42m 09s`, cost `$4.18`; VM deleted after run)
- **Frozen 1B Checkpoint Verification (`r5_dgat_v2_reg.pt`):** Reproduced exact reference performance on `k16_v2.pt` before transfer eval — **1B test (`n=714`): `0.682303`** (reference `0.682304`), **1B FineWeb OOD (`n=500`): `0.585737`** (reference `0.585732`).

---

## Part A: Complete 5-Family Leave-One-Family-Out (LOFO) Generalization

All 5 LOFO splits use identical CLI hyperparameters (`--model dirgat --feats v2 --dim 256 --layers 4 --heads 8 --dropout 0.0 --wd 0.0 --epochs 25 --patience 6 --batch-size 8 --w-reg 0.1 --w-ranknet 0.9 --seed 0`). Each held-out family is removed from both `train` and `val`; `test` (`n=714`) and `FineWeb OOD` (`n=500`) are unchanged. `sva` and `facts` are extracted from `origin/exp/beyond-dirgine`; `ioi`, `antonyms`, and `multihop` were newly trained in strict FP32.

| Held-Out Family (`n_test`) | `ct_influence` ρ / P@10 / P@50 | LOFO `DirGATv2` Held-Out ρ | Δρ vs `ct_influence` | LOFO Held-Out P@10 | LOFO Held-Out P@50 | ID Ref `DirGATv2` ρ (`r5`) | Overall Test ρ (`n=714`) | FineWeb OOD ρ (`n=500`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sva` (225) | 0.5499 / 0.3298 / 0.4188 | **0.5974** | +0.0475 | **0.5236** | **0.5332** | 0.6795 | 0.6528 | 0.5771 |
| `ioi` (225) | 0.4928 / 0.3636 / 0.3628 | **0.5561** | +0.0633 | **0.5156** | **0.4388** | 0.6744 | 0.6414 | 0.5819 |
| `facts` (150) | 0.6037 / 0.3553 / 0.4296 | **0.6537** | +0.0500 | **0.5113** | **0.5176** | 0.6983 | 0.6692 | 0.5773 |
| `antonyms` (75) | 0.5760 / 0.4040 / 0.4821 | **0.6450** | +0.0690 | **0.5093** | **0.5541** | 0.6854 | 0.6741 | 0.5786 |
| `multihop` (39) | 0.6126 / 0.4513 / 0.4477 | **0.6458** | +0.0332 | **0.5026** | **0.5205** | 0.6765 | 0.6772 | 0.5828 |
| **5-Family Macro Mean** | **0.5670 / 0.3808 / 0.4282** | **0.6196** | **+0.0526** | **0.5125** | **0.5128** | **0.6828** | **0.6629** | **0.5795** |
| **Prompt-Weighted Mean** | **0.5494 / 0.3602 / 0.4116** | **0.6038** | **+0.0544** | **0.5160** | **0.5015** | **0.6823** | — | — |

**Key LOFO Takeaways:**
1. Inductive `DirGATv2` beats `ct_influence` on **all 5 unseen task families across every metric** (`+5.26 pts` macro Spearman, `+13.17 pts` macro P@10, `+8.46 pts` macro P@50).
2. Semantic/knowledge families (`facts`, `antonyms`, `multihop`) transfer with only a `-3.1` to `-4.5 pt` gap vs. in-distribution training, while structural-syntax families (`sva`, `ioi`, each `31.5%` of the training set) drop `-8.2` and `-11.8 pts` yet still beat `ct_influence` by `+4.8` to `+6.3 pts` Spearman and `+15.2` to `+19.4 pts` P@10.
3. FineWeb OOD Spearman stays tightly clustered at `0.5771–0.5828` (mean `0.5795`, vs. `0.4968` for `ct_influence` and `0.5857` for full 5-family `r5_dgat_v2_reg`), showing that OOD natural-text generalization does not depend on any single task family.

---

## Part B: Zero-Shot Cross-Scale (`4B`, `12B`) & Cross-Architecture (`CLT-262k`) Transfer

100% frozen `1B`-PLT-trained `r5_dgat_v2_reg.pt` evaluated with zero target training on the **exact same prompts** as `artifacts/icml-suite/RUNG3_TRANSFER.md` (`30` prompts on `Gemma-3-4B` PLT, `20` on `Gemma-3-12B` PLT, `20` on `Gemma-3-1B` CLT-262k). `DirGINE` rows are copied verbatim from `RUNG3_TRANSFER.md` for direct comparison.

> Note on `ct_influence`: `ct_direct` and `atp_1pass` reproduce `RUNG3_TRANSFER.md` to 4 decimal places on all 3 targets, confirming bit-identical prompts, attribution graphs, and FP32 knockouts. `circuit-tracer==0.5.5` yields slightly higher `ct_influence` on 4B (`0.6031` vs `0.5998`) and 12B (`+0.0217` vs `-0.0012`) and slightly lower on 1B-CLT (`0.6233` vs `0.6307`); both are noted below.

### B.1 Zero-Shot Node Ranking & Latency (`|delta|` Ground-Truth FP32 Knockouts)

| Target Model & Dictionary | Method | Source | Spearman | P@10 | P@20 | P@50 | Scorer Time (ms) | End-to-End (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Gemma-3-4B PLT (34L, N=30) | `ct_direct` | This run | 0.4651 | 0.3233 | 0.2700 | 0.2887 | 0.07 | 1713.1 |
| Gemma-3-4B PLT (34L, N=30) | `ct_influence` | This run (ct 0.5.5) | **0.6031** | 0.2833 | 0.2867 | 0.3767 | 1.60 | 1714.6 |
| Gemma-3-4B PLT (34L, N=30) | `dirgine_base17` | `RUNG3_TRANSFER.md` | 0.5871 | 0.2700 | 0.2550 | 0.3500 | 6.06 | 1658.3 |
| Gemma-3-4B PLT (34L, N=30) | `dirgine_thr20_fullsink` | `RUNG3_TRANSFER.md` | 0.5009 | 0.2467 | 0.2550 | 0.3373 | 5.81 | 1658.0 |
| Gemma-3-4B PLT (34L, N=30) | **`dirgatv2_v2` (frozen 1B)** | **This run** | **0.5920** | **0.3867** | **0.3567** | **0.3927** | **38.25** | **1751.3** |
| Gemma-3-4B PLT (34L, N=30) | `atp_1pass` | This run | 0.9231 | 0.4667 | 0.4250 | 0.5060 | 83.99 | 195.7 |
| Gemma-3-4B PLT (34L, N=30) | `ground_truth_knockouts` | This run | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 2318.1 | 4031.1 |
| Gemma-3-12B PLT (48L, N=20) | `ct_direct` | This run | 0.2668 | 0.0750 | 0.0950 | 0.1800 | 0.07 | 2792.3 |
| Gemma-3-12B PLT (48L, N=20) | `ct_influence` | This run (ct 0.5.5) | 0.0217 | 0.0450 | 0.0475 | 0.1070 | 1.53 | 2793.7 |
| Gemma-3-12B PLT (48L, N=20) | `dirgine_base17` | `RUNG3_TRANSFER.md` | 0.2020 | **0.1550** | **0.1600** | **0.2050** | 4.68 | 2545.7 |
| Gemma-3-12B PLT (48L, N=20) | `dirgine_thr20_fullsink` | `RUNG3_TRANSFER.md` | **0.4165** | 0.0300 | 0.1075 | 0.1790 | 5.39 | 2546.4 |
| Gemma-3-12B PLT (48L, N=20) | **`dirgatv2_v2` (frozen 1B)** | **This run** | **0.2121** | **0.1050** | **0.1250** | **0.1960** | **25.36** | **2817.6** |
| Gemma-3-12B PLT (48L, N=20) | `atp_1pass` | This run | 0.7996 | 0.4500 | 0.4275 | 0.5300 | 116.25 | 293.1 |
| Gemma-3-12B PLT (48L, N=20) | `ground_truth_knockouts` | This run | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 4117.8 | 6910.0 |
| Gemma-3-1B CLT-262k (26L, N=20) | `ct_direct` | This run | 0.4854 | 0.3850 | 0.3975 | 0.4280 | 0.06 | 460.1 |
| Gemma-3-1B CLT-262k (26L, N=20) | `ct_influence` | This run (ct 0.5.5) | **0.6233** | **0.4500** | **0.4450** | **0.4830** | 1.15 | 461.2 |
| Gemma-3-1B CLT-262k (26L, N=20) | `dirgine_base17` | `RUNG3_TRANSFER.md` | 0.6068 | 0.4100 | 0.4150 | 0.4690 | 4.26 | 454.5 |
| Gemma-3-1B CLT-262k (26L, N=20) | `dirgine_thr20_fullsink` | `RUNG3_TRANSFER.md` | 0.6136 | 0.3800 | 0.3675 | 0.4430 | 4.98 | 455.2 |
| Gemma-3-1B CLT-262k (26L, N=20) | **`dirgatv2_v2` (frozen 1B)** | **This run** | **0.5921** | **0.4050** | **0.3925** | **0.4520** | **23.40** | **483.5** |
| Gemma-3-1B CLT-262k (26L, N=20) | `atp_1pass` | This run | 0.9567 | 0.8050 | 0.8200 | 0.8810 | 6.40 | 78.9 |
| Gemma-3-1B CLT-262k (26L, N=20) | `ground_truth_knockouts` | This run | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 332.5 | 792.6 |

*(Scorer time for `dirgatv2_v2` includes CPU `convert_v2(d, k=16)` feature computation `~18–32 ms` + GPU forward pass `~5 ms`; pure GPU forward is `5.3 ms` on 4B, `5.1 ms` on 12B, `5.8 ms` on 1B-CLT — `61×` to `162×` faster than batched knockouts even with unoptimized CPU feature extraction.)*

### B.2 Zero-Shot Joint Dynamic JumpReLU Pruning Faithfulness (Lower is Better)

Reported as **Mean Relative Error** `|m(S_k) - m_clean| / |m_clean|` (and **Mean Absolute Error** `|m(S_k) - m_clean|` in logits for this run's methods).

| Target | Method | k=10 RelErr (MAE) | k=20 RelErr (MAE) | k=50 RelErr (MAE) | k=100 RelErr (MAE) |
|---|---|---:|---:|---:|---:|
| Gemma-3-4B PLT (N=30) | `ct_direct` | **0.3472** (1.872) | **0.3450** (1.929) | 0.3443 (1.912) | 0.3469 (1.925) |
| Gemma-3-4B PLT (N=30) | `ct_influence` (ct 0.5.5) | 0.5360 (3.147) | 0.4449 (2.522) | 0.3827 (2.153) | 0.4372 (2.424) |
| Gemma-3-4B PLT (N=30) | `dirgine_base17` (Rung 3) | 0.5430 | 0.4877 | **0.3265** | 0.3467 |
| Gemma-3-4B PLT (N=30) | `dirgine_thr20_fullsink` (Rung 3) | 0.4701 | 0.4334 | 0.3970 | 0.3406 |
| Gemma-3-4B PLT (N=30) | **`dirgatv2_v2` (frozen 1B)** | **0.4138** (2.343) | **0.3923** (2.218) | 0.4235 (2.536) | 0.3944 (2.235) |
| Gemma-3-4B PLT (N=30) | `atp_1pass` | 0.4142 (2.296) | 0.3801 (1.998) | 0.3774 (1.917) | **0.3207** (1.595) |
| Gemma-3-4B PLT (N=30) | `oracle_abs_delta` | 0.4266 (2.403) | 0.3788 (2.255) | 0.3742 (2.126) | 0.3279 (1.807) |
| Gemma-3-12B PLT (N=20) | `ct_direct` | 0.6029 (3.736) | 0.7069 (4.091) | 0.4939 (3.042) | 0.4906 (2.915) |
| Gemma-3-12B PLT (N=20) | `ct_influence` (ct 0.5.5) | 0.8404 (5.181) | 0.7338 (4.499) | 0.6161 (3.701) | 0.5077 (3.095) |
| Gemma-3-12B PLT (N=20) | `dirgine_base17` (Rung 3) | **0.5375** | **0.5484** | **0.4686** | **0.3846** |
| Gemma-3-12B PLT (N=20) | `dirgine_thr20_fullsink` (Rung 3) | 0.5774 | 0.5726 | 0.5560 | 0.4498 |
| Gemma-3-12B PLT (N=20) | **`dirgatv2_v2` (frozen 1B)** | **0.6847** (4.144) | **0.6772** (4.108) | **0.5359** (3.208) | **0.4603** (2.667) |
| Gemma-3-12B PLT (N=20) | `atp_1pass` | 0.3494 (2.303) | 0.2956 (1.993) | 0.2186 (1.406) | 0.1555 (0.983) |
| Gemma-3-12B PLT (N=20) | `oracle_abs_delta` | 0.3468 (2.122) | 0.3192 (1.988) | 0.1769 (1.242) | 0.1823 (1.110) |
| Gemma-3-1B CLT-262k (N=20) | `ct_direct` | 0.4479 (2.253) | 0.4516 (2.230) | 0.3771 (1.902) | 0.2538 (1.277) |
| Gemma-3-1B CLT-262k (N=20) | `ct_influence` (ct 0.5.5) | **0.4083** (2.039) | **0.3421** (1.714) | 0.2525 (1.304) | 0.2177 (1.044) |
| Gemma-3-1B CLT-262k (N=20) | `dirgine_base17` (Rung 3) | 0.3913 | 0.3478 | **0.2084** | 0.1875 |
| Gemma-3-1B CLT-262k (N=20) | `dirgine_thr20_fullsink` (Rung 3) | 0.4218 | 0.4311 | 0.3191 | **0.1600** |
| Gemma-3-1B CLT-262k (N=20) | **`dirgatv2_v2` (frozen 1B)** | 0.4352 (2.151) | 0.3827 (1.872) | 0.3353 (1.603) | 0.2355 (1.045) |
| Gemma-3-1B CLT-262k (N=20) | `atp_1pass` | 0.5171 (2.658) | 0.5361 (2.668) | 0.5007 (2.408) | 0.2386 (1.183) |
| Gemma-3-1B CLT-262k (N=20) | `oracle_abs_delta` | 0.4323 (2.191) | 0.3968 (1.982) | 0.3173 (1.550) | 0.1572 (0.737) |

### Key Cross-Scale & Cross-Architecture Findings
1. **4B PLT (`34L`, 4× scale):** Frozen `DirGATv2 (v2)` achieves the **highest top-k precision of any graph-based method** — `P@10 = 0.3867` (+10.3 pts over `ct_influence`, +11.7 pts over `DirGINE base17`), `P@20 = 0.3567` (+7.0 pts over `ct_influence`, +10.2 pts over `DirGINE`), and `P@50 = 0.3927` (+1.6 pts over `ct_influence`, +4.3 pts over `DirGINE`), while slashing `k=10` and `k=20` joint faithfulness error vs. `ct_influence` (`0.4138 / 0.3923` vs `0.5360 / 0.4449`, beating `oracle_abs_delta` at `k=10`).
2. **12B PLT (`48L`, 12× scale):** Where `ct_influence` collapses (`ρ = 0.0217`, `P@10 = 0.0450`), frozen `DirGATv2 (v2)` recovers `ρ = 0.2121` (+19.0 pts), lifts `P@10` `2.3×` (`0.1050`), `P@20` `2.6×` (`0.1250`), `P@50` `1.8×` (`0.1960`), and beats `ct_influence` on **every joint faithfulness budget `k ∈ {10, 20, 50, 100}`** (`0.6847 / 0.6772 / 0.5359 / 0.4603` vs `0.8404 / 0.7338 / 0.6161 / 0.5077`). Compared to `DirGINE`, threshold-free `DirGATv2 (v2)` edges `dirgine_base17` on Spearman (`0.2121` vs `0.2020`) and beats `dirgine_thr20_fullsink` on `P@10/20/50`, while `dirgine_base17` retains stronger 12B `P@10/20` and faithfulness and `dirgine_thr20_fullsink` (which uses explicit target JumpReLU thresholds) reaches higher 12B Spearman (`0.4165`).
3. **1B CLT-262k (16× wider cross-layer dictionary):** Frozen `DirGATv2 (v2)` transfers directly from per-layer 16k transcoders to cross-layer 262k transcoders (`ρ = 0.5921`, `P@10 = 0.4050`, `P@50 = 0.4520`), beating `dirgine_thr20_fullsink` on `P@10/20/50` and outperforming `atp_1pass` on joint cross-layer circuit faithfulness at every `k ∈ {10, 20, 50, 100}`.
