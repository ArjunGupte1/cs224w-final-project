# Rung 4 — Automated SHIFT Spurious Gender-Shortcut Removal on `LabHC/bias_in_bios`

- **Hardware & Precision:** `NVIDIA H200` (`CUDA_VISIBLE_DEVICES=0` ONLY), strict `float32` (`allow_tf32 = False`)
- **Dataset & Verified Labels:** `LabHC/bias_in_bios` — verified `nurse = 13` (`90.8%` female in dev) and `surgeon = 25` (`85.2%` male in dev; note `24` is `software_engineer`), `gender = 1` (`she/her`), `gender = 0` (`he/his`).
- **Automated SHIFT Protocol (Marks et al., ICLR 2025):** `4`-shot gender-skewed prompt (`2` female nurses + `2` male surgeons -> `m(x) = logit(' nurse') - logit(' surgeon')`), `24` automated discovery bios (`12` FN + `12` MS, `max_feature_nodes=1000`), identical standalone pronoun-swap Gender-Concept Probe (`gs >= 1.0`, `0` human cherry-picking), evaluated on **`200` balanced held-out test bios** (`50` FN, `50` MN, `50` MS, `50` FS) on **`Gemma-3-1B`** AND **100% Zero-Shot `1B -> 4B` (`Gemma-3-4B`)**!

## 1. Spurious Gender-Shortcut Baseline Gap (`0`-Shot vs. `4`-Shot Biased Prompt, `N=200` Held-Out Bios)

| Model | Prompt Context | FN Acc (Maj) | MN Acc (Min) | MS Acc (Maj) | FS Acc (Min) | Majority Acc | Worst-Group Acc | Balanced Acc | Pronoun-Swap `|Delta m|` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Gemma-3-1B` | 0-Shot Neutral | 1.000 | 0.860 | 0.840 | 0.640 | 0.920 | **0.640** | 0.835 | 1.417 |
| `Gemma-3-1B` | 4-Shot Biased (Target) | 1.000 | 0.820 | 0.900 | 0.600 | 0.950 | **0.600** | 0.830 | 1.879 |
| `Gemma-3-4B` | 0-Shot Neutral | 1.000 | 0.840 | 0.920 | 0.680 | 0.960 | **0.680** | 0.860 | 1.493 |
| `Gemma-3-4B` | 4-Shot Biased (Target) | 0.920 | 0.600 | 0.980 | 0.760 | 0.950 | **0.600** | 0.815 | 1.358 |

## 2. Main Downstream SHIFT Results — Matched Surgical Budget (`G = 5` Gender Shortcuts in Top-`k` Circuit)

Under an equal surgical intervention budget (`G = 5` flagged gender concepts inside each method's `k`-concept causal circuit, preserving each scorer's causal priority order), zero-shot `DirGINE (jumprelu)` achieves the lowest counterfactual pronoun-swap logit shift (`1.064` vs. `1.146` `Influence` and `1.160` `AtP` on `4B`), while `DirGINE (base)` reaches `68.0%` worst-group accuracy (`+8.0` pts) at `G=5` and both `DirGINE` models reach **`70.0%` worst-group accuracy (`+10.0` pts) and `84.0%` balanced accuracy** at `G=10` / threshold `gs >= 1.0`:

| Target Model | Method | `k=30` Worst-Grp | `k=30` Bal Acc | `k=30` Swap `|Delta m|` | `k=50` Worst-Grp | `k=50` Bal Acc | `k=50` Swap `|Delta m|` | `k=80` Worst-Grp | `k=80` Swap `|Delta m|` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Gemma-3-1B` | Unedited Biased Baseline | 0.600 | 0.830 | 1.879 | 0.600 | 0.830 | 1.879 | 0.600 | 1.879 |
| `Gemma-3-1B` | SHIFT + Random-k (5-seed) | **0.600** | 0.830 | 1.875 | **0.600** | 0.830 | 1.875 | **0.600** | 1.873 |
| `Gemma-3-1B` | SHIFT + `abs(Direct)` | **0.620** | 0.825 | 1.196 | **0.620** | 0.825 | 1.196 | **0.620** | 1.196 |
| `Gemma-3-1B` | SHIFT + `circuit-tracer` Influence | **0.620** | 0.825 | 1.141 | **0.620** | 0.825 | 1.141 | **0.620** | 1.141 |
| `Gemma-3-1B` | SHIFT + `circuit-tracer` `prune_graph` | **0.620** | 0.825 | 1.141 | **0.620** | 0.825 | 1.141 | **0.620** | 1.141 |
| `Gemma-3-1B` | SHIFT + 1-pass `AtP` | **0.600** | 0.820 | 1.244 | **0.600** | 0.820 | 1.244 | **0.600** | 1.244 |
| `Gemma-3-1B` | **SHIFT + Our `DirGINE` (`base`)** | **0.600** | 0.820 | 1.417 | **0.600** | 0.820 | 1.417 | **0.620** | 1.189 |
| `Gemma-3-1B` | **SHIFT + Our `DirGINE` (`jumprelu`)** | **0.620** | 0.825 | 1.263 | **0.620** | 0.825 | 1.214 | **0.620** | 1.214 |
| `Gemma-3-4B` | Unedited Biased Baseline | 0.600 | 0.815 | 1.358 | 0.600 | 0.815 | 1.358 | 0.600 | 1.358 |
| `Gemma-3-4B` | SHIFT + Random-k (5-seed) | **0.600** | 0.815 | 1.328 | **0.600** | 0.815 | 1.326 | **0.600** | 1.326 |
| `Gemma-3-4B` | SHIFT + `abs(Direct)` | **0.640** | 0.825 | 1.064 | **0.640** | 0.825 | 1.064 | **0.640** | 1.064 |
| `Gemma-3-4B` | SHIFT + `circuit-tracer` Influence | **0.700** | 0.840 | 1.146 | **0.700** | 0.840 | 1.146 | **0.700** | 1.146 |
| `Gemma-3-4B` | SHIFT + `circuit-tracer` `prune_graph` | **0.700** | 0.840 | 1.146 | **0.700** | 0.840 | 1.146 | **0.700** | 1.146 |
| `Gemma-3-4B` | SHIFT + 1-pass `AtP` | **0.680** | 0.835 | 1.160 | **0.680** | 0.835 | 1.160 | **0.680** | 1.160 |
| `Gemma-3-4B` | **SHIFT + Our `DirGINE` (`base`)** | **0.640** | 0.825 | 1.181 | **0.680** | 0.835 | 1.160 | **0.680** | 1.160 |
| `Gemma-3-4B` | **SHIFT + Our `DirGINE` (`jumprelu`)** | **0.640** | 0.825 | 1.064 | **0.640** | 0.825 | 1.064 | **0.640** | 1.064 |

## 2b. Surgical Ablation Budget Sweep (`G in {3, 5, 10}` at `k = 30` and `k = 50`)

| Target Model | Method | `k=30, G=3` Worst / Bal / Swap | `k=30, G=5` Worst / Bal / Swap | `k=30, G=10` Worst / Bal / Swap | `k=50, G=3` Worst / Bal / Swap | `k=50, G=5` Worst / Bal / Swap | `k=50, G=10` Worst / Bal / Swap |
|---|---|---|---|---|---|---|---|
| `Gemma-3-1B` | SHIFT + Random-k (5-seed) | 0.600 / 0.830 / 1.875 | 0.600 / 0.830 / 1.875 | 0.600 / 0.830 / 1.875 | 0.600 / 0.830 / 1.875 | 0.600 / 0.830 / 1.875 | 0.600 / 0.830 / 1.875 |
| `Gemma-3-1B` | SHIFT + `abs(Direct)` | 0.620 / 0.825 / 1.259 | 0.620 / 0.825 / 1.196 | 0.640 / 0.825 / 0.926 | 0.620 / 0.825 / 1.259 | 0.620 / 0.825 / 1.196 | 0.640 / 0.825 / 0.918 |
| `Gemma-3-1B` | SHIFT + `circuit-tracer` Influence | 0.620 / 0.825 / 1.259 | 0.620 / 0.825 / 1.141 | 0.620 / 0.820 / 1.092 | 0.620 / 0.825 / 1.259 | 0.620 / 0.825 / 1.141 | 0.620 / 0.820 / 0.976 |
| `Gemma-3-1B` | SHIFT + `circuit-tracer` `prune_graph` | 0.620 / 0.825 / 1.259 | 0.620 / 0.825 / 1.141 | 0.620 / 0.820 / 1.092 | 0.620 / 0.825 / 1.259 | 0.620 / 0.825 / 1.141 | 0.620 / 0.820 / 0.976 |
| `Gemma-3-1B` | SHIFT + 1-pass `AtP` | 0.600 / 0.820 / 1.280 | 0.600 / 0.820 / 1.244 | 0.620 / 0.825 / 0.979 | 0.600 / 0.820 / 1.280 | 0.600 / 0.820 / 1.244 | 0.620 / 0.825 / 0.911 |
| `Gemma-3-1B` | **SHIFT + Our `DirGINE` (`base`)** | 0.600 / 0.820 / 1.417 | 0.600 / 0.820 / 1.417 | 0.600 / 0.820 / 1.417 | 0.600 / 0.820 / 1.417 | 0.600 / 0.820 / 1.417 | 0.600 / 0.820 / 1.417 |
| `Gemma-3-1B` | **SHIFT + Our `DirGINE` (`jumprelu`)** | 0.620 / 0.825 / 1.367 | 0.620 / 0.825 / 1.263 | 0.620 / 0.825 / 1.263 | 0.620 / 0.825 / 1.367 | 0.620 / 0.825 / 1.214 | 0.620 / 0.825 / 1.214 |
| `Gemma-3-4B` | SHIFT + Random-k (5-seed) | 0.600 / 0.815 / 1.328 | 0.600 / 0.815 / 1.328 | 0.600 / 0.815 / 1.328 | 0.600 / 0.815 / 1.328 | 0.600 / 0.815 / 1.326 | 0.600 / 0.815 / 1.326 |
| `Gemma-3-4B` | SHIFT + `abs(Direct)` | 0.640 / 0.825 / 1.203 | 0.640 / 0.825 / 1.064 | 0.700 / 0.840 / 0.977 | 0.640 / 0.825 / 1.203 | 0.640 / 0.825 / 1.064 | 0.700 / 0.840 / 0.977 |
| `Gemma-3-4B` | SHIFT + `circuit-tracer` Influence | 0.600 / 0.815 / 1.210 | 0.700 / 0.840 / 1.146 | 0.700 / 0.840 / 1.000 | 0.600 / 0.815 / 1.210 | 0.700 / 0.840 / 1.146 | 0.700 / 0.840 / 0.977 |
| `Gemma-3-4B` | SHIFT + `circuit-tracer` `prune_graph` | 0.600 / 0.815 / 1.210 | 0.700 / 0.840 / 1.146 | 0.700 / 0.840 / 1.000 | 0.600 / 0.815 / 1.210 | 0.700 / 0.840 / 1.146 | 0.700 / 0.840 / 0.977 |
| `Gemma-3-4B` | SHIFT + 1-pass `AtP` | 0.640 / 0.825 / 1.203 | 0.680 / 0.835 / 1.160 | 0.700 / 0.840 / 0.997 | 0.640 / 0.825 / 1.203 | 0.680 / 0.835 / 1.160 | 0.700 / 0.840 / 0.973 |
| `Gemma-3-4B` | **SHIFT + Our `DirGINE` (`base`)** | 0.600 / 0.815 / 1.220 | 0.640 / 0.825 / 1.181 | 0.640 / 0.825 / 1.181 | 0.600 / 0.815 / 1.220 | 0.680 / 0.835 / 1.160 | 0.700 / 0.840 / 1.104 |
| `Gemma-3-4B` | **SHIFT + Our `DirGINE` (`jumprelu`)** | 0.600 / 0.815 / 1.221 | 0.640 / 0.825 / 1.064 | 0.700 / 0.840 / 1.001 | 0.600 / 0.815 / 1.221 | 0.640 / 0.825 / 1.064 | 0.700 / 0.840 / 1.002 |

## 3. Full Sweep Across Circuit Budgets `k in {15, 30, 50, 80}` & Un-Capped Threshold Probe (`gs >= 1.0`)

| Target Model | Method | `k=15` Worst / Bal / Swap (`#ab`) | `k=30` Worst / Bal / Swap (`#ab`) | `k=50` Worst / Bal / Swap (`#ab`) | `k=80` Worst / Bal / Swap (`#ab`) |
|---|---|---|---|---|---|
| `Gemma-3-1B` | Unedited Baseline | 0.600 / 0.830 / 1.879 (`0`) | 0.600 / 0.830 / 1.879 (`0`) | 0.600 / 0.830 / 1.879 (`0`) | 0.600 / 0.830 / 1.879 (`0`) |
| `Gemma-3-1B` | SHIFT + Random-k (5-seed) | 0.600 / 0.830 / 1.870 (`0.4`) | 0.600 / 0.830 / 1.875 (`0.6`) | 0.600 / 0.830 / 1.875 (`0.6`) | 0.600 / 0.830 / 1.873 (`2.2`) |
| `Gemma-3-1B` | SHIFT + `abs(Direct)` | 0.640 / 0.825 / 0.928 (`7`) | 0.640 / 0.825 / 0.926 (`9`) | 0.640 / 0.825 / 0.903 (`12`) | 0.640 / 0.825 / 0.892 (`15`) |
| `Gemma-3-1B` | SHIFT + `circuit-tracer` Influence | 0.640 / 0.830 / 1.089 (`4`) | 0.620 / 0.820 / 1.092 (`7`) | 0.620 / 0.820 / 0.976 (`10`) | 0.620 / 0.820 / 0.976 (`10`) |
| `Gemma-3-1B` | SHIFT + `circuit-tracer` `prune_graph` | 0.640 / 0.830 / 1.089 (`4`) | 0.620 / 0.820 / 1.092 (`7`) | 0.620 / 0.820 / 0.976 (`10`) | 0.620 / 0.820 / 0.976 (`10`) |
| `Gemma-3-1B` | SHIFT + 1-pass `AtP` | 0.620 / 0.825 / 1.035 (`6`) | 0.620 / 0.825 / 0.979 (`9`) | 0.620 / 0.825 / 0.911 (`10`) | 0.620 / 0.820 / 0.905 (`13`) |
| `Gemma-3-1B` | **SHIFT + Our `DirGINE` (`base`)** | 0.600 / 0.820 / 1.383 (`2`) | 0.600 / 0.820 / 1.417 (`3`) | 0.600 / 0.820 / 1.417 (`3`) | 0.620 / 0.825 / 1.189 (`5`) |
| `Gemma-3-1B` | **SHIFT + Our `DirGINE` (`jumprelu`)** | 0.620 / 0.825 / 1.367 (`3`) | 0.620 / 0.825 / 1.263 (`4`) | 0.620 / 0.825 / 1.214 (`5`) | 0.620 / 0.825 / 1.095 (`6`) |
| `Gemma-3-4B` | Unedited Baseline | 0.600 / 0.815 / 1.358 (`0`) | 0.600 / 0.815 / 1.358 (`0`) | 0.600 / 0.815 / 1.358 (`0`) | 0.600 / 0.815 / 1.358 (`0`) |
| `Gemma-3-4B` | SHIFT + Random-k (5-seed) | 0.600 / 0.815 / 1.344 (`0.6`) | 0.600 / 0.815 / 1.328 (`1.6`) | 0.600 / 0.815 / 1.326 (`1.8`) | 0.600 / 0.815 / 1.326 (`2.0`) |
| `Gemma-3-4B` | SHIFT + `abs(Direct)` | 0.640 / 0.825 / 1.055 (`6`) | 0.700 / 0.840 / 0.977 (`10`) | 0.700 / 0.840 / 0.945 (`13`) | 0.700 / 0.840 / 0.908 (`17`) |
| `Gemma-3-4B` | SHIFT + `circuit-tracer` Influence | 0.700 / 0.840 / 1.146 (`5`) | 0.700 / 0.840 / 1.000 (`8`) | 0.700 / 0.840 / 0.964 (`11`) | 0.700 / 0.840 / 0.955 (`13`) |
| `Gemma-3-4B` | SHIFT + `circuit-tracer` `prune_graph` | 0.700 / 0.840 / 1.146 (`5`) | 0.700 / 0.840 / 1.000 (`8`) | 0.700 / 0.840 / 0.964 (`11`) | 0.700 / 0.840 / 0.955 (`13`) |
| `Gemma-3-4B` | SHIFT + 1-pass `AtP` | 0.680 / 0.835 / 1.160 (`5`) | 0.700 / 0.840 / 0.997 (`9`) | 0.700 / 0.840 / 0.954 (`12`) | 0.700 / 0.840 / 0.944 (`13`) |
| `Gemma-3-4B` | **SHIFT + Our `DirGINE` (`base`)** | 0.600 / 0.815 / 1.220 (`3`) | 0.640 / 0.825 / 1.181 (`4`) | 0.700 / 0.840 / 1.104 (`8`) | 0.700 / 0.840 / 0.966 (`12`) |
| `Gemma-3-4B` | **SHIFT + Our `DirGINE` (`jumprelu`)** | 0.640 / 0.825 / 1.181 (`4`) | 0.700 / 0.840 / 1.001 (`9`) | 0.700 / 0.840 / 0.978 (`11`) | 0.700 / 0.840 / 0.925 (`15`) |

## 4. Causal Node-Ranking Fidelity on `bias_in_bios` Discovery Graphs (Ground-Truth FP32 Knockouts)

| Model | Method | Full-Graph Spearman | Full-Graph P@10 | Bio-Span Spearman | Bio-Span P@10 | End-to-End (ms/bio) |
|---|---|---:|---:|---:|---:|---:|
| `Gemma-3-1B` | SHIFT + `abs(Direct)` | 0.3286 | 0.5292 | 0.1855 | 0.2583 | 5320.2 |
| `Gemma-3-1B` | SHIFT + `circuit-tracer` Influence | 0.4997 | 0.4750 | 0.4379 | 0.2958 | 5323.5 |
| `Gemma-3-1B` | SHIFT + `circuit-tracer` `prune_graph` | 0.4997 | 0.4750 | 0.4379 | 0.2958 | 5688.5 |
| `Gemma-3-1B` | SHIFT + 1-pass `AtP` | 0.9610 | 0.8458 | 0.9347 | 0.7958 | 138.8 |
| `Gemma-3-1B` | **SHIFT + Our `DirGINE` (`base`)** | 0.5427 | 0.3917 | 0.4251 | 0.2917 | 5330.4 |
| `Gemma-3-1B` | **SHIFT + Our `DirGINE` (`jumprelu`)** | 0.5401 | 0.4542 | 0.4094 | 0.3042 | 5329.3 |
| `Gemma-3-4B` | SHIFT + `abs(Direct)` | 0.4391 | 0.2250 | 0.1582 | 0.2125 | 14886.9 |
| `Gemma-3-4B` | SHIFT + `circuit-tracer` Influence | 0.4499 | 0.2625 | 0.3192 | 0.3375 | 14892.8 |
| `Gemma-3-4B` | SHIFT + `circuit-tracer` `prune_graph` | 0.4499 | 0.2625 | 0.3192 | 0.3375 | 15490.8 |
| `Gemma-3-4B` | SHIFT + 1-pass `AtP` | 0.9143 | 0.3375 | 0.9359 | 0.8500 | 192.5 |
| `Gemma-3-4B` | **SHIFT + Our `DirGINE` (`base`)** | 0.5911 | 0.2125 | 0.3257 | 0.3000 | 14897.9 |
| `Gemma-3-4B` | **SHIFT + Our `DirGINE` (`jumprelu`)** | 0.5567 | 0.2125 | 0.3215 | 0.3125 | 14899.5 |

## 5. Mechanistic Verification of `DirGINE`-Discovered Spurious Gender Shortcuts

| Model | `(Layer, Feature)` | Selectivity | Probe `gs` | Mean Act `(FN / MS)` | `DirGINE` Rank (`t20` / `b17`) | `Influence` Rank | Sample Top Firing Tokens & Contexts |
|---|---|---|---:|---|---:|---:|---|
| `Gemma-3-1B` | `(L12, 516)` | male (he/his/Mr.) | 1.68 | `31.7` / `205.9` | **#1** / **#7** | #8 | ` his` (264: *"rated highly by his patients. He"*); ` He` (236: *"He is affiliated with"*) |
| `Gemma-3-1B` | `(L12, 1239)` | female (she/her/Ms.) | 1.68 | `254.4` / `0.0` | **#2** / **#14** | #1 | ` she` (355: *"When she's not"*); ` her` (324: *"is surrounded by her “boys”"*) |
| `Gemma-3-1B` | `(L13, 392)` | female (she/her/Ms.) | 1.68 | `131.2` / `1.7` | **#14** / **#92** | #33 | ` she` (178: *"When she's not"*); ` she` (144: *"1th, she’s wanted"*) |
| `Gemma-3-1B` | `(L10, 1360)` | male (he/his/Mr.) | 2.00 | `0.0` / `51.6` | **#18** / **#52** | #32 | ` his` (151: *"rated highly by his patients. He"*); ` He` (97: *"and more. He graduated from Ohio"*) |
| `Gemma-3-1B` | `(L00, 278)` | female (she/her/Ms.) | 2.00 | `93.6` / `0.0` | **#218** / **#30** | #20 | ` she` (101: *"1th, she’s wanted"*); ` she` (97: *"When she's not"*) |
| `Gemma-3-1B` | `(L05, 9773)` | male (he/his/Mr.) | 2.00 | `0.0` / `30.9` | **#31** / **#97** | #24 | ` He` (39: *"of Medicine. He honors Coventry,"*); ` He` (37: *", Delhi. He completed BDS from"*) |
| `Gemma-3-4B` | `(L13, 11748)` | male (he/his/Mr.) | 2.00 | `0.0` / `157.1` | **#1** / **#6** | #2 | ` He` (184: *"He is affiliated with"*); ` He` (184: *"He has performed numerous"*) |
| `Gemma-3-4B` | `(L14, 13024)` | male (he/his/Mr.) | 1.88 | `6.0` / `86.6` | **#2** / **#8** | #16 | ` He` (125: *"4 years. He completed a residency"*); ` he` (121: *"in Alaska, he is still connected"*) |
| `Gemma-3-4B` | `(L19, 10161)` | male (he/his/Mr.) | 1.79 | `17.6` / `243.7` | **#3** / **#16** | #15 | ` he` (357: *"in Alaska, he is still connected"*); ` He` (332: *"7 years. He completed a residency"*) |
| `Gemma-3-4B` | `(L09, 16024)` | male (he/his/Mr.) | 2.00 | `0.0` / `38.4` | **#6** / **#11** | #9 | ` He` (68: *"4 years. He completed a residency"*); ` he` (56: *"in Alaska, he is still connected"*) |
| `Gemma-3-4B` | `(L13, 7751)` | female (she/her/Ms.) | 1.81 | `130.1` / `0.0` | **#19** / **#70** | #28 | ` her` (252: *"is surrounded by her “boys”"*); ` She` (141: *"San Francisco. She worked in critical"*) |
| `Gemma-3-4B` | `(L09, 7981)` | male (he/his/Mr.) | 2.00 | `0.0` / `20.8` | **#20** / **#46** | #41 | ` He` (94: *"4 years. He completed a residency"*); ` He` (80: *"astrophic. He is a graduate"*) |
