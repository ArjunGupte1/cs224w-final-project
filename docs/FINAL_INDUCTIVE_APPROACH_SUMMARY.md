# Finalized Inductive Approach for the CS224W Blog Post

**Audience:** Arjun, Sarthak, and collaborating agents aligning the final CS224W Medium blog post, figures, tables, and Colab notebook.  
**Branch / PR:** `final-submission-blog-colab-faithfulness` (PR #4 on `ArjunGupte1/cs224w-final-project`)  
**Decision Date:** Dec 10, 2026 (PST)

---

## 1. Core Positioning Decision: Strictly Inductive

We are centering the final CS224W blog post on **100% inductive (ID-free) Graph Neural Networks** — models that score causal feature importance purely from **graph structure, directed edge weights, and circuit physics**, without memorizing any `Gemma-3-1B` transcoder feature IDs.

**Why we stay inductive (and demote Transductive `+ 64-d Feature-ID` to a short trade-off / caution note in RQ3):**
- Adding learned `64-d` lookup embeddings for `(layer, feature_id)` boosts in-distribution Spearman (`0.682 → 0.719`) **only** because `99.4%` of test feature IDs appear in training.
- On every real generalization or circuit-pruning test, **purely inductive `DirGATv2` wins**:
  - **Single-model Precision@10:** `64.7%` (`65.2%` + JumpReLU cliffs) vs. `64.2%` (`+ID`)
  - **Natural web text (`FineWeb` OOD, 500 prompts):** `0.586` (`0.597` ensemble) vs. `0.549` (`+ID` drops `-0.037`)
  - **Leave-One-Family-Out (`facts` / `sva` held out):** `0.654` / `0.597` vs. `0.636` / `0.587` (`+ID` is worse)
  - **Real joint circuit pruning at practical budgets (`714` test prompts, FP32):** `k = 50` MAE **`1.566`** vs. `1.635` (`+ID`), `k = 100` MAE **`1.209`** vs. `1.253` (`+ID`), Faithfulness AUC `[0..200]` **`0.722`** vs. `0.719` (`+ID`)
  - **Zero-shot transfer to larger models (`Gemma-3-4B`, `12B`) & Cross-Layer Transcoders (`CLT-262k`):** possible **only** for inductive models (`+ID` is locked to `1B` dictionary IDs).

*(Terminology rule for the blog: avoid internal labels like `v2`/`v3`; refer to the three inductive feature tiers as **Intrinsic (8-d)**, **Base (17-d)**, and **Topological + JumpReLU Cliffs (33-d / 36-d)**.)*

---

## 2. Finalized Best Inductive Method

### Architecture: `DirGATv2` (`256 × 4`, `8` attention heads, `1.68M` params)
- **Backbone (`gnn/beyond/models_v2.py`):** 4 residual + LayerNorm blocks of **bidirectional edge-conditioned `GATv2Conv`**.
- **Directed message passing:** Each layer runs two separate multi-head `GATv2Conv` operators — one on **forward edges (`u → v`)** to propagate upstream activation / threshold-cliff flow, and one on **reversed edges (`v → u`)** to propagate downstream logit influence / cancellation — combined via a learned gate `α = sigmoid(mix)` per layer.
- **Training recipe (`r5_dgat_v2_reg`):**
  - Target: `t_v = log(1 + 100 * |delta_v|)` on feature nodes (`label_mask = True`; error, token, and output nodes act as message-passing context).
  - Loss (`λ = 0.9`): `0.1 * MSE(s, t) / Var(t) + 0.9 * PairwiseRankNet(s, t) / log(2)` (`4,096` sampled pairs/graph).
  - Optimizer / Reg: AdamW (`lr = 1e-3`, `wd = 0.05`, `dropout = 0.1`, `EMA = 0.999`, `batch_size = 8`, `25` epochs, patience `6`).
- **Saved Checkpoint:** `origin/exp/beyond-dirgine:artifacts/beyond-dirgine/checkpoints/r5_dgat_v2_reg.pt` (3-seed inductive `DirGATv2` topological runs: `r5_dgat_v2_reg`, `f_dgat_v2_reg_s1`, `f_dgat_v2_reg_s2`).
- **Fast lightweight inductive companion:** `DirGINE (512 × 4)` (`2.39M` params, `3.53 ms` idle A100 / `5.73 ms` V100) + `JumpReLU cliffs + fullsink` (`0.680` Spearman / `63.1%` P@10 / `0.576` FineWeb).

### Exact Inductive Input Feature Vector (Zero Feature IDs, Zero Knockout Leakage)
Every feature is computed strictly from the attribution graph + static Gemma Scope 2 JumpReLU thresholds (`gnn/build_dataset.py`, `gnn/beyond/build_v2.py`, `gnn/beyond/build_v3_thr.py`):

| Group | Dims | Exact Features | Purpose |
|---|---:|---|---|
| **1. Intrinsic node attributes** *(zero graph info)* | **8** | `is_feature`, `is_error`, `is_token`, `is_output`, normalized `layer = l/L`, normalized `position = p/(T-1)`, `is_last_position`, `log_activation = log(1 + a_v)` | Pure node identity/location/strength (used for RQ2 `intrinsic8` message-passing control) |
| **2. Base graph summaries** *(completes `17-d` base)* | **9** | `direct_symlog`, `direct_rank`, `log_influence`, `influence_rank`, `log_in_degree`, `in_sum_symlog`, `in_abs_sum_symlog`, `log_out_degree`, `out_abs_sum_symlog` | Precomputed linear baselines & 1-hop cancellation (`in_sum` vs. `in_abs_sum`) |
| **3. Signed topological features** *(completes `33-d` topological)* | **16** | Signed DAG linear total-effect sweep `T_v` (`lin_te_symlog`, `lin_te_absrank`, `lin_te_sign`, `lin_te_direct_ratio`); within-graph/layer ranks (`act_z`, `act_rank`, `act_layer_rank`, `direct_abs_z`); backup peer counts (`peers_same_site`, `peers_same_layer`); top-64 out-edges (`out64_log_degree`, `out64_abs_symlog`, `out64_max_symlog`); incoming mix (`in_frac_error`, `in_frac_token`, `in_top1_share`) | Signed multi-hop paths (preserves cancellations), backup density, wider reach |
| **4. JumpReLU cliff margins** *(completes `36-d` full inductive)* | **3** | `log_threshold = log(1 + θ_v)`, `log_margin = log(1 + max(a_v − θ_v, 0))`, `log_act_over_thr = log(a_v / θ_v)` | Distance above each feature's exact JumpReLU firing threshold |
| **Edge vector (`2` base + `7` topo + `2` cliffs)** | **11** | Base (`2`): `symlog(w)`, `w / Σ|w_in|`. Topological (`7`): `sign(w)`, `log|w|`, `w / a_dst`, `w / |out_src|`, incoming `slot`, `layer_delta`, `pos_delta`. JumpReLU cliffs (`2`): `symlog(w / margin_dst)`, binary cliff-flip flag `1[a_dst − w <= θ_dst]` (`7.2%` of edges flip child off!) | Directed signed signal strength, relative contribution, and threshold-cliff triggers |

---

## 3. Verified Headline Numbers Across RQ1–RQ3 & AQ1–AQ4

### RQ1 & RQ2 — Ranking Accuracy & Proof of Graph Message Passing (`714` Test + `500` FineWeb OOD)
| Model (All 100% Inductive) | Feature Tier | Test Spearman | P@10 | P@50 | FineWeb OOD |
|---|---|---:|---:|---:|---:|
| Random | — | `-0.002` | `0.7%` | `4.7%` | `0.001` |
| `|Direct effect|` | — | `0.411` | `45.9%` | `44.9%` | `0.380` |
| `circuit-tracer` Influence *(linear baseline)* | — | `0.549` | `36.0%` | `41.2%` | `0.497` |
| Node MLP (`256×4`, no edges) | Intrinsic (`8-d`, zero graph info) | `0.518 ± 0.002` | `30.5%` | `38.4%` | `0.491` |
| **DirGINE (`256×4`, edges only)** | **Intrinsic (`8-d`) + edges (`fullsink`)** | **`0.644 ± 0.001`** | **`56.2%`** | **`58.7%`** | **`0.557`** |
| Node MLP (`512×4`, no edges) | Base (`17-d`) | `0.655 ± 0.000` | `59.3%` | `59.3%` | `0.552` |
| Node MLP (`512×4`, no edges) | Base + JumpReLU cliffs (`20-d`) | `0.663 ± 0.000` | `60.7%` | `60.8%` | `0.545` *(drops!)* |
| GCN / GraphSAGE / GATv2 (`256×4`, undirected) | Base (`17-d`) | `0.664 / 0.678 / 0.675` | `56.2 / 56.8 / 57.5%` | — | — |
| DirGINE (`512×4`, bidirectional) | Base (`17-d`) | `0.677 ± 0.000` | `62.6%` | `62.9%` | `0.571` |
| DirGINE (`512×4`, bidirectional) | Base + JumpReLU cliffs + `fullsink` (`20-d`) | `0.680 ± 0.000` | `63.1%` | `63.2%` | `0.576` (`0.578` at `256×4`) |
| GraphGPS (`DirGINE + global attn`, `3×` slower) | Topological (`33-d`) | `0.675` | `63.0%` | — | `0.581` |
| **DirGATv2 (`256×4`, 3-seed, OUR BEST)** | **Topological (`33-d` + `9-d` edge)** | **`0.682 ± 0.001`** | **`64.7%`** | **`64.3%`** | **`0.586`** |
| **DirGATv2 (`256×4`, seed 0)** | **Topological + JumpReLU cliffs (`36-d` + `11-d`)** | **`0.682`** | **`65.2%`** | — | **`0.586`** |
| **Inductive GNN Ensemble (`8` ID-free GNNs)** | **Topological (`33-d`)** | **`0.696`** | **`66.1%`** | **`66.5%`** | **`0.597`** |

- **RQ2 proof of message passing:** On `intrinsic8` (zero precomputed graph summaries), `DirGINE` beats `Node MLP` by **`+0.126` Spearman and `+25.7 pts` P@10**, winning on **`100.0%` (`714/714`) of test prompts** (`paired z = +91.3`). On full features, `DirGATv2` beats `Node MLP` by `+4.5 to +5.9 pts` P@10 and `+0.034 to +0.041` on FineWeb OOD (where adding JumpReLU margins *hurt* `Node MLP` from `0.552 → 0.545`).

### RQ3 — Inductive Design Choices (and Why We Reject Transductive Feature-ID)
1. **Local directed edge-aware attention (`DirGATv2`) beats both isotropic GNNs (`GCN`, `GraphSAGE`) and global Graph Transformers (`GraphGPS`, `0.675`, `3×` slower)** — proving local directed causal pathways matter more than global all-pairs attention.
2. **Bidirectional (upstream + downstream) message passing** matches the DAG physics of attribution graphs.
3. **Physics-informed inductive features (signed DAG total effect + JumpReLU cliff margins & flip flags)** yield consistent gains across both ID P@10 (`65.2%`) and FineWeb OOD (`0.586`).
4. **Negative control (Transductive `+ 64-d Feature-ID`):** Gets `0.719` ID Spearman (`0.724` hybrid blend), **but** drops `-0.037` on FineWeb (`0.549`), degrades `k = 50/100` joint pruning MAE (`1.635 / 1.253` vs. `1.566 / 1.209`), worsens LOFO generalization, and breaks zero-shot transfer to `4B`/`12B`/`CLT`.

### AQ1 — Generalization Across Tasks, Natural Text, Model Scales, and Dictionary Types
*(Data: `artifacts/aq1-inductive-dirgatv2/{AQ1_INDUCTIVE_DIRGATV2.md,lofo_all5.json,scale_transfer_dirgatv2.json}`, Figure: `blog/figures/fig_aq1_generalization_dirgatv2.png`)*

- **Natural web text (`FineWeb`, `500` prompts):** Inductive `DirGATv2` reaches **`0.586`** single / **`0.597`** 8-GNN inductive ensemble (vs. `0.497` `influence`, `0.545–0.552` `Node MLP`, `0.549` transductive `DirGATv2 + ID`).
- **Complete 5-Family Leave-One-Family-Out (LOFO):** Inductive `DirGATv2` beats `circuit-tracer influence` on **5 / 5 unseen task families on every metric** — `SVA` (`0.597` / `52.4%` P@10), `IOI` (`0.556` / `51.6%`), `Facts` (`0.654` / `51.1%`), `Antonyms` (`0.645` / `50.9%`), `Multi-hop` (`0.646` / `50.3%`) — averaging **`0.620` macro Spearman (`+5.3 pts` vs. `0.567` `influence`)** and **`51.3%` macro P@10 (`+13.2 pts` vs. `38.1%`)** while keeping FineWeb OOD steady at `0.580`.
- **100% Zero-Shot Cross-Scale (`1B → 4B, 12B`) & Cross-Architecture (`PLT → CLT-262k`) Transfer (Frozen `1B` Checkpoints, Zero Target Training):**
  - **`Gemma-3-4B` PLT (`34L`, `N=30`):** Frozen `1B` **`DirGATv2`** hits **`38.7%` P@10** (`+10.3 pts` over `influence` `28.3%`, `+11.7 pts` over `DirGINE` `27.0%`) and beats `influence` & `oracle` at `k = 10` joint pruning (`0.414` RelErr vs. `0.536` `influence`).
  - **`Gemma-3-12B` PLT (`48L`, `N=20`):** Where `influence` collapses (`0.022` Spearman, `4.5%` P@10), frozen `1B` **`DirGATv2`** recovers **`+0.212` Spearman / `2.3×` P@10 (`10.5%`)** and beats `influence` on joint pruning at every `k ∈ {10, 20, 50, 100}`, while lighter **`DirGINE`** recovers **`+0.417` Spearman / `3.4×` P@10 (`15.5%`)** in `5.4 ms`.
  - **`1B CLT-262k` (`26L`, `N=20`):** Frozen `1B` `DirGATv2` (`0.592` Spearman) and `DirGINE` (`0.614` Spearman) both transfer zero-shot and beat 1-pass `AtP` on cross-layer joint pruning at every `k`.

### AQ2 — Real Joint Circuit Pruning Faithfulness (`714` Test Prompts, Strict FP32)
*(Data: `artifacts/gnn-faithfulness/aq2_dirgatv2_summary.json`, Figure: `blog/figures/fig7_aq2_faithfulness_dirgatv2.png`, Table: `blog/figures/table3_faithfulness.png`)*

| Selector (`714` Test Prompts, FP32) | `k=10` MAE | `k=25` MAE | `k=50` MAE | `k=100` MAE | `k=200` MAE | Preserved (`50/100/200`) | Faith. AUC (`0..200`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`DirGATv2` (Inductive, 3-seed, ours)** | `2.535` | `1.993` | **`1.566`** | **`1.209`** | `0.807` | **`98.5 / 99.3 / 100%`** | **`0.722`** |
| `DirGINE` (`256×4`, Inductive, 3-seed) | `2.485` | `1.954` | `1.581` | `1.257` | `0.833` | `98.3 / 99.6 / 100%` | `0.720` |
| `DirGATv2 + 64-d ID` *(Transductive)* | `2.537` | `2.020` | `1.635` | `1.253` | **`0.779`** | `98.2 / 99.3 / 100%` | `0.719` |
| `Node MLP + 64-d ID` *(No edges)* | `2.591` | `2.038` | `1.655` | `1.242` | `0.784` | `97.5 / 98.6 / 99.7%` | `0.717` |
| `circuit-tracer` Influence | **`2.147`** | **`1.828`** | `1.653` | `1.423` | `1.103` | `98.0 / 99.4 / 100%` | `0.698` |
| Single-Knockout Oracle | `2.469` | `2.089` | `1.769` | `1.337` | `0.875` | `97.6 / 99.0 / 99.9%` | `0.705` |
| `|Direct effect|` | `2.705` | `2.560` | `2.268` | `1.998` | `1.698` | `97.1 / 98.2 / 98.2%` | `0.598` |
| Random | `2.507` | `2.488` | `2.462` | `2.413` | `2.293` | `91.8 / 92.7 / 94.2%` | `0.533` |

- Inductive `DirGATv2` beats `circuit-tracer` `influence` significantly at `k = 50` (`p = 0.002`), `k = 100` (`p = 9 × 10⁻¹²`), and `k = 200` (`p = 5.7 × 10⁻²¹`, `94.1%` retained margin), beats `DirGINE` at `k = 100` (`p = 0.024`), and **beats both transductive `+64-d ID` models at `k = 50` and `k = 100`**.

### AQ3 — Wall-Clock Latency, Feature Calculation & End-to-End Scaling (FP32)
*(Data: `artifacts/gnn-faithfulness/aq3_dirgatv2_speed_summary.json`, Figure: `blog/figures/fig9_aq3_speed_dirgatv2.png`, Table: `blog/figures/table4_speed.png`)*

| Scoring Method (`1,000` Nodes / Prompt, FP32) | Device | Latency / Prompt | `1,000` Prompts | vs. 1-by-1 | vs. Batched (`250`) |
|---|---|---:|---:|---:|---:|
| One-by-one knockouts (`bs=1`, 1,000 passes) | V100-32GB | `43.83 s` | `12.2 hours` | `1×` | `0.04×` |
| End-to-end: `circuit-tracer` (`1.30 s`) + batched KO (`0.84 s`) | H100-80GB | `2.15 s` | `35.8 min` | `20×` | `0.76×` *(e2e)* |
| Batched knockouts only (`bs=250`, 4 passes) | V100-32GB | `1.64 s` | `27.3 min` | `27×` | `1×` |
| **End-to-end: `circuit-tracer` (`1.30 s`) + feat + `DirGATv2`** | H100 + CPU + A100 | **`1.33 s`** | **`22.2 min`** | **`~33×`** | **`1.61×` *(e2e)*** |
| **Feature calc (`20.4 ms`) + `DirGATv2` (`256×4`, inductive)** | CPU + A100 | **`27.2 ms`** | **`27.2 s`** | **`1,608×`** | **`60×`** |
| **Feature calc (`2.9 ms`) + `DirGINE` (`512×4`, inductive)** | CPU + V100 | **`8.64 ms`** | **`8.6 s`** | **`5,073×`** | **`190×`** |
| **`DirGATv2` (`256×4`, inductive, forward only)** | A100-80GB *(idle)* | **`6.81 ms`** | **`6.8 s`** | **`6,436×`** | **`240×`** |
| `DirGINE` (`512×4`, inductive, forward only) | A100-80GB *(idle)* | `3.53 ms` | `3.5 s` | `12,416×` | `463×` |

- Batched LLM knockouts grow **`7.5×`** from 3 to 27 tokens (`0.45 s → 3.4 s`) and OOM at `bs=256` on `Gemma-3-12B` FP32 (80 GB H100), whereas **`Feature Calc + DirGATv2` stays completely flat at `~27 ms`**.

### AQ4 — Failure Modes & Combinatorial Fix
- Every single-node ranker (including `DirGATv2` and even the 1,000-pass single-node oracle) dips below `influence` at extreme sparsity (`k ≤ 25`) because single-node knockouts favor late-layer final-token features that lose upstream input when 990 nodes are ablated simultaneously.
- **Fix (`gnn/rung2_mask_surrogate.py`, `artifacts/icml-suite/RUNG2_SURROGATE.md`):** Training a **Mask-Conditioned inductive `DirGINE`** `m_hat(G, z)` on just `M = 32` random coalition masks per prompt (`56.5 ms/prompt`, `21.9×` cheaper than 1,000 knockouts) on a strict zero-entity-overlap split reaches **`0.211` unseen-entity `R²`** (`2.1×–3.3×` over `Mask-MLP` `0.102` / `DeepSets` `0.065`) and completely eliminates the `k ≤ 20` dip (`0.538 / 0.591 / 0.630` faithfulness at `k = 5 / 10 / 20` vs. `0.490 / 0.498 / 0.527` for `influence`).

---

## 4. Key Files & Live Submission Links

- **Blog Draft (Markdown):** `blog/medium_draft.md`
- **Medium-Importable HTML (0 raw LaTeX, Readability-safe):** `blog/medium_import.html` -> `https://mridulag-cs224w-blog-preview.static.hf.space/v6.html`
- **Upgraded RQ2 & AQ1–AQ3 Figures / Tables:**
  - `blog/figures/fig_rq2_message_passing.{png,pdf}` + `blog/figures/table5_beyond.png`
  - `blog/figures/fig_aq1_generalization_dirgatv2.{png,pdf}`
  - `blog/figures/fig7_aq2_faithfulness_dirgatv2.{png,pdf}` + `blog/figures/table3_faithfulness.png`
  - `blog/figures/fig9_aq3_speed_dirgatv2.{png,pdf}` + `blog/figures/table4_speed.png`
  - Qualitative semantic circuit figures: `blog/figures/fig2_train_unpruned_vs_pruned.png` (`facts_01065`, Japan -> yen) & `blog/figures/fig8_test_ioi_semantic.png` (`ioi_00995`, Michael vs Tom)
- **Live Reproducible Google Colab (updated with `DirGATv2`, anonymous JumpReLU fetch, RQ2 intrinsic control, & timing):** `https://colab.research.google.com/gist/mridulagarwal03/d5712d04bd83f152504724c67668510d/cs224w_gnn_attribution_pruning.ipynb`
- **Public FP32 Dataset + Blog Assets:** `https://huggingface.co/datasets/mridulag/gemma3-1b-attribution-knockouts`
- **Shared Medium Account:** `@cs224w-attrgraphs` (`cs224w-attrgraphs@googlegroups.com`, unpublished draft — do not click Publish; share via `?sk=...` draft link).
