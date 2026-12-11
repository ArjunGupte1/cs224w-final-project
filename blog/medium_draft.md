# Learning to Prune Language Model Circuits with Graph Neural Networks

*By Arjun Gupte, Mridul Agarwal, and Sarthak Mangla as part of the Stanford CS224W course project.*

> **Dataset (public):** [mridulag/gemma3-1b-attribution-knockouts](https://huggingface.co/datasets/mridulag/gemma3-1b-attribution-knockouts) (5,252 attribution graphs, 4.7M+ FP32 knockout labels)
> **Code:** [ArjunGupte1/cs224w-final-project](https://github.com/ArjunGupte1/cs224w-final-project)
> **Reproducible Google Colab:** [Open in Google Colab](https://colab.research.google.com/gist/mridulagarwal03/d5712d04bd83f152504724c67668510d/cs224w_gnn_attribution_pruning.ipynb)

---

## 1. Motivation

Why does a language model like **Gemma-3-1B** complete the sentence:

> *"The capital of Texas is ___"*

with **"Austin"** instead of **"Dallas"** or **"Houston"**—or predict **"Mary"** over **"John"** on *"When John and Mary went to the store, John gave a drink to ___"*?

Mechanistic interpretability seeks to reverse-engineer such predictions as a **causal subgraph (circuit)** $$\mathcal{C} \subseteq \mathcal{G}$$ of the model's computational graph $$\mathcal{G}$$ [1, 5, 11]: specifically, a **minimal** subset of internal features and pathways that is **causally faithful** to the full model on a target behavior metric $$m(x)$$ — meaning ablating its complement $$\mathcal{G} \setminus \mathcal{C}$$ preserves $$m(x)$$ (**sufficiency**), while ablating components inside $$\mathcal{C}$$ disrupts it (**necessity**).

Recent circuit-tracing tools (`circuit-tracer`, used in production safety and interpretability audits by Anthropic, Neuronpedia, and Goodfire [1, 2]) replace each MLP block with a sparse **transcoder** whose features correspond to human-readable concepts (labeled post-hoc from top-activating corpus snippets and unembedding readouts), and trace a directed, weighted **attribution graph** for the prompt (where each edge $A[t, s] = a_s \cdot W_{\text{dec}}[s]^\top J_{(l,p)\to(l',p')} W_{\text{enc}}[t]$ measures source $s$'s exact contribution to target $t$ with attention patterns and LayerNorms frozen).

Even for a short 15-word sentence, **4,000–27,000 transcoder features** fire across Gemma-3-1B. `circuit-tracer` first heuristically narrows this full graph to a tractable candidate subgraph—in our dataset, the **1,000 highest-influence feature nodes** and hundreds of thousands of dense attribution edges. To get a compact, human-readable **circuit**, practitioners must prune that ~1,000-node candidate graph down to the ~10–100 nodes that actually drive the answer.

Standard pruning ranks nodes using **linear attribution scores** (such as `circuit-tracer`'s multi-hop *influence* score [1]), which hold attention patterns and layer norms fixed. That linear approximation is fast, but it misses how other features respond when a feature is removed: **neural networks have nonlinear activation thresholds, backups, and cancellations** [3].

![Why linear attribution misranks nodes and our GNN pipeline](/home/mridulag/cs224w-final-project/blog/figures/fig1_concept_pipeline.png)
*Figure 1. Three neighborhood interactions that cause linear attribution to disagree with true knockouts: (a) activation thresholds — knocking out either A₁ (+0.9) or A₂ (+0.3) drops B below threshold 1.0 and switches it off; (b) backups — removing A₁ (+1.3) leaves B active because A₂ (+1.2) covers for it; (c) cancellations — removing an inhibitory feature A₂ (−1.8) raises the logit gap from +0.2 to +2.0. (d) Our pipeline: pay the cost of real FP32 knockouts once to train a Directed GNN that scores all 1,000 candidate nodes of any new prompt in milliseconds.*

A direct **feature knockout** measures true causal importance by removing a feature's contribution and observing how the prediction changes—but testing all 1,000 candidate nodes one by one takes **1,000 forward passes per prompt** (~**44 seconds** sequentially on a V100 GPU). **Our central hypothesis:** because thresholds, backups, and cancellations are governed by a feature's **multi-hop graph neighborhood**, we can train a **Graph Neural Network (GNN)** once on measured FP32 knockouts to predict causal importance in **milliseconds**.

---

## 2. Methods

### 2.1 Problem Formulation
Given an input prompt $x$, `circuit-tracer` constructs a directed attribution graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$, where each feature node $v \in \mathcal{V}_{\text{feat}}$ corresponds to an active transcoder feature at `(layer l, position p, feature i)`, and each directed edge $(u \to v) \in \mathcal{E}$ carries weight $w_{uv} = A[v, u]$ estimating $u$'s frozen-linear contribution to $v$.

Rather than measuring raw output probability, we evaluate the **logit gap** between the correct single-token answer $a$ and a plausible **counterfactual foil** $f$ (following MIB [5]):

$$m(x) = z_a(x) - z_f(x)$$

We define the normalized **causal importance (knockout effect)** of feature $v$ with clean activation $a_v$ by subtracting $a_v \cdot W_{\text{dec}}[l, i]$ from the MLP output at $(l, p)$ in the real model, letting all downstream attention and JumpReLU layers recompute normally, and measuring:

$$\Delta_v = \frac{m(x) - m_{-v}(x)}{m(x)}$$

Instead of running 1,000 forward passes per prompt, we learn a GNN $f_\theta(\mathcal{G})_v$ that predicts a calibrated ranking score $s_v$ for every candidate feature directly from $\mathcal{G}$, supervised on the log-compressed magnitude target $t_v = \log(1 + 100\,|\Delta_v|)$. Crucially, we run all forward passes and knockouts in strict **Float32** (`TF32` disabled): in `bfloat16`, logits near `15.0` quantize in steps of `0.125`, rounding typical `0.005–0.05` knockout shifts to zero, whereas FP32 resolves `995 / 1,000` unique effects per graph and matches FP64 reruns at $\ge 0.99999$ Spearman.

### 2.2 Public FP32 Dataset Across Five Task Families + FineWeb
Prior graph-learning work on circuits [4] evaluated only on tiny synthetic compiled transformers; no public knockout-labeled attribution-graph dataset existed for a real LLM. Using **Gemma-3-1B** (`google/gemma-3-1b-pt`) + **Gemma Scope 2** transcoders (`width_16k_l0_small_affine`, 16,384 features $\times$ 26 layers) [2], we built and released **5,252 attribution graphs** (`4.74M` knockout labels) spanning five classic interpretability families plus natural web text:

1. **Subject–verb agreement (`SVA`, 1,500 graphs):** Tracking grammatical number across distractors (*"The priests that the reporter visited ___"* $\to$ `were` vs. `was`).
2. **Indirect object identification (`IOI`, 1,500 graphs):** Tracking entity roles (*"The friends Paul and Mark talked at the park... Then Paul handed a ball to ___"* $\to$ `Mark` vs. `Paul` [12]).
3. **Single-hop facts (`1,000` graphs):** Factual associations across capitals, languages, and currencies (*"Sudan is a country on the continent of ___"* $\to$ `Africa` vs. `Asia`).
4. **Few-shot antonyms (`500` graphs):** In-context task inference (*"The opposite of sweet is sour... The opposite of north is ___"* $\to$ `south` vs. `east`).
5. **Multi-hop geography (`252` graphs):** Two-step composition (*"The capital of the state where Orlando is located is ___"* $\to$ `Tallahassee` vs. `Columbus`).
6. **FineWeb OOD (`500` test-only graphs):** Unseen natural web prefixes evaluated on `circuit-tracer`'s native **foil-free demeaned logit** $z_a(x) - \frac{1}{|V|}\sum_w z_w(x)$ [1].

How $f$ is chosen spans three standard regimes: **SVA** and **IOI** use canonical minimal-pair foils [12, 13]; **FineWeb** is foil-free; and **Facts / Antonyms / Multi-hop** select the highest-logit valid same-relation competitor (*confusable foil*, avoiding ~15-logit insensitive random margins, while keeping SVA/IOI and FineWeb as clean checks against post-hoc foil selection). Every task prompt passes three strict checks: single-token $a \ne f$, clean margin $m(x) \ge 1.0$, and counterfactual flip $\ge 1.0$ logit. We split the five task families **70 / 15 / 15 by prompt** (`3,326` train / `712` val / `714` test) and hold all `500` **FineWeb** graphs out for OOD testing.

| Prompt Family | Screened Graphs | Example Prompt | Answer vs. Foil | Clean Gap $m$ (med.) | Influence $\rho$ (med.) |
|---|---:|---|---|---:|---:|
| **Subject–verb agreement (SVA)** | 1,500 | *"The manager that the guards praised"* | `is` vs. `are` | 4.65 | 0.55 |
| **Indirect object ID (IOI)** | 1,500 | *"When John and Mary went to the store, John gave a drink to"* | `Mary` vs. `John` | 5.70 | 0.49 |
| **Single-hop facts** | 1,000 | *"The capital city of Syria is"* | `Damascus` vs. `Beirut` | 5.47 | 0.60 |
| **Antonyms (3-shot)** | 500 | *"never -> always ... dangerous ->"* | `safe` vs. `less` | 6.49 | 0.58 |
| **Multi-hop geography** | 252 | *"Louisville is in the state whose capital is"* | `Frankfort` vs. `Columbus` | 3.06 | 0.62 |
| **FineWeb (OOD test only)** | 500 | Natural web prefix (10–24 tokens) | true next token vs. mean logit | 27.13 | 0.50 |

![Distribution of knockout labels across 4.7M nodes](/home/mridulag/cs224w-final-project/artifacts/gemma3-1b-counterfactual/label_distribution.png)
*Figure 2. Distribution of the 4.74 million FP32 knockout labels across the five task families. Left: log-compressed target t = log(1 + 100|Δ|). Middle: |Δ| on a log scale by family (51% positive promoters, 49% negative inhibitors). Right: extreme heavy tail — ~80% of nodes move the gap by < 1%, while ~8 nodes per graph exceed 10%.*

To make a single training example concrete, **Figure 3** opens `facts_01065` (*"The currency of Japan is the"* $\to$ `'yen'` vs. `'dollar'`, $m = +6.33$), attaching each node's verified meaning from Gemma Scope 2's corpus index: linear `influence` gets **only `1/10`** true top-10 nodes right (fooled by downstream cancellation on `"dollar"`, early `"Japan"` backups, and `"The"` chains), whereas our GNN isolates **`6/10`** (`"Japan"` router + anti-`$` filter + currency-unit writer + calibrating brake):

![Concrete training example: unpruned vs. semantically labeled pruned attribution graph](/home/mridulag/cs224w-final-project/blog/figures/fig2_train_unpruned_vs_pruned.png)
*Figure 3. Inside one training graph (`facts_01065`, "The currency of Japan is the" → "yen" vs. "dollar", clean gap +6.33), with verified Gemma Scope 2 feature meanings. (a) Full 1,000-feature candidate graph (15,790 top-16 edges). (b) Top-10 by `circuit-tracer` influence (only 1/10 in true top-10!). (c) Top-10 predicted by our Directed GNN (6/10 true top-10, 80% of top-10 |effect|). (d) Gemma Scope 2 corpus examples and logit readouts.*

### 2.3 PyTorch Geometric Representation & Feature Vector Construction
In **PyTorch Geometric (PyG)** [6], each prompt's attribution DAG (`~1,200–1,600` nodes: `1,000` feature nodes, `26 × T` MLP error nodes, `T` token nodes, and `1` output logit-gap sink; top-$k = 16$ incoming edges per node $\approx 15{,}600$ edges) is stored as a `Data(x, edge_index, edge_attr)` object.

**How we construct node and edge feature vectors (strict zero-leakage):** Every input comes exclusively from the attribution graph and static transcoder weights, never from knockouts. Heavy-tailed signed weights use $\mathrm{symlog}(z) = \mathrm{sign}(z)\log(1 + |z|)$, coordinates map onto $[0, 1]$, and magnitudes are paired with within-graph percentile ranks:
1. **Node type (4 dims):** one-hot `[is_feature, is_error, is_token, is_output]`.
2. **Transformer coordinates (3 dims):** normalized layer $l / L$, relative token position $p / (T - 1)$, and `is_last_position` $\mathbb{1}[p = T - 1]$.
3. **Activation magnitude (1 dim):** $\log(1 + a_v)$ on feature nodes (`0` elsewhere).
4. **Linear attribution baselines (4 dims):** signed direct effect $\mathrm{symlog}(100 \cdot A_{\text{out}, v} / |m(x)|)$ + rank, and $\log_{10}(\text{influence}_v)$ + rank — letting message passing focus on **nonlinear residual corrections**.
5. **Local wiring & cancellation summaries (5 dims):** $\log(1 + \text{deg}_{\text{in}})$, $\log(1 + \text{deg}_{\text{out}})$, outgoing $|\text{weight}|$ sum, **net signed** input sum $\mathrm{symlog}(\sum_u A_{v,u})$, and **unsigned** input sum $\mathrm{symlog}(\sum_u |A_{v,u}|)$ (comparing signed vs. unsigned immediately flags **cancellation**!).
6. **Extended topological & JumpReLU cliff features (+19 node dims, +9 edge dims):** For our strongest inductive models (`36-d` node + `11-d` edge), we add a DAG-propagated signed linear total-effect sweep $T_v$, within-layer activation z-scores/ranks, `(layer, pos)` peer counts, top-64 out-edge stats, error/token input shares, un-truncated output-sink edges (`fullsink`), and **exact JumpReLU threshold margins** from Gemma Scope 2's `.safetensors` (`log(1 + θ_v)`, `log(1 + (a_v − θ_v))`, `log(a_v / θ_v)`, plus edge cliff-flip indicators $\mathrm{symlog}(w_{uv} / (a_v - \theta_v))$ and $\mathbb{1}[a_v - w_{uv} \le \theta_v]$).

```python
import torch
from torch_geometric.data import Data

def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())

def attribution_graph_to_pyg(d: dict, k: int = 16) -> Data:
    """Convert one saved attribution-graph dict into a PyG Data object."""
    nF, N, T, L = len(d["effect"]), int(d["n_nodes"]), int(d["n_pos"]), int(d["n_layers"])
    m = float(d["m"])

    # 1. Keep the k strongest incoming edges per feature node (plus output sink edges)
    rows = d["edge_rows"].long()                      # target node indices
    src = d["edge_src"][:, :k].long()                 # top-k source indices
    w = d["edge_w"][:, :k].float()                    # signed attribution weights
    dst = rows[:, None].expand_as(src)
    keep = w != 0
    src, dst, w = src[keep], dst[keep], w[keep]

    # Base edge features: [symlog(weight), signed share of target's total |input|]
    in_abs = torch.zeros(N)
    in_abs[rows] = d["in_abs_sum"].float()
    share = w / in_abs[dst].clamp_min(1e-12)
    edge_attr = torch.stack([symlog(w), share], dim=1)

    # 2. Build structural + attribution node features (no knockout leakage)
    x = build_node_features(d, src, dst, w, in_abs, m)

    # 3. Labels live only on the nF feature nodes (error/token/output pass context messages)
    delta = torch.zeros(N)
    delta[:nF] = d["delta"].float()
    label_mask = torch.zeros(N, dtype=torch.bool)
    label_mask[:nF] = True

    return Data(
        x=x, edge_index=torch.stack([src, dst], dim=0), edge_attr=edge_attr,
        delta=delta, target=torch.log1p(100.0 * delta.abs()),
        label_mask=label_mask, num_nodes=N,
    )
```

### 2.4 Our Graph Architectures (`DirGATv2` & `DirGINE`), Baselines, and Loss

Attribution graphs are **directed, signed DAGs**: incoming edges ($u \to v$) tell node $v$ what pushes it past threshold, while outgoing edges ($v \to w$) tell $v$ whether its signal reaches the output or gets canceled downstream. Following **Dir-GNN** [9], our two primary architectures maintain separate upstream (`in`) and downstream (`out`) edge-conditioned operators mixed by a learned gate $\alpha = \sigma(\text{mix}) \in (0, 1)$, wrapped in 4 residual + LayerNorm blocks:

1. **Directed Edge-Aware Attention (`DirGATv2`, our highest-precision ranker):** Applies two separate multi-head `GATv2Conv` [6] operators over forward edges $(u \to v)$ and reversed edges $(v \to u)$ conditioned on the full edge feature vector $e_{uv}$, allowing each node to attend selectively to cliff-flipping parents and un-backed-up children.
2. **Directed `GINE` (`DirGINE`, our fast sum-aggregation backbone [7, 8]):** Replaces attention with expressive `GINE` sum-aggregation messages $\phi(h_u, e_{uv}) = \mathrm{ReLU}(h_u + W e_{uv})$:

$$h_v^{(l+1)} = \mathrm{LayerNorm}\!\left(h_v^{(l)} + \mathrm{MLP}\!\left((1 + \epsilon)\, h_v^{(l)} + \alpha \sum_{u \to v} \mathrm{ReLU}\!\big(h_u^{(l)} + W_{\text{in}} e_{uv}\big) + (1 - \alpha) \sum_{v \to w} \mathrm{ReLU}\!\big(h_w^{(l)} + W_{\text{out}} e_{vw}\big)\right)\right)$$

![Inside one Directed GINE layer](/home/mridulag/cs224w-final-project/blog/figures/fig3_dirgine_architecture.png)
*Figure 4. Bidirectional edge-conditioned message passing (`DirGINE` / `DirGATv2`). Node v combines its own state with separately parameterized upstream parent messages (u → v, weight α) and downstream child messages (v → w, weight 1 − α), followed by a residual MLP update and LayerNorm.*

**Baselines compared on identical splits and skeletons:**
- **Zero-training attribution baselines:** `circuit-tracer` multi-hop `influence`, `|direct effect|`, and connected `prune_graph`.
- **No-graph `Node MLP` control:** Exact same encoder, 4 residual MLP blocks, and head (`s_v = w^\top h_v^{(4)}`), but **zero edges** (`NoGraphLayer`).
- **Standard PyG & Graph-Transformer baselines:** Undirected `GCN`, `GraphSAGE`, `GATv2`, direction-ablated `DirGINE` (`in`-only, `out`-only, `undirected`), `GraphGPS` (`DirGINE` + global all-nodes self-attention [15]), and transductive `64-d` `(layer, feature_id)` embeddings.

```python
import torch
from torch import nn
from torch_geometric.nn import GATv2Conv

def mlp_block(dim: int, dropout: float = 0.0) -> nn.Sequential:
    drop = [nn.Dropout(dropout)] if dropout > 0 else []
    return nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), *drop, nn.Linear(dim, dim))

class DirGINELayer(nn.Module):
    """Directed GINE layer: separate edge-conditioned sums for u -> v (in) and v -> w (out)."""
    def __init__(self, dim: int, edge_dim: int, dropout: float = 0.0):
        super().__init__()
        self.edge_in, self.edge_out = nn.Linear(edge_dim, dim), nn.Linear(edge_dim, dim)
        self.update, self.norm = mlp_block(dim, dropout), nn.LayerNorm(dim)
        self.eps, self.mix = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        src, dst = edge_index
        agg_in = torch.zeros_like(h).index_add_(0, dst, torch.relu(h[src] + self.edge_in(edge_attr)))
        agg_out = torch.zeros_like(h).index_add_(0, src, torch.relu(h[dst] + self.edge_out(edge_attr)))
        alpha = torch.sigmoid(self.mix)
        return self.norm(h + self.update((1.0 + self.eps) * h + alpha * agg_in + (1.0 - alpha) * agg_out))

class DirGATv2Layer(nn.Module):
    """Directed edge-aware GATv2 layer over incoming (u -> v) and outgoing (v -> w) neighborhoods."""
    def __init__(self, dim: int, edge_dim: int, heads: int = 8, dropout: float = 0.0):
        super().__init__()
        mk = lambda: GATv2Conv(dim, dim // heads, heads=heads, edge_dim=edge_dim, add_self_loops=False)
        self.conv_in, self.conv_out = mk(), mk()
        self.update, self.norm = mlp_block(dim, dropout), nn.LayerNorm(dim)
        self.mix = nn.Parameter(torch.zeros(1))

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        alpha = torch.sigmoid(self.mix)
        m = alpha * self.conv_in(h, edge_index, edge_attr) + (1.0 - alpha) * self.conv_out(h, edge_index.flip(0), edge_attr)
        return self.norm(h + self.update(h + m))
```

**Hybrid Regression + Pairwise Ranking Objective:** Because 80% of nodes have $|\Delta_v| < 1\%$, pure MSE under-weights the top needles while pure ranking loses score calibration. We normalize and blend both via $\lambda \in [0, 1]$:

$$\mathcal{L} = (1 - \lambda)\,\frac{\mathrm{MSE}(s, t)}{\mathrm{Var}(t)} + \lambda\,\frac{\mathrm{RankNet}(s, t)}{\log 2}$$

```python
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

def ranknet_loss(scores, targets, batch, n_pairs: int = 4096):
    """Weighted pairwise logistic loss on random same-graph feature-node pairs."""
    nf = torch.zeros(batch.num_graphs, dtype=torch.long, device=scores.device)
    nf.index_add_(0, batch.batch, batch.label_mask.long())
    start = batch.ptr[:-1]
    g = torch.arange(batch.num_graphs, device=scores.device).repeat_interleave(n_pairs)
    i = start[g] + (torch.rand(len(g), device=scores.device) * nf[g]).long()
    j = start[g] + (torch.rand(len(g), device=scores.device) * nf[g]).long()
    diff = targets[i] - targets[j]
    w = diff.abs()                                        # down-weight tiny near-ties
    return (F.softplus(-(scores[i] - scores[j]) * torch.sign(diff)) * w).sum() / w.sum().clamp_min(1e-12)
```

---

## 3. Experiments & Results

We organize our empirical study around **three Research Questions (RQs)** testing our core graph-learning hypotheses, followed by **four Analysis Questions (AQs)** probing generalization, real LLM circuit faithfulness, speed scaling, and failure modes.

### 3.1 Research Questions

#### RQ1: Can learned models predict causal importance better than linear attribution — and what loss works best?
Every learned model (`Node MLP`, `GCN`, `GraphSAGE`, `GATv2`, `DirGINE`, `DirGATv2`) substantially outperforms `circuit-tracer` linear attribution, lifting test Spearman from **`0.549` (`influence`) to `0.655–0.696`** and nearly doubling **Precision@10 from `36.0%` to `59.3%–66.1%`** (winning on **99.4%** of test prompts).

Sweeping the loss weight $\lambda \in \{0, 0.1, 0.25, 0.5, 0.75, 0.9, 1\}$ (`32 × 4`, 2 seeds) shows *why* combining regression and ranking is critical:

![Loss weight ablation](/home/mridulag/cs224w-final-project/artifacts/gnn-loss-ablation/loss_weight.png)
*Figure 5. Test metrics against ranking weight λ (mean ± spread over 2 seeds, width 32 × 4). Increasing λ lifts Spearman, while P@10 peaks at λ = 0.75–0.9 and drops sharply at pure ranking (λ = 1).*

- **Pure ranking ($\lambda = 1$) hurts top-10 precision:** Spearman rises to `0.639`, but **P@10 drops from `0.532` to `0.487`** ($R^2 = -47$) because random pairs mostly compare tiny tail nodes while letting top-10 magnitudes drift. Anchoring with $10\%\text{–}25\%$ MSE ($\lambda = 0.75\text{–}0.9$) maximizes P@10.
- **Hard clipping hurts:** Capping $t_v$ at its 99th percentile (`2.26`) dropped P@10 from `0.532` to `0.494` ($\lambda = 0$), blurring distinctions among the largest needles; log compression alone is ideal.

#### RQ2: Does message passing add value over node features alone in learning graph structure?
A natural skeptic's question is: *if a simple `Node MLP` that ignores all graph edges (`0.655` Spearman) already gets so close to our GNN (`0.677–0.682`), do we even need message passing at all?*

The catch is that our full node features already include precomputed graph summaries (degrees, edge sums, direct logit weight, and `circuit-tracer` influence). Comparing the edge-free `Node MLP` against our inductive GNNs (`DirGINE` / `DirGATv2`) on **intrinsic node features only** versus **all features** reveals the real story (**Figure 6**):

![RQ2 message passing vs node features alone](/home/mridulag/cs224w-final-project/blog/figures/fig_rq2_message_passing.png)

- **Intrinsic features only (zero graph summaries):** The edge-free `Node MLP` drops to **`0.518` Spearman / `30.5%` P@10 / `0.491` FineWeb** (worse than linear `influence`), while `DirGINE` jumps to **`0.644` Spearman / `56.2%` P@10 / `0.557` FineWeb** — winning on **`714 / 714` (`100%`)** of test prompts.
- **All features (base + JumpReLU cliffs / topology):** Even with precomputed graph summaries, our GNNs still beat the `Node MLP` on **`95.9%` (`685 / 714`)** of test prompts (`0.677–0.682` vs. `0.655–0.663` Spearman, **`65.2%`** vs. `59.3%–60.7%` P@10), and diverge sharply on natural web text where `Node MLP` drops (`0.552 → 0.545`) while `DirGATv2` climbs to **`0.586`**.

#### RQ3: Which inductive graph design choices matter most — message-passing operator, edge directionality, or circuit-physics features?

![Architecture comparison and scaling trajectory](/home/mridulag/cs224w-final-project/blog/figures/fig5_arch_scaling.png)
*Figure 7. Left: In-distribution test Spearman (filled) vs. FineWeb OOD Spearman (ring) across architectures at 256 × 4 layers, 80 epochs. Right: Scaling width and epochs lifts both Spearman and P@10 while preserving the GNN's margin over the Node MLP.*

| Model (Base 17-d features, 80 epochs) | Test Spearman | P@10 | P@50 | FineWeb OOD |
|---|---:|---:|---:|---:|
| Random | −0.002 | 0.007 | 0.047 | −0.002 |
| \|Direct effect\| | 0.411 | 0.459 | 0.418 | 0.393 |
| Circuit-tracer influence (baseline) | 0.549 | 0.360 | 0.412 | 0.497 |
| Node MLP (no edges, 512 × 4) | 0.655 | 0.593 | 0.593 | 0.552 |
| **Directed GINE (256 × 4)** | 0.674 | 0.618 | 0.623 | 0.573 |
| **Directed GINE (512 × 4)** | **0.677** | **0.626** | **0.629** | 0.571 |
| GraphSAGE (256 × 4) | **0.678** | 0.568 | — | 0.568 |
| GATv2 (256 × 4) | 0.675 | 0.575 | — | **0.575** |
| GCN (256 × 4) | 0.664 | 0.562 | — | 0.562 |

Comparing strictly **inductive** (ID-free) architectures and domain-specific circuit features — alongside a transductive feature-ID negative control — reveals four crisp lessons:

| Inductive Progression (vs. Transductive Control) | Mode | Test Spearman | P@10 | FineWeb OOD | Joint Pruning (`k=50` / `100` MAE ↓) |
|---|---|---:|---:|---:|---|
| `DirGINE (512 × 4)` + Base (`17-d`) | Inductive | 0.677 ± 0.000 | 0.626 | 0.571 | 1.581 / 1.257 *(256×4)* |
| `DirGINE (512 × 4)` + JumpReLU cliffs | Inductive | 0.680 ± 0.000 | 0.631 | 0.576 | Zero-shot `12B`: `+0.417` |
| `GraphGPS` (`DirGINE` + global attention) | Inductive | 0.675 | 0.630 | 0.581 | `3×` training cost |
| **`DirGATv2 (256 × 4)` + Topological (`3-seed`)** | **Inductive** | **0.682 ± 0.001** | **0.647** | **0.586** | **1.566 / 1.209 (#1!)** |
| **`DirGATv2 (256 × 4)` + Topological + Cliffs** | **Inductive** | **0.682** | **0.652** | **0.586** | **ID-free / 0-shot ready** |
| **8-Model Inductive GNN Ensemble** | **Inductive** | **0.696** | **0.661** | **0.597** | **Best OOD inductive** |
| *Negative Control: `DirGATv2 + 64-d Feature-ID`* | *Transductive* | *0.719 ± 0.001* | *0.642* | *0.549 (−0.037!)* | *1.635 / 1.253 (worse; no 4B/12B)* |

1. **Local directed edge-aware attention (`DirGATv2`) beats both isotropic GNNs and global Graph Transformers (`GraphGPS`):** Plain `GCN` (`0.664`) and `GraphSAGE` (`0.678`, `56.8%` P@10) lag on top-10 precision because they ignore signed edge weights. Conditioning multi-head attention on both forward and backward edge vectors lets **`DirGATv2`** reach **`0.682` Spearman / `64.7%–65.2%` P@10 / `0.586` FineWeb OOD** (`0.696` / `0.597` across an 8-model inductive ensemble) — beating `GraphGPS` (`0.675`, `3×` cost) and proving **4-hop local directed pathways** beat all-pairs global self-attention.
2. **Bidirectional flow is essential; depth 4 is optimal:** Inside `DirGINE`, combining *both* upstream (`u → v`) and downstream (`v → u`) directions (`0.674`) beats incoming-only (`0.665`) and outgoing-only (`0.656`, barely above MLP), while deeper 6–8 layer GNNs overfit (`0.653` at `512 × 8`).
3. **Circuit-physics features (signed paths + JumpReLU cliffs) beat generic scaling:** Across our dataset, **7.2% of kept feature$\to$feature edges alone exceed their child's entire JumpReLU threshold margin** ($w_{uv} > a_v - \theta_v$), flipping the child off on ablation! Combining signed DAG total-effect paths with exact JumpReLU cliff margins and flip flags pushes inductive **`DirGATv2`** to **`65.2%` P@10** and **`0.586` FineWeb** (and lifts `DirGINE` to `0.680` / `63.1%` P@10 / `0.576` FineWeb).
4. **Why we stay inductive (rejecting transductive Feature-ID embeddings):** Letting the GNN memorize a `64-d` lookup embedding for every `Gemma-3-1B` `(layer, feature_id)` raises in-distribution Spearman to `0.719` (`99.4%` of test IDs appear in train), **but** it hurts FineWeb OOD (`0.586 → 0.549`), yields *worse* practical joint circuit pruning at `k = 50` and `k = 100` (`1.635 / 1.253` vs. `1.566 / 1.209` MAE), hurts leave-one-family-out transfer, and cannot run zero-shot on larger LLMs (`4B`/`12B`). Purely inductive graph structure wins everywhere that actually matters.

---

### 3.2 Analysis Questions

#### AQ1: Does learned causal importance generalize across tasks, natural text (`FineWeb`), and 12× larger LLMs (`Gemma-3-4B` & `12B`)?

![AQ1 generalization of inductive DirGATv2 across unseen task families, FineWeb OOD, and zero-shot 4B/12B/CLT transfer](/home/mridulag/cs224w-final-project/blog/figures/fig_aq1_generalization_dirgatv2.png)
*Figure 8. Generalization of our strictly inductive GNNs (zero feature IDs, zero target tuning). (a) Complete 5-family Leave-One-Family-Out (LOFO): inductive DirGATv2 beats circuit-tracer influence on 5/5 unseen task families (+13.2 pts macro P@10, +5.3 pts macro Spearman). (b) Natural web text (500 FineWeb OOD prompts): inductive DirGATv2 hits 0.586 (0.597 8-GNN ensemble), whereas transductive +64-d Feature-ID drops −0.037 (0.549). (c) 100% zero-shot transfer of frozen Gemma-3-1B GNNs to 4× larger Gemma-3-4B (+10.3 pts P@10 for DirGATv2), 12× larger 48-layer Gemma-3-12B (rescuing influence's collapse from 4.5% to 10.5%–15.5% P@10), and Cross-Layer Transcoders (CLT-262k).*

- **Beats linear attribution on 5/5 unseen task families (`Figure 8a`):** One pooled GNN matches or beats per-family specialists, and under **5-family Leave-One-Family-Out** (holding an entire task family out of train + val), inductive **`DirGATv2`** beats `circuit-tracer influence` on **every single unseen family** (`SVA`, `IOI`, `Facts`, `Antonyms`, `Multi-hop`), averaging **`0.620` Spearman** (`+5.3 pts` vs. `0.567` `influence`) and **`51.3%` P@10** (`+13.2 pts` vs. `38.1%`) while holding FineWeb OOD steady at `0.580` (on a strict **zero-entity-overlap split**, inductive `DirGINE` also reaches `0.655` ID / `0.577` FineWeb).
- **Natural web text (`FineWeb` OOD, `Figure 8b`):** Inductive `DirGATv2` lifts FineWeb Spearman from **`0.497` (`influence`) to `0.586`** (`0.597` 8-GNN inductive ensemble) — while transductive `+64-d Feature-ID` drops to `0.549` (`−0.037`) — proving the inductive GNN learned domain-general circuit motifs rather than prompt templates.
- **100% zero-shot transfer to `4×` / `12×` larger LLMs & Cross-Layer Transcoders (`Figure 8c`):** Because our inductive GNNs use normalized `layer / L` and **zero model-specific IDs**, we froze our `Gemma-3-1B` (`26`-layer) checkpoints and ran them **with zero target training** on **`Gemma-3-4B`** (`34` layers), **`Gemma-3-12B`** (`48` layers), and **`1B` Cross-Layer Transcoders (`CLT-262k`)**:
  - On **`Gemma-3-4B`**, frozen `1B` **`DirGATv2`** achieves **`38.7%` P@10** (**`+10.3 pts`** over `influence` `28.3%`, **`+11.7 pts`** over `DirGINE` `27.0%`) and beats both `influence` and the single-knockout oracle on `k = 10` joint pruning faithfulness (`0.414` RelErr vs. `0.536` `influence`).
  - On `48`-layer **`Gemma-3-12B`**, `circuit-tracer influence` **collapses (`0.022` Spearman, `4.5%` P@10)** because row-normalized random walks pile exponentially onto early layers — whereas frozen `1B` **`DirGATv2`** recovers **`+0.212` Spearman / `2.3×` P@10 (`10.5%`)** and beats `influence` on joint pruning at every budget `k ∈ {10, 20, 50, 100}`, while simpler **`DirGINE`** recovers **`+0.417` Spearman / `3.4×` P@10 (`15.5%`)** in `5.4 ms` (showing lighter sum-aggregation transfers even more smoothly across a `26L → 48L` depth jump).
  - On **`CLT-262k`**, both frozen `1B` GNNs transfer zero-shot (`0.592` `DirGATv2` / `0.614` `DirGINE`) and beat 1-pass `AtP` on cross-layer joint faithfulness at every `k`.

#### AQ2: Do better node rankings actually produce more faithful — and more human-readable — pruned circuits?
To verify that single-node scores survive **simultaneous multi-node ablation**, we ran physical joint-pruning evaluations in Gemma-3-1B (strict FP32, dynamically recomputing JumpReLU thresholds at every layer) across **all 714 test prompts**:

```python
@torch.no_grad()
def pre_hook(module, inp, out, pos_l, W_enc_l, b_enc_l, thr_l, remove_mask_l, pos_groups):
    """Recompute current JumpReLU activations on the perturbed residual stream, then zero removed features."""
    x_sel = out[:, pos_l, :]                                    # (B+1, m_l, d_model); row 0 = clean
    pre = (x_sel * W_enc_l).sum(-1) + b_enc_l
    acts_curr = pre * (pre > thr_l)                             # dynamic activations after upstream ablations
    removed = acts_curr[1:] * remove_mask_l                     # zero out all (1000 - k) unselected nodes
    delta = torch.zeros_like(out)
    for p, sub_idx, W_dec_lp in pos_groups:
        delta[1:, p, :] = -(removed[:, sub_idx] @ W_dec_lp)     # subtract their decoder contributions
    layer_deltas[layer] = delta                                 # added at post_feedforward_layernorm
```

![Joint circuit pruning faithfulness curves with inductive DirGATv2](/home/mridulag/cs224w-final-project/blog/figures/fig7_aq2_faithfulness_dirgatv2.png)
*Figure 9. Real joint circuit pruning in Gemma-3-1B (strict FP32, 714 held-out test prompts, cross-checked to <2e-5 logits against circuit-tracer). (a) Logit-gap MAE |m_clean − m_kept| (↓ lower is better): our inductive DirGATv2 (256×4, ID-free) is #1 at k = 50 (1.566) and k = 100 (1.209), beating circuit-tracer influence, DirGINE, single-knockout oracle, and both transductive +64-d ID models. (b) Exact normalized faithfulness 1 − |m_clean − m_kept|/|m_clean| (↑ higher is better; AUC[0..200] = 0.722 for inductive DirGATv2 vs. 0.698 influence). (c) Retained margin ratio m_kept / m_clean (94.1% retained and 100% answer preservation at k = 200).*

| Selector (`714` test prompts, strict FP32) | `k=10` MAE | `k=25` MAE | `k=50` MAE | `k=100` MAE | `k=200` MAE | Preserved (`k=50/100/200`) | Faith. AUC (`0..200`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`DirGATv2` (Inductive, 3-seed, ours)** | 2.535 | 1.993 | **1.566** | **1.209** | 0.807 | **98.5% / 99.3% / 100%** | **0.722** |
| `DirGINE` (`256×4`, Inductive, 3-seed) | 2.485 | 1.954 | 1.581 | 1.257 | 0.833 | 98.3% / 99.6% / 100% | 0.720 |
| `DirGATv2 + 64-d ID` *(Transductive)* | 2.537 | 2.020 | 1.635 | 1.253 | **0.779** | 98.2% / 99.3% / 100% | 0.719 |
| `Node MLP + 64-d ID` *(No edges)* | 2.591 | 2.038 | 1.655 | 1.242 | 0.784 | 97.5% / 98.6% / 99.7% | 0.717 |
| `circuit-tracer` Influence | **2.147** | **1.828** | 1.653 | 1.423 | 1.103 | 98.0% / 99.4% / 100% | 0.698 |
| Single-Knockout Oracle | 2.469 | 2.089 | 1.769 | 1.337 | 0.875 | 97.6% / 99.0% / 99.9% | 0.705 |
| `|Direct effect|` | 2.705 | 2.560 | 2.268 | 1.998 | 1.698 | 97.1% / 98.2% / 98.2% | 0.598 |
| Random | 2.507 | 2.488 | 2.462 | 2.413 | 2.293 | 91.8% / 92.7% / 94.2% | 0.533 |

- **Inductive `DirGATv2` is the #1 single model at practical circuit budgets (`k = 50` & `k = 100`) and overall Faithfulness AUC (`0.722` over `[0..200]`):** At `k = 50` (`5%` of nodes kept), inductive `DirGATv2` cuts logit-gap MAE to **`1.566`** (`98.5%` answer preserved, beating `influence` `1.653` at $p = 0.002$ and even beating transductive `DirGATv2 + ID` `1.635` and `Node MLP + ID` `1.655`). At `k = 100`, inductive `DirGATv2` hits **`1.209` MAE** (`99.3%` preserved — beating `influence` `1.423` at $p = 9 \times 10^{-12}$ and `DirGINE` `1.257` at $p = 0.024$), and at `k = 200` it retains **`94.1%`** of the clean margin (`0.807` MAE vs. `1.103` `influence`, $p = 5.7 \times 10^{-21}$; full `[0..1000]` AUC for inductive `DirGINE` is `0.883` vs. `0.865` `influence`, closing 67% of the oracle gap).
- **Unsigned $|\Delta_v|$ is essential:** Pruning by *signed* $+\Delta_v$ removes counterbalancing `−` inhibitors and causes the logit gap to explode to **`1.74×` clean at $k = 50$ and `3.24×` at $k = 500$**!
- **Qualitative proof on held-out IOI (`Figure 10`):** On `ioi_00995` (*"While Michael and Tom were working at the store, Tom gave a basket to"* $\to$ `"Michael"` vs. `"Tom"`), linear `influence` (`4/10` correct) wastes 5 picks on `"While"` and **completely misses the repeated subject `"Tom"` at position 11 ($S_2$)**! In 2 ms, our GNN (`7/10` correct, `94%` of top-10 $|\text{effect}|$) recovers the exact Wang et al. [12] IOI circuit — including the **same `"Tom"` feature (`L16 f4257`) flipping causal sign** from 1st `"Tom"` (`pos 4`, `-0.61`) to 2nd `"Tom"` (`pos 11`, `+0.36`, S-Inhibition!):

![Semantically labeled held-out IOI test circuit](/home/mridulag/cs224w-final-project/blog/figures/fig8_test_ioi_semantic.png)
*Figure 10. Held-out test IOI prompt (`ioi_00995`, "While Michael and Tom were working at the store, Tom gave a basket to" → "Michael" vs. "Tom", clean gap +4.59) with verified Gemma Scope 2 feature meanings. (a) True FP32 knockout top-10. (b) Linear `circuit-tracer` influence top-10 (4/10 correct; misses S₂ at pos 11 and output routers at pos 15). (c) Directed GINE top-10 (7/10 correct, 94% of top-10 |effect|), recovering IO detection, S₁ vs. S₂ polarity flip (`L16 f4257`), and output routing. (d) Gemma Scope 2 corpus examples.*

*(Downstream bonus: plugging our zero-shot `1B → 4B` `DirGINE` into automated *SHIFT* [14] gender-shortcut removal on `Bias-in-Bios` lifted worst-group accuracy on minority male nurses / female surgeons from **`60.0%` to `70.0%`**!)*

#### AQ3: How much computation does amortized graph learning save — and how does it scale?
We benchmarked sequential knockouts (`bs=1`), custom batched knockouts (`bs=250`), graph feature extraction, inductive **`DirGATv2 (256×4)`** & **`DirGINE (512×4)`** forward passes, and full end-to-end `circuit-tracer` attribution + scoring in strict FP32 across 25 stratified prompts (`3–27` tokens) and all `714` test prompts (`1,214` graphs for idle A100 latency):

![Wall-clock speed comparison with inductive DirGATv2, feature prep, and end-to-end time](/home/mridulag/cs224w-final-project/blog/figures/fig9_aq3_speed_dirgatv2.png)
*Figure 11. (a) Per-prompt wall-clock latency (log scale) for scoring all 1,000 feature nodes of one prompt, explicitly separating forward-only GNN time, CPU feature calculation (`20.4 ms` topological / `2.9 ms` base-17), and full end-to-end `circuit-tracer` attribution + scoring (`1.33 s` with inductive `DirGATv2` vs. `2.15 s` with batched H100 knockouts). (b) Latency vs. prompt length (`3–27` tokens): batched LLM knockouts grow `7.5×` (`0.45 s → 3.4 s`), while `Feature Calc + DirGATv2` stays completely flat at `~27 ms`.*

| Scoring Method (all 1,000 nodes / prompt, FP32) | Device | Latency / prompt | Time for 1,000 prompts | Speedup vs. 1-by-1 | Speedup vs. batched (250) |
|---|---|---:|---:|---:|---:|
| One-by-one knockouts (`bs=1`, 1,000 passes) | V100-32GB | **43.83 s** | **12.2 hours** | 1× | 0.04× |
| End-to-end: `circuit-tracer` (`1.30 s`) + batched KO (`0.84 s`) | H100-80GB | **2.15 s** | **35.8 min** | 20× | 0.76× *(e2e)* |
| Batched knockouts only (`bs=250`, 4 passes) | V100-32GB | **1.64 s** | **27.3 min** | 27× | 1× |
| **End-to-end: `circuit-tracer` (`1.30 s`) + feat + `DirGATv2`** | H100 + CPU + A100 | **1.33 s** | **22.2 min** | **~33×** | **1.61× *(e2e)*** |
| **Feature calc (`20.4 ms`) + `DirGATv2` (`256×4`, inductive)** | CPU + A100 | **27.2 ms** | **27.2 s** | **1,608×** | **60×** |
| **Feature calc (`2.9 ms`) + `DirGINE` (`512×4`, inductive)** | CPU + V100 | **8.64 ms** | **8.6 s** | **5,073×** | **190×** |
| **`DirGATv2` (`256×4`, inductive, forward only)** | A100-80GB *(idle)* | **6.81 ms** | **6.8 s** | **6,436×** | **240×** |
| `DirGINE` (`512×4`, inductive, forward only) | A100-80GB *(idle)* | **3.53 ms** | **3.5 s** | **12,416×** | **463×** |

Including full topological feature calculation (`20.4 ms` CPU; `22.2 ms` with JumpReLU cliffs), our best inductive **`DirGATv2 (256×4)`** scores all 1,000 nodes in **`27.2 ms`** (`6.81 ms` idle A100 GPU forward pass — **`1,608×` faster** than 1-by-1 knockouts and **`60×` faster** than `bs=250` V100 knockouts; lightweight `base17 + DirGINE` takes **`8.64 ms`**, `5,073×` / `190×`). End-to-end including `circuit-tracer` attribution (`1.30 s` on H100), `attribution + feat + DirGATv2` finishes in **`1.33 s`** vs. **`2.15 s`** for `attribution + batched knockouts` (`1.61×` faster end-to-end on short 1B prompts, `~33×` vs. 1-by-1) — and as **Figure 11(b)** shows, LLM knockout cost grows `7.5×` with prompt length and explodes with model size (on `Gemma-3-12B` FP32, `bs=256` OOMs an 80 GB H100 while our inductive GNN stays flat at milliseconds, `700×` faster than 500 knockouts!).

#### AQ4: Where and why do single-node learned importance scores fail — and how can we fix them?
1. **The $k \le 10$ extreme-sparsity failure — and our Mask-Conditioned GNN fix:** Look back at **Figure 9 ($k = 10$)**: *every* single-node ranker (including our GNN, `DirGATv2`, pairwise conditional-knockout weighting [`+1.7%` P@10], and even the **1,000-pass single-node oracle**!) trails `influence` at $k = 10$ (`0.495–0.507` vs. `0.550`). Why? Single-node knockouts favor **late-layer final-token features** (median layer 16–17), which lose their upstream inputs when 990 nodes are wiped out at once! To test a true combinatorial fix on a strict **zero-entity-overlap split**, we sampled just **`M = 32` random multi-node coalition masks per prompt** (`56.5 ms/prompt`, `21.9×` cheaper than 1,000 single-node knockouts) and trained a **Mask-Conditioned `DirGINE`** $\hat{m}(G, z)$ taking candidate mask $z \in \{0, 1\}^{1000}$ as a node input. `Mask-DirGINE` achieves **`2.1×–3.3×` higher unseen-entity $R^2$ (`0.211`) than no-edge `Mask-MLP` (`0.102`) / `DeepSets` (`0.065`)**, and optimizing $z$ inside `Mask-DirGINE` (`102 ms`, `0` LLM passes) **eliminates the $k \le 20$ dip completely** (`0.538 / 0.591 / 0.630` faithfulness at $k = 5 / 10 / 20$ vs. `0.490 / 0.498 / 0.527` for `influence`)!
2. **Off-graph dormant sleepers & frozen Q/K attention:** Even with exact JumpReLU cliff margins, `circuit-tracer`'s 1,000-node graph omits dormant features (`3,000–26,000` others) that can wake up after an ablation, as well as dynamic Q/K attention shifts — explaining why single-node Spearman plateaus near `0.68–0.73` rather than `1.0`.
3. **Single-token vs. multi-token generation:** Our dataset focuses on single-token contrastive prompts; extending amortized mask surrogates to long Chain-of-Thought trajectories (where brute-force knockouts take hours) is a major next frontier.

---

## 4. Conclusion

Linear attribution graphs give mechanistic interpretability a scalable lens into language models, but linear influence systematically misranks features in the presence of **JumpReLU thresholds, parallel backups, and inhibitory cancellations**. By framing causal circuit pruning as **directed, edge-aware graph learning** in PyTorch Geometric:
- **Who should care:** Safety researchers and interpretability tools (`circuit-tracer`, Neuronpedia) get a drop-in **2–7 ms learned pruner** that doubles top-10 causal precision (`36% → 65–67%`), recovers human-readable circuits (**Figures 3 & 8**), rescues deep-model collapse **zero-shot on 48-layer `Gemma-3-12B`** (`-0.001 → +0.417`), and scales to combinatorial subset selection via `Mask-DirGINE`.
- **Open resources for the community:** Our public strict-FP32 dataset ([mridulag/gemma3-1b-attribution-knockouts](https://huggingface.co/datasets/mridulag/gemma3-1b-attribution-knockouts), `5,252` graphs, `4.74M` knockout labels), [codebase](https://github.com/ArjunGupte1/cs224w-final-project), and [Google Colab](https://colab.research.google.com/gist/mridulagarwal03/d5712d04bd83f152504724c67668510d/cs224w_gnn_attribution_pruning.ipynb) provide the first real-LLM benchmark bridging Graph ML and mechanistic interpretability.
- **Next steps:** Scaling mask-conditioned graph surrogates to multi-token Chain-of-Thought reasoning, dynamic attention edges, and automated safety/fairness interventions at frontier scale.

---

## References

[1] E. Ameisen, J. Lindsey, A. Pearce, et al. *Circuit Tracing: Revealing Computational Graphs in Language Models.* Transformer Circuits Thread, 2025.

[2] M. Hanna, M. Piotrowski, J. Lindsey, and E. Ameisen. *circuit-tracer: A New Library for Finding Feature Circuits.* BlackboxNLP Workshop, 2025.

[3] L. Zhang and J. Wang. *When Attribution Patching Lies: Diagnosis and a Second-Order Correction.* arXiv:2606.09899, 2026.

[4] C. Tan, M. Lampert, C. Maynard, A. Ramakrishnan, T. Eliassi-Rad, and I. Scholtes. *Can Graph Learning Learn Circuits?* Learning on Graphs Conference (LoG), Extended Abstract Track, arXiv:2608.08536, 2026.

[5] A. Mueller, J. Brinkmann, M. Li, S. Marks, K. Pal, N. Prakash, C. Rager, A. Sankaranarayanan, A. S. Sharma, J. Sun, E. Todd, D. Bau, and Y. Belinkov. *MIB: A Mechanistic Interpretability Benchmark.* ICML, 2025.

[6] M. Fey and J. E. Lenssen. *Fast Graph Representation Learning with PyTorch Geometric.* ICLR Workshop on Representation Learning on Graphs and Manifolds, 2019.

[7] K. Xu, W. Hu, J. Leskovec, and S. Jegelka. *How Powerful are Graph Neural Networks?* ICLR, 2019.

[8] W. Hu, B. Liu, J. Gomes, M. Zitnik, P. Liang, V. Pande, and J. Leskovec. *Strategies for Pre-training Graph Neural Networks.* ICLR, 2020.

[9] E. Rossi, B. Charpentier, F. Di Giovanni, F. Frasca, S. Günnemann, and M. M. Bronstein. *Edge Directionality Improves Learning on Heterophilic Graphs.* Learning on Graphs Conference (LoG), 2023.

[10] A. Arora, Z. Wu, J. Steinhardt, and S. Schwettmann. *Language Model Circuits are Sparse in the Neuron Basis.* ICML, 2026.

[11] A. Geiger, D. Ibeling, A. Zur, M. Chaudhary, S. Chauhan, J. Huang, A. Arora, Z. Wu, N. Goodman, C. Potts, and T. Icard. *Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability.* Journal of Machine Learning Research (JMLR), 26:1–64, 2025.

[12] K. Wang, A. Variengien, A. Conmy, B. Shlegeris, and J. Steinhardt. *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small.* ICLR, 2023.

[13] F. Zhang and N. Nanda. *Towards Best Practices of Activation Patching in Language Models: Metrics and Methods.* ICLR, 2024.

[14] S. Marks, C. Rager, E. J. Michaud, Y. Belinkov, D. Bau, and A. Mueller. *Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models.* ICLR, 2025.

[15] L. Rampášek, M. Galkin, V. P. Dwivedi, A. T. Luu, G. Wolf, and D. Beaini. *Recipe for a General, Powerful, Scalable Graph Transformer.* NeurIPS, 2022.
