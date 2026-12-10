# Learning to Prune Language Model Circuits with Graph Neural Networks

*By Arjun Gupte, Mridul Agarwal, and Sarthak Mangla as part of the Stanford CS224W course project.*

> **Dataset (public):** [mridulag/gemma3-1b-attribution-knockouts](https://huggingface.co/datasets/mridulag/gemma3-1b-attribution-knockouts) (5,252 attribution graphs, 4.7M+ FP32 knockout labels)
> **Code:** [ArjunGupte1/cs224w-final-project](https://github.com/ArjunGupte1/cs224w-final-project)
> **Reproducible Google Colab:** [Open in Google Colab](https://colab.research.google.com/gist/mridulagarwal03/d5712d04bd83f152504724c67668510d/cs224w_gnn_attribution_pruning.ipynb)

---

*Reading tip: Every new interpretability or graph-ML concept below has a short collapsible box you can expand for a 30-second plain-English explanation (when porting to Medium, these become styled blockquote callouts).*

## 1. Motivation

Why does a language model like **Gemma-3-1B** complete the sentence:

> *"The capital of Texas is ___"*

with **"Austin"** instead of **"Dallas"** or **"Houston"**—or predict **"Mary"** over **"John"** on *"When John and Mary went to the store, John gave a drink to ___"*?

Mechanistic interpretability seeks to reverse-engineer such predictions as a **causal subgraph (circuit)** $$\mathcal{C} \subseteq \mathcal{G}$$ of the model's computational graph $$\mathcal{G}$$ [1, 5, 11]: specifically, a **minimal** subset of internal features and pathways that is **causally faithful** to the full model on a target behavior metric $$m(x)$$ — meaning ablating its complement $$\mathcal{G} \setminus \mathcal{C}$$ preserves $$m(x)$$ (**sufficiency**), while ablating components inside $$\mathcal{C}$$ disrupts it (**necessity**).

Recent circuit-tracing tools (`circuit-tracer`, used in production safety and interpretability audits by Anthropic, Neuronpedia, and Goodfire [1, 2]) replace each MLP block with a sparse **transcoder** whose features correspond to human-readable concepts (like *"duplicate name"* or *"plural subject"*), and trace a directed, weighted **attribution graph** for the prompt.

<details>
<summary><strong>How are transcoder features assigned human-readable concepts?</strong></summary>

Transcoders are trained completely **unsupervised**: no human hands them concept labels during training. Each transcoder replaces an MLP block with a much wider sparse layer (e.g., 16,384 features) trained only to reconstruct the MLP's output while keeping almost all features at zero via a learned **JumpReLU activation threshold**. Because so few features can fire on any token, each feature is pushed to specialize in one cleaner pattern rather than mixing unrelated concepts like raw neurons do.

**Concept labels are assigned after training** in two ways:
1. **Top-activating examples:** run the trained transcoder over millions of tokens of text and collect the snippets where feature $$i$$ fires most strongly (e.g., if it fires almost exclusively on the second appearance of a person's name in a sentence, we label it *"duplicate name"*).
2. **Output token effects (logit lens):** project the feature's decoder vector $$W_{\text{dec}}[i]$$ through the unembedding matrix to see which words it directly boosts or suppresses.

Researchers read these examples directly in an interactive viewer or pass them to an automated LLM explainer (*auto-interp*) to generate short one-line descriptions.

</details>

<details>
<summary><strong>How are the directed edge weights in an attribution graph calculated?</strong></summary>

To assign a weight $$A[t, s]$$ to the directed edge from an earlier source feature $$s$$ at `(layer l, pos p)` to a later target feature $$t$$ at `(layer l', pos p')`, `circuit-tracer` builds a **locally linearized replacement model** around the prompt:
1. Replace each MLP with its transcoder plus a fixed reconstruction-error term so the model's exact clean output is preserved.
2. **Freeze every nonlinearity** at its clean-pass value: attention patterns (who attends to whom), LayerNorm scales, and MLP gates.

Once those are frozen, everything flowing between layer $$l$$ and layer $$l'$$ through the residual stream and attention value/output projections is a **pure linear map** $$J_{(l,p)\to(l',p')}$$. Feature $$s$$ writes $$a_s \cdot W_{\text{dec}}[s]$$ into the residual stream, and target feature $$t$$ reads along its encoder vector $$W_{\text{enc}}[t]$$. The directed edge weight is therefore exact in this frozen model:

$$A[t, s] = a_s \cdot \big(W_{\text{dec}}[s]^\top J_{(l,p)\to(l',p')}\, W_{\text{enc}}[t]\big)$$

For the final **output node** (our logit gap $$m(x) = z_a - z_f$$), the reading vector is simply the unembedding difference $$W_U[a] - W_U[f]$$. In practice, `circuit-tracer` injects $$W_{\text{enc}}[t]$$ as a gradient at target $$t$$ and runs **one backward pass** through the frozen graph to read off $$A[t, s]$$ for every upstream source $$s$$ simultaneously.

</details>

Even for a short 15-word sentence, **4,000–27,000 transcoder features** fire across Gemma-3-1B. `circuit-tracer` first heuristically narrows this full graph to a tractable candidate subgraph—in our dataset, the **1,000 highest-influence feature nodes** and hundreds of thousands of dense attribution edges. To get a compact, human-readable **circuit**, practitioners must prune that ~1,000-node candidate graph down to the ~10–100 nodes that actually drive the answer.

<details>
<summary><strong>Real-world application: Why does pruning a 1,000-node graph down to ~15–50 nodes matter in industry?</strong></summary>

Think of debugging a 100,000-line codebase: a stack trace saying *"1,000 functions ran during this request"* cannot be read or edited by an engineer. Isolating the **15–50 truly causal features** powers concrete safety and debugging workflows at AI labs:
1. **Surgical de-biasing without retraining (*SHIFT*, Marks et al. [14]):** Pruning a profession classifier's attribution graph to ~20–40 features lets engineers spot and ablate just the handful of gender-pronoun shortcut features — removing gender bias without balanced labels or retraining.
2. **Auditing hidden reasoning & unfaithful Chain-of-Thought (Ameisen et al. [1]):** When an LLM rationalizes a hinted wrong answer, output text looks benign; pruning the internal graph to ~30 readable nodes exposes `[user-hint feature] → [target answer] → [backward rationalization]` instead of genuine math reasoning.
3. **Diagnosing hallucinations & jailbreaks:** Compact circuits reveal whether a factual error came from a missing entity detector vs. an over-active prior, and which refusal features a jailbreak bypassed.
4. **Targeted model steering without collateral damage:** Clamping 500 noisy features (including generic `<bos>` / `"The"` features!) wrecks fluency; steering only the 10–30 causal bottleneck features flips behavior cleanly.

</details>

Standard pruning ranks nodes using **linear attribution scores** (such as `circuit-tracer`'s multi-hop *influence* score [1]), which hold attention patterns and layer norms fixed. That linear approximation is fast, but it misses how other features respond when a feature is removed: **neural networks have nonlinear activation thresholds, backups, and cancellations** [3].

<details>
<summary><strong>What are thresholds, backups, and cancellations?</strong></summary>

Three neighborhood interactions routinely cause linear attribution scores to disagree with true knockout effects:
- **Activation thresholds:** Because each transcoder feature uses a JumpReLU threshold, a downstream feature sitting just above its threshold can be switched completely off by removing a small-edge parent (Figure 1a), making that parent far more causally important than its edge weight suggests.
- **Backups (redundancy / self-repair):** Two parallel pathways can both push toward the same answer (like an OR-gate), or a downstream component can compensate when an upstream feature is ablated. A feature can carry a large linear edge weight yet have a small individual knockout effect because its backup still fires.
- **Cancellations (destructive interference):** Roughly half of active features push *for* the answer and half push *against* it (for example, one path adds `+2.0` logits while a competing path subtracts `−1.8`). Removing an inhibitory feature *increases* the logit gap (a negative knockout effect), and overlapping opposite-signed paths can mask a node's true sensitivity under unsigned linear scores.

</details>

![Why linear attribution misranks nodes and our GNN pipeline](/home/mridulag/cs224w-final-project/blog/figures/fig1_concept_pipeline.png)
*Figure 1. Three neighborhood interactions that cause linear attribution to disagree with true knockouts: (a) activation thresholds — knocking out either A₁ (+0.9) or A₂ (+0.3) drops B below threshold 1.0 and switches it off; (b) backups — removing A₁ (+1.3) leaves B active because A₂ (+1.2) covers for it; (c) cancellations — removing an inhibitory feature A₂ (−1.8) raises the logit gap from +0.2 to +2.0. (d) Our pipeline: pay the cost of real FP32 knockouts once to train a Directed GNN that scores all 1,000 candidate nodes of any new prompt in milliseconds.*

<details>
<summary><strong>What does "causally responsible" mean, and what is a feature knockout?</strong></summary>

A feature firing during a prompt only proves **correlation**, not causation. On *"The capital of France is ___"*, a *"French cuisine"* feature might fire simply because `"France"` appeared in the prompt, even if it has nothing to do with predicting `"Paris"`. A **feature knockout (zero ablation)** is the direct causal test: subtract that feature's output (`activation × decoder vector`) from the residual stream at its layer and token, let all later layers recompute normally, and check if the answer changes.

</details>

A direct **feature knockout** measures true causal importance by removing a feature's contribution and observing how the prediction changes—but testing all 1,000 candidate nodes one by one takes **1,000 forward passes per prompt** (~**44 seconds** sequentially on a V100 GPU). **Our central hypothesis:** because thresholds, backups, and cancellations are governed by a feature's **multi-hop graph neighborhood**, we can train a **Graph Neural Network (GNN)** once on measured FP32 knockouts to predict causal importance in **milliseconds**.

---

## 2. Methods

### 2.1 Problem Formulation
Given an input prompt $x$, `circuit-tracer` constructs a directed attribution graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$, where each feature node $v \in \mathcal{V}_{\text{feat}}$ corresponds to an active transcoder feature at `(layer l, position p, feature i)`, and each directed edge $(u \to v) \in \mathcal{E}$ carries weight $w_{uv} = A[v, u]$ estimating $u$'s frozen-linear contribution to $v$.

Rather than measuring raw output probability, we evaluate the **logit gap** between the correct single-token answer $a$ and a plausible **counterfactual foil** $f$ (following MIB [5]):

$$m(x) = z_a(x) - z_f(x)$$

<details>
<summary><strong>Why measure a "logit gap" with a counterfactual foil instead of raw probability?</strong></summary>

Raw probabilities can hide competing effects because softmax squashes everything into `[0, 1]`. Measuring `logit(correct) - logit(foil)` directly tracks why the model chose `"are"` over `"is"` on *"The quiet horses close to the door ___"* vs. *"The quiet horse close to the door ___"* — isolating grammatical number rather than generic features that merely predict *"a verb comes next"*.

</details>

We define the normalized **causal importance (knockout effect)** of feature $v$ with clean activation $a_v$ by subtracting $a_v \cdot W_{\text{dec}}[l, i]$ from the MLP output at $(l, p)$ in the real model, letting all downstream attention and JumpReLU layers recompute normally, and measuring:

$$\Delta_v = \frac{m(x) - m_{-v}(x)}{m(x)}$$

Instead of running 1,000 forward passes per prompt, we learn a GNN $f_\theta(\mathcal{G})_v$ that predicts a calibrated ranking score $s_v$ for every candidate feature directly from $\mathcal{G}$, supervised on the log-compressed magnitude target $t_v = \log(1 + 100\,|\Delta_v|)$.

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

<details>
<summary><strong>Quick refresher: Why strict Float32 (FP32) precision is non-negotiable</strong></summary>

In **BF16** (16-bit brain float), when a logit is near `15.0`, the smallest representable step is `0.125`. Because most single-feature knockouts shift a logit by `0.005–0.05`, BF16 rounds them to `0` or `0.125`, destroying the ranking signal! Running everything in strict **FP32** (TF32 disabled) gives **995 / 1,000** unique effects per graph, **$\ge 0.99999$ Spearman** against FP64 reruns (`470` prompts, median diff $1.1 \times 10^{-5}$ logits), and $\le 2.6 \times 10^{-5}$ agreement with `circuit-tracer`'s `feature_intervention` (`191` prompts).

</details>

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
6. **Extended `v3` structural & JumpReLU cliff features (+19 node dims, +9 edge dims):** For our strongest models, we add a DAG-propagated signed linear total-effect sweep $T_v$, within-layer activation z-scores/ranks, `(layer, pos)` peer counts, top-64 out-edge stats, error/token input shares, un-truncated output-sink edges (`fullsink`), and **exact JumpReLU threshold margins** from Gemma Scope 2's `.safetensors` (`log(1 + θ_v)`, `log(1 + (a_v − θ_v))`, `log(a_v / θ_v)`, plus edge cliff-flip indicators $\mathrm{symlog}(w_{uv} / (a_v - \theta_v))$ and $\mathbb{1}[a_v - w_{uv} \le \theta_v]$).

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
<details>
<summary><strong>New to Graph Neural Networks? Click for a 30-second intuition on Directed Message Passing</strong></summary>

In each layer of a GNN, every node collects messages from its connected neighbors (incorporating edge weights), aggregates them, and updates its hidden vector $h_v \in \mathbb{R}^d$. Stacking **4 layers** lets every node inspect a **4-hop neighborhood** — seeing whether a child sits near its JumpReLU cliff or whether a sibling path backs it up.

</details>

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

<details>
<summary><strong>Quick guide to our evaluation metrics: Spearman, P@k, Sufficiency, and Necessity</strong></summary>

- **Spearman ρ (-1 to 1):** correlation between predicted and true knockout orderings across all 1,000 nodes (`1.0` = exact order).
- **Precision@10 (P@10):** fraction of the true top-10 causal nodes recovered in the model's top 10.
- **Exact Faithfulness (keep top-k):** $1 - |m_{\text{clean}} - m_{\text{kept-}k}| / |m_{\text{clean}}|$ when keeping only the top-$k$ nodes and zero-ablating the other `1,000 - k` together in Gemma-3-1B (`1.0` = reproduces the exact clean logit gap).
- **Necessity (drop top-k):** disruption when knocking out *only* the top-$k$ nodes while keeping the rest.

</details>

### 3.1 Research Questions

#### RQ1: Can learned models predict causal importance better than linear attribution — and what loss works best?
Every learned model (`Node MLP`, `GCN`, `GraphSAGE`, `GATv2`, `DirGINE`, `DirGATv2`) substantially outperforms `circuit-tracer` linear attribution, lifting test Spearman from **`0.549` (`influence`) to `0.655–0.724`** and nearly doubling **Precision@10 from `36.0%` to `59.6%–67.0%`** (winning on **99.4%** of test prompts).

Sweeping the loss weight $\lambda \in \{0, 0.1, 0.25, 0.5, 0.75, 0.9, 1\}$ (`32 × 4`, 2 seeds) shows *why* combining regression and ranking is critical:

![Loss weight ablation](/home/mridulag/cs224w-final-project/artifacts/gnn-loss-ablation/loss_weight.png)
*Figure 5. Test metrics against ranking weight λ (mean ± spread over 2 seeds, width 32 × 4). Increasing λ lifts Spearman, while P@10 peaks at λ = 0.75–0.9 and drops sharply at pure ranking (λ = 1).*

- **Pure ranking ($\lambda = 1$) hurts top-10 precision:** Spearman rises to `0.639`, but **P@10 drops from `0.532` to `0.487`** ($R^2 = -47$) because random pairs mostly compare tiny tail nodes while letting top-10 magnitudes drift. Anchoring with $10\%\text{–}25\%$ MSE ($\lambda = 0.75\text{–}0.9$) maximizes P@10.
- **Hard clipping hurts:** Capping $t_v$ at its 99th percentile (`2.26`) dropped P@10 from `0.532` to `0.494` ($\lambda = 0$), blurring distinctions among the largest needles; log compression alone is ideal.

#### RQ2: Does graph message passing genuinely improve causal prediction over node features alone?
At first glance, our 17-feature `Node MLP` (`0.655` Spearman, `59.6%` P@10) already captures ~80% of the gain over `influence` (`0.549`) — why? Because `base17` is **not** graph-blind: we deliberately handed it **SIGN-style precomputed 1-hop and infinite-hop graph summaries** (`log_influence`, `direct_symlog`, degrees, and `in_sum` vs. `in_abs_sum`)!

To isolate how much message passing actually learns from the edges, we ran a controlled ablation stripping those precomputed graph summaries out and leaving **only intrinsic node features** (`node_type`, `layer`, `position`, `is_last_position`, `log_activation`):
- **Truly graph-blind `Node MLP` (`256 × 4`, 2 seeds):** drops to **`0.518 ± 0.002` Spearman** and **`30.5%` P@10** (worse than `circuit-tracer` influence!).
- **4-layer `DirGINE` on the exact same intrinsic inputs:** jumps to **`0.644 ± 0.001` Spearman** and **`56.2%` P@10** (**`+0.126` Spearman, `+25.7` pts P@10**), **beating the Node MLP on `714 / 714` (`100.0%`, paired $z = +91.3$) of test prompts**!
- **Even on top of all 17 precomputed graph features**, message passing still adds **`+0.022` Spearman** and **`+2.7` pts P@10** (`0.677` vs. `0.655`), beating the 17-feature `Node MLP` on **95.5% (`682 / 714`)** of test prompts — matching Tan et al.'s `+0.020` message-passing gain on synthetic circuits [4].

#### RQ3: Which graph inductive biases work best — Direction, Local Attention (`DirGATv2`), Global Attention (`GraphGPS`), JumpReLU Cliffs, or Feature-ID Embeddings?
<details>
<summary><strong>Quick cheat sheet: Comparing our GNN backbones</strong></summary>

- **GCN / GraphSAGE:** undirected degree-weighted or mean neighbor aggregation (ignores signed edge features).
- **GATv2 / DirGATv2:** learned multi-head edge-conditioned attention (`DirGATv2` separates upstream `u → v` and downstream `v → w`).
- **DirGINE:** expressive edge-conditioned sum aggregation separated by direction.
- **GraphGPS:** pairs each local `DirGINE` layer with global all-pairs Transformer self-attention across all ~1,400 nodes.

</details>

![Architecture comparison and scaling trajectory](/home/mridulag/cs224w-final-project/blog/figures/fig5_arch_scaling.png)
*Figure 6. Left: In-distribution test Spearman (filled) vs. FineWeb OOD Spearman (ring) across architectures at 256 × 4 layers, 80 epochs. Right: Scaling width and epochs lifts both Spearman and P@10 while preserving the GNN's margin over the Node MLP.*

| Model (`base17` features, 80 epochs) | Test Spearman | P@10 | P@50 | FineWeb OOD |
|---|---:|---:|---:|---:|
| Random | −0.002 | 0.007 | 0.047 | −0.002 |
| \|Direct effect\| | 0.411 | 0.459 | 0.418 | 0.393 |
| Circuit-tracer influence (baseline) | 0.549 | 0.360 | 0.412 | 0.497 |
| Node MLP (no edges, 512 × 4) | 0.655 | 0.596 | 0.591 | 0.552 |
| **Directed GINE (256 × 4)** | 0.674 | 0.613 | 0.622 | 0.568 |
| **Directed GINE (512 × 4)** | **0.677** | **0.623** | **0.626** | 0.569 |
| GraphSAGE (256 × 4) | **0.678** | — | — | 0.568 |
| GATv2 (256 × 4) | 0.675 | — | — | **0.575** |
| GCN (256 × 4) | 0.664 | — | — | 0.562 |

Pushing beyond `base17` with **directed attention (`DirGATv2`)**, **`GraphGPS`**, **exact JumpReLU cliff features (`v3`)**, and **transductive `64-d` `(layer, feature_id)` embeddings** reveals four sharp design lessons:

| Model Variant | Mode | Test Spearman | P@10 | FineWeb OOD | Zero-Shot `4B` / `12B` Transfer |
|---|---|---:|---:|---:|---|
| `DirGINE (512 × 4)` + JumpReLU cliffs | Inductive | 0.680 ± 0.000 | 0.631 | 0.576 | **Yes** (`+0.417` vs. `−0.001` on `12B`!) |
| **`DirGATv2 (256 × 4)` + `v3` (`v2` + cliffs)** | Inductive | **0.682 ± 0.000** | **0.650** | **0.586** | **Yes** (ID-free) |
| `GraphGPS` (`DirGINE` + global attention) | Inductive | 0.675 | 0.630 | 0.581 | Yes (`3×` training cost) |
| `Node MLP (512)` + `64-d` Feature-ID | Transductive | 0.713 ± 0.000 | 0.639 | 0.542 (−0.04) | No (`1B`-specific IDs) |
| **`DirGATv2` + `v2` + `64-d` Feature-ID** | Transductive | **0.719 ± 0.001** | 0.642 | 0.549 (−0.04) | No (`1B`-specific IDs) |
| **Rank-Blend: 3 ID + 3 non-ID `DirGATv2` (`v3`)** | Hybrid (`1B`) | **0.725** | **0.666** | **0.592** | Partial |

1. **Bidirectional flow is essential; depth 4 is optimal:** Inside `DirGINE`, combining *both* directions (`0.674`) beats incoming-only (`0.665`) and outgoing-only (`0.656`, barely above MLP); deeper 6–8 layer GNNs overfit (`0.653` at `512 × 8`).
2. **JumpReLU cliffs + `DirGATv2` push inductive P@10 past `65%`:** Across our dataset, **7.2% of kept feature$\to$feature edges alone exceed their child's entire JumpReLU threshold margin** ($w_{uv} > a_v - \theta_v$), flipping the child off on ablation! Adding these exact cliff indicators lifts `DirGINE` to `0.680` / `63.1%` P@10 and `DirGATv2 + v3` to **`0.682` Spearman / `65.0%` P@10 (3 seeds) / `0.586` FineWeb** (`0.696` / `0.597` FineWeb when rank-ensembled across non-ID models).
3. **Global attention (`GraphGPS`) is unnecessary:** Adding $O(N^2)$ global self-attention matches `DirGATv2` (`0.675`) at `3×` the cost — **4-hop local directed neighborhoods already capture the causal physics**.
4. **Inductive structure vs. Transductive Feature-ID memorization:** Learning a `64-d` embedding per `(layer, feature_id)` jumps in-distribution Spearman to **`0.719`** (`0.732` / `67.0%` P@10 for an 8-model ensemble, since `99.4%` of test IDs appear in train), with `DirGATv2 + ID` beating `Node MLP + ID` ($p = 2 \times 10^{-83}$). However, feature IDs **hurt FineWeb OOD (`−0.04`)** and cannot transfer to other models, whereas rank-blending ID + non-ID models gets **`0.725` ID (`66.6%` P@10) and `0.592` FineWeb** on Gemma-3-1B.

---

### 3.2 Analysis Questions

#### AQ1: Does learned causal importance generalize across tasks, natural text (`FineWeb`), and 12× larger LLMs (`Gemma-3-4B` & `12B`)?
- **Pooled training beats per-family specialists & transfers to unseen task families:** One pooled GNN matches per-family specialists on large families (`SVA`, `IOI`) and beats them on smaller families. Under **leave-one-family-out** (holding an entire task family out of train + val), `DirGINE` averages **`0.606` Spearman** vs. **`0.567`** for `influence` (and on a strict **zero-entity-overlap split**, `DirGINE` reaches **`0.655` ID / `0.577` FineWeb**).
- **Natural web text (`FineWeb` OOD):** Inductive `DirGATv2` lifts FineWeb Spearman from **`0.497` (`influence`) to `0.586`** (`0.597` ensemble), proving the GNN learned domain-general circuit motifs rather than prompt templates.
- **Zero-shot transfer across model scales (`1B → 4B & 12B`) and dictionary types (`PLT → CLT`):** Because our inductive GNNs use normalized `layer / L` and **zero model-specific IDs**, we froze our `Gemma-3-1B` (`26`-layer) `DirGINE` and evaluated it **100% zero-shot** on **`Gemma-3-4B`** (`34` layers), **`Gemma-3-12B`** (`48` layers), and **`1B` Cross-Layer Transcoders (`CLT-262k`)**. On `48`-layer `Gemma-3-12B`, `circuit-tracer` `influence` **collapses to `-0.001` Spearman** (`4.5%` P@10) because row-normalized random walks pile exponentially onto layers `0–5` — whereas our frozen `1B` `DirGINE` recovers **`+0.417` Spearman** (`thr20`) and **`3.4×–4.9×` higher P@10/P@20** (`15.5% / 16.0%`) in **`5.4 ms`**, while also beating `influence` zero-shot on `CLT-262k` joint pruning!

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

![Joint circuit pruning faithfulness curves](/home/mridulag/cs224w-final-project/artifacts/gnn-faithfulness/faithfulness_curves.png)
*Figure 7. Real joint circuit pruning in Gemma-3-1B (FP32, 714 test prompts) using our width-32 Directed GINE and Node MLP. Left: exact logit-gap faithfulness vs. kept circuit size k. Middle: retained margin ratio. Right: necessity (disruption from knocking out only the top-k nodes together).*

| Method (714 test prompts, exact faithfulness) | $k=0$ | $k=10$ | $k=20$ | $k=50$ | $k=100$ | $k=200$ | $k=500$ | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| True \|knockout\| (single-node oracle) | 0.470 | 0.507 | 0.564 | 0.645 | 0.723 | 0.813 | 0.941 | **0.892** |
| **Directed GINE (ours, width 32)** | 0.470 | 0.495 | 0.585 | **0.675** | **0.730** | **0.814** | **0.919** | **0.883** |
| Node MLP (no edges, width 32) | 0.470 | 0.482 | 0.568 | 0.649 | 0.712 | 0.807 | 0.918 | 0.879 |
| Influence (circuit-tracer) | 0.470 | **0.550** | **0.596** | 0.651 | 0.703 | 0.767 | 0.898 | 0.865 |
| \|Direct effect\| | 0.470 | 0.445 | 0.467 | 0.546 | 0.598 | 0.656 | 0.799 | 0.783 |
| Random | 0.470 | 0.472 | 0.475 | 0.480 | 0.492 | 0.507 | 0.606 | 0.648 |

- **Wins overall faithfulness AUC (`0.883` vs. `0.865` `influence`, closing 67% of the oracle gap)** and preserves the correct answer on **98.9%** of prompts at $k = 50$ (`DirGATv2` + blend pushes $k = 200$ margin MAE down further from `0.833` to **`0.760`** vs. `1.103` for `influence`, $p < 10^{-23}$).
- **Unsigned $|\Delta_v|$ is essential:** Pruning by *signed* $+\Delta_v$ removes counterbalancing `−` inhibitors and causes the logit gap to explode to **`1.74×` clean at $k = 50$ and `3.24×` at $k = 500$**!
- **Qualitative proof on held-out IOI (`Figure 8`):** On `ioi_00995` (*"While Michael and Tom were working at the store, Tom gave a basket to"* $\to$ `"Michael"` vs. `"Tom"`), linear `influence` (`4/10` correct) wastes 5 picks on `"While"` and **completely misses the repeated subject `"Tom"` at position 11 ($S_2$)**! In 2 ms, our GNN (`7/10` correct, `94%` of top-10 $|\text{effect}|$) recovers the exact Wang et al. [12] IOI circuit — including the **same `"Tom"` feature (`L16 f4257`) flipping causal sign** from 1st `"Tom"` (`pos 4`, `-0.61`) to 2nd `"Tom"` (`pos 11`, `+0.36`, S-Inhibition!):

![Semantically labeled held-out IOI test circuit](/home/mridulag/cs224w-final-project/blog/figures/fig8_test_ioi_semantic.png)
*Figure 8. Held-out test IOI prompt (`ioi_00995`, "While Michael and Tom were working at the store, Tom gave a basket to" → "Michael" vs. "Tom", clean gap +4.59) with verified Gemma Scope 2 feature meanings. (a) True FP32 knockout top-10. (b) Linear `circuit-tracer` influence top-10 (4/10 correct; misses S₂ at pos 11 and output routers at pos 15). (c) Directed GINE top-10 (7/10 correct, 94% of top-10 |effect|), recovering IO detection, S₁ vs. S₂ polarity flip (`L16 f4257`), and output routing. (d) Gemma Scope 2 corpus examples.*

*(Downstream bonus: plugging our zero-shot `1B → 4B` `DirGINE` into automated *SHIFT* [14] gender-shortcut removal on `Bias-in-Bios` lifted worst-group accuracy on minority male nurses / female surgeons from **`60.0%` to `70.0%`**!)*

#### AQ3: How much computation does amortized graph learning save — and how does it scale?
We benchmarked sequential knockouts (`bs=1`), custom batched knockouts (`bs=250`), feature extraction, and GNN inference apples-to-apples on the **same `Tesla V100-PCIE-32GB` GPU (strict FP32)** across 25 stratified prompts (3–27 tokens):

![Wall-clock speed comparison](/home/mridulag/cs224w-final-project/artifacts/gnn-faithfulness/speed_comparison.png)
*Figure 9. Left: Time to score all 1,000 feature nodes of one prompt on a V100-32GB GPU (log scale). Right: Latency vs. prompt length — batched LLM knockouts grow 7.5× from 3 to 27 tokens, while GNN inference stays flat at 2–6 ms.*

| Scoring Method (all 1,000 nodes / prompt) | Device | Latency / prompt | Time for 1,000 prompts | Speedup vs. 1-by-1 | Speedup vs. batched (250) |
|---|---|---:|---:|---:|---:|
| One-by-one knockouts (`bs=1`, 1,000 passes) | V100-32GB | **43.83 s** | **12.2 hours** | 1× | 0.04× |
| Batched knockouts (`bs=250`, 4 passes) | V100-32GB | **1.64 s** | **27.3 min** | 27× | 1× |
| Directed GINE (`32 × 4`, forward only) | 4-thread CPU | 8.58 ms | 8.6 s | 5,111× | 191× |
| **Directed GINE (`512 × 4`, forward only)** | V100-32GB | **5.73 ms** | **5.7 s** | **7,649×** | **286×** |
| **Feature calc (`2.91 ms`) + GINE (`512 × 4`)** | CPU + V100 | **8.64 ms** | **8.6 s** | **5,073×** | **190×** |
| **Full end-to-end: `circuit-tracer` (`1.30 s`) + feat + GINE** | H100-80GB | **1.31 s** | **21.8 min** | **~34×** | **1.64×** |

Including graph feature calculation (`2.91 ms`), GNN scoring takes **`8.64 ms`** (`5,073×` faster than 1-by-1 knockouts, `190×` faster than `bs=250`). End-to-end including `circuit-tracer` (`1.30 s` on H100), `attribution + GNN` is **`~34×` faster** than sequential knockouts and **`1.64×` faster** than `bs=250` on short 1B prompts — and as **Figure 9 (right)** shows, LLM knockout cost grows linearly with sequence length and model size (on `Gemma-3-12B` FP32, `bs=256` OOMs an 80 GB H100 while `DirGINE` stays flat at **`5.4 ms`**, `700×` faster than 500 knockouts!).

#### AQ4: Where and why do single-node learned importance scores fail — and how can we fix them?
1. **The $k \le 10$ extreme-sparsity failure — and our Mask-Conditioned GNN fix:** Look back at **Figure 7 ($k = 10$)**: *every* single-node ranker (including our GNN, `DirGATv2`, pairwise conditional-knockout weighting [`+1.7%` P@10], and even the **1,000-pass single-node oracle**!) trails `influence` at $k = 10$ (`0.495–0.507` vs. `0.550`). Why? Single-node knockouts favor **late-layer final-token features** (median layer 16–17), which lose their upstream inputs when 990 nodes are wiped out at once! To test a true combinatorial fix on a strict **zero-entity-overlap split**, we sampled just **`M = 32` random multi-node coalition masks per prompt** (`56.5 ms/prompt`, `21.9×` cheaper than 1,000 single-node knockouts) and trained a **Mask-Conditioned `DirGINE`** $\hat{m}(G, z)$ taking candidate mask $z \in \{0, 1\}^{1000}$ as a node input. `Mask-DirGINE` achieves **`2.1×–3.3×` higher unseen-entity $R^2$ (`0.211`) than no-edge `Mask-MLP` (`0.102`) / `DeepSets` (`0.065`)**, and optimizing $z$ inside `Mask-DirGINE` (`102 ms`, `0` LLM passes) **eliminates the $k \le 20$ dip completely** (`0.538 / 0.591 / 0.630` faithfulness at $k = 5 / 10 / 20$ vs. `0.490 / 0.498 / 0.527` for `influence`)!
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
