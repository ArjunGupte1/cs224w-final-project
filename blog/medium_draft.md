# Learning to Prune Language Model Circuits with Graph Neural Networks

*By Arjun Gupte, Mridul Agarwal, and Sarthak Mangla as part of the Stanford CS224W course project.*

> **Dataset (public):** [mridulag/gemma3-1b-attribution-knockouts](https://huggingface.co/datasets/mridulag/gemma3-1b-attribution-knockouts) (5,252 attribution graphs, 4.7M+ FP32 knockout labels)
> **Code:** [ArjunGupte1/cs224w-final-project](https://github.com/ArjunGupte1/cs224w-final-project)
> **Reproducible Google Colab:** [Open in Google Colab](https://colab.research.google.com/gist/mridulagarwal03/d5712d04bd83f152504724c67668510d/cs224w_gnn_attribution_pruning.ipynb)

---

*Reading tip: Every new interpretability or graph-ML concept below has a short collapsible box you can expand for a 30-second plain-English explanation (when porting to Medium, these become styled blockquote callouts).*

## 1. The Bottleneck in Opening the Black Box

Suppose you hand a language model like **Gemma-3-1B** the prompt:

> *"When John and Mary went to the store, John gave a drink to ___"*

The model confidently predicts **"Mary"** over **"John"**. Mechanistic interpretability seeks to reverse-engineer the model's internal computation as a **causal subgraph (circuit)** $$\mathcal{C} \subseteq \mathcal{G}$$ of its computational graph $$\mathcal{G}$$ [1, 5, 11]: specifically, a **minimal** subset of internal features and pathways that is **causally faithful** to the full model on a target behavior metric $$m(x)$$ — meaning ablating its complement $$\mathcal{G} \setminus \mathcal{C}$$ preserves $$m(x)$$ (**sufficiency**), while ablating components inside $$\mathcal{C}$$ disrupts it (**necessity**).

Recent circuit-tracing tools [1, 2] replace each MLP block with a sparse **transcoder** whose features correspond to human-readable concepts (like *"duplicate name"* or *"plural subject"*), and trace an **attribution graph** for the prompt. Each node is an active feature at a specific `(layer, token position)`, and each directed edge estimates how strongly one feature drives another, all the way to the output logits.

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

Even for a short 15-word sentence, thousands of transcoder features fire across the model (typically **4,000–27,000 active features** in Gemma-3-1B). `circuit-tracer` first heuristically narrows this full graph to a tractable candidate subgraph—in our dataset, the **1,000 highest-influence feature nodes** and hundreds of thousands of dense attribution edges. To obtain a compact, human-interpretable **circuit**, researchers must prune that ~1,000-node candidate graph much further, down to the ~10–100 nodes that actually drive the answer.

<details>
<summary><strong>Why does pruning a 1,000-node graph down to ~15–50 nodes matter in practice?</strong></summary>

Think of debugging a 100,000-line codebase: a trace saying *"1,000 functions ran during this request"* cannot be read or edited by a human. Isolating the **15–50 truly causal features** unlocks concrete real-world interventions that fail on an unpruned 1,000-node hairball:
1. **Surgical de-biasing without retraining (*SHIFT*, Marks et al. [14]):** By pruning a profession classifier's attribution graph to ~20–40 features, researchers spotted and ablated just the handful of gender-pronoun shortcut features — removing gender bias without collecting balanced labels or hurting task accuracy.
2. **Auditing hidden reasoning & unfaithful Chain-of-Thought (Ameisen et al. [1]):** When an LLM rationalizes a hinted wrong answer, output text looks benign; pruning the internal graph to ~30 readable nodes exposes `[user-hint feature] → [target answer] → [backward rationalization]` instead of genuine math reasoning.
3. **Diagnosing hallucinations & jailbreaks:** Compact circuits reveal whether a factual error came from a missing entity detector vs. an over-active high-frequency prior, and which refusal features a jailbreak bypassed.
4. **Targeted model steering without collateral damage:** Clamping 500 noisy features (including generic `<bos>` / `"The"` features!) wrecks fluency; steering only the 10–30 causal bottleneck features flips behavior cleanly.

</details>

Standard pruning ranks nodes using **linear attribution scores** (such as `circuit-tracer`'s multi-hop *influence* score [1]), which hold attention patterns and layer norms fixed. That approximation is fast, but it misses a core reality of neural networks: **features have nonlinear activation thresholds, backups, and cancellations** [3].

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
<summary><strong>What does "causally responsible" mean, and what is a knockout?</strong></summary>

A feature firing during a prompt only proves **correlation**, not causation. For example, on *"The capital of France is ___"*, a *"French cuisine"* feature might light up simply because `"France"` appeared in the prompt, even if it has nothing to do with predicting `"Paris"`. A **knockout (zero ablation)** is the causal test: reach into the running model, subtract that feature's output (`activation × decoder vector`) from the residual stream at its layer and token, let all later layers run normally, and check if the answer changes. If the answer barely moves, the feature was a bystander; if it collapses, the feature was causally responsible.

</details>

Testing all 1,000 candidate features via real knockouts takes **1,000 LLM forward passes per prompt** (~**44 seconds** sequentially on a V100 GPU). **Our key idea:** because a feature's knockout effect is governed by its **graph neighborhood**—parents pushing it past threshold, downstream paths to the output, and parallel backups or inhibitors—we can train a **Graph Neural Network (GNN)** once on measured FP32 knockouts and score any new attribution graph in **one millisecond-scale pass**.

**Headline results at a glance:**
- **Dataset:** We built and publicly released **5,252 FP32 attribution graphs** from Gemma-3-1B + Gemma Scope 2 transcoders, with **4.74 million** single-feature knockout labels across five task families plus an out-of-distribution FineWeb test set.
- **Ranking accuracy:** Inductive structural GNNs (`DirGINE 512 × 4` + JumpReLU cliffs and `DirGATv2 256 × 4`) reach **0.680–0.682 Spearman** and **63.1–64.7% Precision@10** (up from **0.549** and **36.0%** for `circuit-tracer` influence, winning on **99.4%** of test prompts and transferring **zero-shot to Gemma-3-4B & 12B**); adding transductive feature-ID embeddings reaches **0.719** (`0.732` ensemble) in-distribution.
- **Real joint circuit pruning:** Single-node GINE wins overall faithfulness AUC (**0.883** vs. **0.865** for influence, **98.9%** answer preservation at $k = 50$), and training a **Mask-Conditioned GINE** on 32 cheap multi-node masks per prompt eliminates the $k \le 20$ sparsity dip completely (`0.591` vs. `0.498` influence on unseen entities).
- **Speed:** Scoring all 1,000 nodes drops from **43.8 s** (1-by-1) or **1.64 s** (batched-250) to **5.7 ms** (`8.6 ms` including feature calculation) on a V100 GPU.

---

## 2. Building a Public, High-Precision Knockout Dataset

Before training a GNN, we needed ground-truth knockout labels at scale on a real language model. Prior graph-learning work on circuits [4] evaluated on small synthetic compiled transformers where ground-truth circuits are known by construction; no public knockout-labeled attribution-graph dataset existed for a real LLM.

### Model, Prompts, and Counterfactual Foils
We use **Gemma-3-1B** (`google/gemma-3-1b-pt`) paired with **Gemma Scope 2** per-layer transcoders (`width_16k_l0_small_affine`, 16,384 features per layer across all 26 layers) via `circuit-tracer`'s `nnsight` backend [2].

<details>
<summary><strong>Why measure a "logit gap" with a counterfactual foil instead of raw probability?</strong></summary>

Raw probabilities can hide competing effects because softmax squashes everything into `[0, 1]`. Measuring `logit(correct) - logit(foil)` directly tracks why the model chose `"Mary"` over `"John"` (or `"is"` over `"are"`). Pairing each prompt with a minimally edited **counterfactual prompt** (e.g., *"The manager that the guards praised"* → `"is"` vs. *"The managers that the guards praised"* → `"are"`) isolates the exact decision of interest rather than generic formatting features like *"a noun comes next"*.

</details>

For each prompt $x$, we define the model's preference as the **logit gap** between the correct next token $a$ and a **counterfactual foil** $f$, which is the correct answer to a minimally changed *counterfactual prompt* (following the MIB benchmark [5]):

$$m(x) = z_a(x) - z_f(x)$$

How $f$ is chosen spans three standard interpretability regimes across our benchmark. On **SVA** and **IOI** (3,000 graphs), $f$ is the exact canonical binary contrast from the circuit literature (`is` vs. `are`, indirect object vs. repeated subject [12, 13]), while our 500 **FineWeb** test prompts use `circuit-tracer`'s native **foil-free demeaned logit** $z_a(x) - \frac{1}{|V|}\sum_w z_w(x)$ [1]. On **Facts**, **Antonyms**, and **Multi-hop**, where a random same-relation foil yields ~15-logit margins insensitive to single-feature ablations, we select the highest-logit valid same-relation competitor (*confusable foil*, e.g., *Riga* vs. *Vilnius*); because clean-logit selection can occasionally favor near-synonyms on antonyms or frequent hub cities on multi-hop, evaluating SVA/IOI and foil-free FineWeb separately serves as an important check. Every task prompt passes three strict filters: (i) answer and foil are distinct single tokens, (ii) clean margin $m(x) \ge 1.0$, and (iii) the model flips to prefer the foil by $\ge 1.0$ logit on the counterfactual prompt.

| Prompt Family | Screened Graphs | Example Prompt | Answer vs. Foil | Clean Gap $m$ (med.) | Influence $\rho$ (med.) |
|---|---:|---|---|---:|---:|
| **Subject–verb agreement (SVA)** | 1,500 | *"The manager that the guards praised"* | `is` vs. `are` | 4.65 | 0.55 |
| **Indirect object ID (IOI)** | 1,500 | *"When John and Mary went to the store, John gave a drink to"* | `Mary` vs. `John` | 5.70 | 0.49 |
| **Single-hop facts** | 1,000 | *"The capital city of Syria is"* | `Damascus` vs. `Beirut` | 5.47 | 0.60 |
| **Antonyms (3-shot)** | 500 | *"never -> always ... dangerous ->"* | `safe` vs. `less` | 6.49 | 0.58 |
| **Multi-hop geography** | 252 | *"Louisville is in the state whose capital is"* | `Frankfort` vs. `Columbus` | 3.06 | 0.62 |
| **FineWeb (OOD test only)** | 500 | Natural web prefix (10–24 tokens) | true next token vs. mean logit | 27.13 | 0.50 |

We split the five task families **70 / 15 / 15 by prompt** (3,326 train, 712 validation, 714 test), keeping all ~1,000 nodes of any graph in the same split. The 500 **FineWeb** graphs are never seen during training and serve as an out-of-distribution test on natural web text.

### Measuring Knockout Labels in Strict Float32
For each of the 1,000 highest-influence feature nodes $v = (\text{layer } l, \text{position } p, \text{feature } i)$ with clean activation $a_v$, we knock it out by subtracting $a_v \cdot W_{\text{dec}}[l, i]$ from the MLP output at $(l, p)$ in the real model, letting all downstream layers and attention recompute normally, and measuring:

$$\Delta_v = \frac{m(x) - m_{-v}(x)}{m(x)}$$

<details>
<summary><strong>Quick refresher: FP32 vs. BF16 precision</strong></summary>

Modern LLMs are often run in **BF16** (16-bit brain floating point) to save memory, which keeps only ~2–3 decimal digits of precision. When a logit is around `15.0`, the smallest representable step in BF16 is `0.125`. Since most single-feature knockouts shift a logit by `0.005–0.05`, BF16 rounds them all to `0` or `0.125` — destroying the ranking signal. **FP32** (32-bit float) gives ~7 decimal digits of precision, resolving shifts down to `1e-5`.

</details>

**Why FP32 precision is non-negotiable:** Most single-feature effects are only a few hundredths of a logit. In `bfloat16`, those small shifts quantize onto coarse steps (such as multiples of 0.125 logits) or collapse to zero. We run the entire model, transcoders, and knockouts in strict **FP32** (TF32 disabled). Across our dataset:
- **995 of 1,000** nodes per graph have distinct effect values (zero quantization collapse).
- On **470 prompts rerun in FP64**, FP32 vs. FP64 rank correlation is **$\ge 0.99999$**, with median difference $1.1 \times 10^{-5}$ logits against a median effect of $0.017$ logits.
- On **191 prompts cross-checked against `circuit-tracer`'s own `feature_intervention`**, our batched knockouts agree to within $2.6 \times 10^{-5}$ of the margin.

![Distribution of knockout labels across 4.7M nodes](/home/mridulag/cs224w-final-project/artifacts/gemma3-1b-counterfactual/label_distribution.png)
*Figure 2. Distribution of the 4.74 million knockout labels across the five task families. Left: log-compressed training target t = log(1 + 100|Δ|). Middle: |Δ| on a log scale by family (51% of effects are positive, 49% negative). Right: heavy tail — ~80% of nodes move the gap by less than 1%, while ~8 nodes per graph exceed 10%.*

Figure 2 reveals two crucial properties of the task:
1. **Extreme heavy tail:** 80% of nodes change the logit gap by less than 1%, while ~0.8% (~8 nodes per graph) move it by over 10%, and a rare few exceed 100% (flipping the answer alone). That makes circuit pruning a **needle-in-a-haystack ranking problem**, and explains why we compress our regression target to $t_v = \log(1 + 100\,|\Delta_v|)$.
2. **Linear attribution leaves huge room for improvement:** Across the five families, `circuit-tracer` influence achieves only **0.49–0.62 Spearman** with true knockouts and **36% Precision@10**.

### A Concrete Training Example: Unpruned vs. Semantically Labeled Pruned Circuit
To see what an attribution graph and its features *actually mean* inside Gemma-3-1B on an everyday factual prompt, **Figure 3** opens training example `facts_01065`: *"The currency of Japan is the"* (`answer = "yen"` vs. `foil = "dollar"`, clean logit gap $m = +6.33$). By querying each node's max-activating corpus snippets and unembedding readout from the Gemma Scope 2 feature index (**Figure 3d**), we can read off both why linear attribution fails and what circuit our GNN recovers:

- **Why the unpruned candidate graph (Figure 3a) is unreadable:** Even on this 6-word prompt, `circuit-tracer` retains **1,000 active feature nodes** and **~500,000 raw nonzero edges** (**15,790 edges** at $k = 16$); ~85% of those nodes move the logit gap by less than 1%.
- **Why linear `circuit-tracer` influence gets only `1/10` right (Figure 3b, `27%` of top-10 $|\text{effect}|$):** Its `#1` pick (`L17 f2236`, firing on *"dollar / exchange rate"*) has a large `-1.99` direct edge that is canceled downstream so its true knockout is `+0.22`; two more picks (`L5 f7866`, `L3 f4398` on `"Japan"`) are backed up downstream (true KO `0.00–0.04`, **Figure 1b**); and three picks are wasted on generic `"The"` / `<bos>` features (`L0–L4`). It completely misses both the `#1` and `#2` most important causal nodes!
- **The intuitive factual circuit recovered by our Directed GINE (Figure 3c, `6/10` true top-10, `80%` of top-10 $|\text{effect}|$):** ① a **`"Japan"` country router** (`L18 f2263`, firing on *"Yokohama"*, *"Hiroshi"*, KO `+0.86`), ② an **anti-`$` / US-dollar suppressor** (`L24 f825`, firing on *"99 cents"*, *"20 euros"*, KO `+0.51`), ③ the **`#1` currency-unit writer** (`L25 f3368`, firing on *"Indian Rupees"*, *"stronger dollar"*, KO `+2.05`), and ④ a **counterbalancing Japanese brake** (`L23 f544`, KO `-1.38`, **Figure 1c**).

![Concrete training example: unpruned vs. semantically labeled pruned attribution graph](/home/mridulag/cs224w-final-project/blog/figures/fig2_train_unpruned_vs_pruned.png)
*Figure 3. Inside one training graph (`facts_01065`, "The currency of Japan is the" → "yen" vs. "dollar", clean gap +6.33), with verified Gemma Scope 2 feature meanings. (a) Full 1,000-feature candidate graph (15,790 top-16 edges). (b) Top-10 by `circuit-tracer` influence (only 1/10 in true top-10!), fooled by downstream cancellation (`L17 f2236`), early `"Japan"` backups (`L5 f7866`), and `"The"` chains. (c) Top-10 predicted by our Directed GINE (6/10 true top-10, 80% of top-10 |effect|), isolating `"Japan"` routing + anti-dollar suppression + currency-unit writing. (d) Gemma Scope 2 corpus examples and logit readouts.*

---

## 3. Turning Attribution Graphs into PyTorch Geometric `Data`

If you are new to Graph ML, **PyTorch Geometric (PyG)** [6] represents each graph as a `Data` object holding three core tensors:
- `x` of shape `(num_nodes, num_node_features)`: one feature vector per node.
- `edge_index` of shape `(2, num_edges)`: pairs `[source_node, target_node]` defining directed edges.
- `edge_attr` of shape `(num_edges, num_edge_features)`: attributes attached to each edge.

Every prompt's attribution graph is a **different DAG** (~1,200–1,600 nodes: 1,000 feature nodes, error nodes, input-token nodes, and 1 output logit-gap node). We retain each node's **16 strongest incoming edges** (~15,600 edges per graph).

**Strict leakage discipline & how we construct every node and edge feature vector:** Every input comes exclusively from the attribution graph and static transcoder parameters—**never** from knockout forward passes. Heavy-tailed signed quantities are compressed via $\mathrm{symlog}(z) = \mathrm{sign}(z)\log(1 + |z|)$, depths/positions are normalized onto $[0, 1]$, and attribution magnitudes are paired with within-graph percentile ranks so a prompt with a large logit gap never distorts GNN activations.

Each node $v$ starts with a **17-dimensional `base` vector** $\mathbf{x}_v \in \mathbb{R}^{17}$, organized into five physical groups (expanded to **36 dimensions** in our full `v3` feature set):
1. **Node type (4 dims, one-hot):** `[is_feature, is_error, is_token, is_output]`, separating ablatable JumpReLU features from unmodeled MLP error residuals, token roots, and the target logit-gap sink.
2. **Transformer coordinates (3 dims):** normalized depth $l / L$, relative token position $p / (T - 1)$, and `is_last_position` $\mathbb{1}[p = T - 1]$ (final-token features write straight into the output residual stream without needing attention routing).
3. **Activation magnitude (1 dim):** $\log(1 + a_v)$ on feature nodes (`0` elsewhere), since knocking out $v$ physically subtracts $a_v \cdot W_{\text{dec}}[l, i]$.
4. **Linear attribution baselines (4 dims):** signed direct effect on the logit gap $\mathrm{symlog}(100 \cdot A_{\text{out}, v} / |m(x)|)$ + its percentile rank, and $\log_{10}(\text{influence}_v)$ + its percentile rank—handing the GNN linear attribution upfront so message passing focuses on **nonlinear residual corrections**.
5. **Local wiring & cancellation summaries (5 dims):** $\log(1 + \text{deg}_{\text{in}})$, $\log(1 + \text{deg}_{\text{out}})$, outgoing $|\text{weight}|$ sum, **net signed** incoming sum $\mathrm{symlog}(\sum_u A_{v,u})$, and **unsigned** incoming sum $\mathrm{symlog}(\sum_u |A_{v,u}|)$. Comparing net signed vs. unsigned input immediately exposes **destructive cancellation** (e.g., `+2.0` and `−1.8` yield signed sum `+0.2` vs. unsigned sum `3.8`!).
6. **Extended structural (`v2`, +16 dims) & JumpReLU cliff margins (`thr`, +3 dims):** For our strongest models (Section 5.4), we append a DAG-propagated signed linear total-effect sweep $T_v$, within-layer activation z-scores/ranks, `(layer, pos)` peer counts, top-64 out-edge stats, error/token input fractions, and **exact JumpReLU threshold margins** pulled from Gemma Scope 2's `.safetensors` (`log(1 + θ_v)`, `log(1 + (a_v − θ_v))`, and `log(a_v / θ_v)`).

Each directed edge $u \to v$ carries a **2D `base` vector** $\mathbf{e}_{uv} = [\mathrm{symlog}(w_{uv}),\; w_{uv} / \sum_{u'} |w_{u'v}|]$ (signed weight + signed share of target $v$'s total input), expanded in `v3` with `(layer_delta, pos_delta)`, source-output share, and **exact parent$\to$child JumpReLU cliff-flip indicators** ($\mathrm{symlog}(w_{uv} / (a_v - \theta_v))$ and $\mathbb{1}[a_v - w_{uv} \le \theta_v]$). In our inductive models, we deliberately omit transcoder feature IDs and token IDs so the GNN learns **transferable structural rules**.

```python
import torch
from torch_geometric.data import Data

def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())

def attribution_graph_to_pyg(d: dict, k: int = 16) -> Data:
    """Convert one saved attribution-graph dict into a PyG Data object."""
    nF, N, T, L = len(d["effect"]), int(d["n_nodes"]), int(d["n_pos"]), int(d["n_layers"])
    m = float(d["m"])

    # 1. Keep the k strongest incoming edges per feature node and the output node
    rows = d["edge_rows"].long()                      # target node indices
    src = d["edge_src"][:, :k].long()                 # top-k source indices
    w = d["edge_w"][:, :k].float()                    # signed attribution weights
    dst = rows[:, None].expand_as(src)
    keep = w != 0
    src, dst, w = src[keep], dst[keep], w[keep]

    # Edge features: [symlog(weight), signed share of target's total |input|]
    in_abs = torch.zeros(N)
    in_abs[rows] = d["in_abs_sum"].float()
    share = w / in_abs[dst].clamp_min(1e-12)
    edge_attr = torch.stack([symlog(w), share], dim=1)

    # 2. Build 17 structural + attribution node features (abbreviated for clarity)
    x = build_node_features(d, src, dst, w, in_abs, m)  # shape: (N, 17)

    # 3. Labels live only on the nF feature nodes (error/token/output stay as context)
    delta = torch.zeros(N)
    delta[:nF] = d["delta"].float()
    label_mask = torch.zeros(N, dtype=torch.bool)
    label_mask[:nF] = True

    return Data(
        x=x,
        edge_index=torch.stack([src, dst], dim=0),    # directed: src -> dst
        edge_attr=edge_attr,
        delta=delta,
        target=torch.log1p(100.0 * delta.abs()),      # log-compressed % of gap
        label_mask=label_mask,
        num_nodes=N,
    )
```

Notice how error nodes, token nodes, and the output node remain in the graph (`label_mask = False`): they never enter the loss, but they pass crucial context messages to the feature nodes.

---

## 4. Model Design: Directed, Edge-Aware GINE

### Why Standard Message Passing Is Not Enough
<details>
<summary><strong>New to Graph Neural Networks? Click for a 30-second intuition on Message Passing</strong></summary>

Think of a **Graph Neural Network (GNN)** as a structured game of telephone played over a graph. Every node starts with a feature vector describing itself (layer, activation, attribution score, degree). In each layer of the GNN, every node:
1. **Collects messages** from its direct neighbors along connected edges (incorporating each edge's signed weight).
2. **Aggregates** those messages (for example, by summing or averaging them).
3. **Updates** its own vector using a small MLP.

After **4 layers**, every node's vector summarizes information from a 4-hop neighborhood around it — letting it "see" whether a downstream node is near a threshold or whether a parallel path backs it up. Because the same update weights apply to every node, one trained GNN works on brand-new graphs of any size.

</details>

In a standard GNN, every node $v$ maintains a hidden vector $h_v \in \mathbb{R}^d$ and repeatedly updates it by aggregating messages from its neighbors. Three domain properties of attribution graphs dictated our exact architecture:

1. **Sum aggregation with edge features (GINE [7, 8]):** Mean-pooling loses track of how many parents feed a node, which matters when deciding if a feature is barely above its threshold. **GIN** [7] uses *sum* aggregation for maximal expressivity; **GINE** [8] injects each edge's signed weight vector $e_{uv}$ into the message via $\phi(h_u, e_{uv}) = \mathrm{ReLU}(h_u + W e_{uv})$.
2. **Separate upstream and downstream directions (Dir-GNN [9]):** An attribution graph is a **directed** DAG. Incoming edges ($u \to v$) tell node $v$ what pushes it over its threshold; outgoing edges ($v \to w$) tell node $v$ whether its signal reaches the output or gets cancelled downstream. Ignoring direction blurs cause and effect, while aggregating only incoming edges blinds every feature to the output.
3. **Residual connections + LayerNorm:** Stacking 4 message-passing layers lets each node integrate context up to 4 hops away in both directions without over-smoothing.

In each layer of our **Directed GINE (`DirGINE`)**, every node updates as:

$$h_v^{(l+1)} = \mathrm{LayerNorm}\!\left(h_v^{(l)} + \mathrm{MLP}\!\left((1 + \epsilon)\, h_v^{(l)} + \alpha \sum_{u \to v} \mathrm{ReLU}\!\big(h_u^{(l)} + W_{\text{in}} e_{uv}\big) + (1 - \alpha) \sum_{v \to w} \mathrm{ReLU}\!\big(h_w^{(l)} + W_{\text{out}} e_{vw}\big)\right)\right)$$

where $\alpha = \sigma(\text{mix}) \in (0, 1)$ is a learnable per-layer balance between upstream and downstream messages. After 4 layers, a single linear head outputs one importance score $s_v = w^\top h_v^{(4)}$ per node.

![Inside one Directed GINE layer](/home/mridulag/cs224w-final-project/blog/figures/fig3_dirgine_architecture.png)
*Figure 4. One Directed GINE layer. Node v combines its own representation with two separately parameterized edge-conditioned sums: upstream parents (u → v, weight α) and downstream children (v → w, weight 1 − α), followed by an MLP update, residual skip connection, and LayerNorm.*

Here is the exact PyTorch / PyG implementation from `gnn/model.py`, paired with our **Node MLP** control baseline (identical encoder, depth, residual blocks, and parameter budget, but zero message passing) so any gap isolates what the graph edges contribute:

```python
import torch
from torch import nn

def mlp_block(dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))

class DirGINELayer(nn.Module):
    """Directed, edge-aware GINE layer (Rossi et al., 2023)."""
    def __init__(self, dim: int, edge_dim: int):
        super().__init__()
        self.edge_in = nn.Linear(edge_dim, dim)    # projects incoming edge features
        self.edge_out = nn.Linear(edge_dim, dim)   # projects outgoing edge features
        self.update = mlp_block(dim)
        self.norm = nn.LayerNorm(dim)
        self.eps = nn.Parameter(torch.zeros(1))
        self.mix = nn.Parameter(torch.zeros(1))    # alpha = sigmoid(mix), starts at 0.5

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        src, dst = edge_index
        # Upstream messages (u -> v): arrive at v = dst
        msg_in = torch.relu(h[src] + self.edge_in(edge_attr))
        agg_in = torch.zeros_like(h).index_add_(0, dst, msg_in)

        # Downstream messages (v -> w): arrive back at v = src
        msg_out = torch.relu(h[dst] + self.edge_out(edge_attr))
        agg_out = torch.zeros_like(h).index_add_(0, src, msg_out)

        alpha = torch.sigmoid(self.mix)
        combined = (1.0 + self.eps) * h + alpha * agg_in + (1.0 - alpha) * agg_out
        return self.norm(h + self.update(combined))

class AttributionScorer(nn.Module):
    """Encoder -> 4 x (DirGINELayer | NodeLayer) -> Linear head."""
    def __init__(self, in_dim: int, edge_dim: int, dim: int = 256, layers: int = 4, use_graph: bool = True):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(in_dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.layers = nn.ModuleList(
            DirGINELayer(dim, edge_dim) if use_graph else NoGraphLayer(dim)
            for _ in range(layers)
        )
        self.head = nn.Linear(dim, 1)

    def forward(self, x, edge_index, edge_attr):
        h = self.encode(x)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        return self.head(h).squeeze(-1)
```

### Training Objective: Mixing Regression and Pairwise Ranking
Should the GNN predict the exact knockout size (regression) or just rank nodes in the right order (ranking)? Pure regression is dominated by the 80% of near-zero nodes; pure ranking ignores score calibration. We combine both in a normalized loss controlled by $\lambda \in [0, 1]$:

$$\mathcal{L} = (1 - \lambda)\,\frac{\mathrm{MSE}(s, t)}{\mathrm{Var}(t)} + \lambda\,\frac{\mathrm{RankNet}(s, t)}{\log 2}$$

Dividing by each term's constant-predictor value ensures both terms start near `1.0`. PyG's `DataLoader` automatically packs multiple graphs of different sizes into one disjoint batch graph (tracking graph boundaries with `batch.ptr`), making same-graph pairwise sampling completely vectorized:

```python
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

def ranknet_loss(scores, targets, batch, n_pairs: int = 4096):
    """Weighted pairwise logistic loss on random same-graph feature-node pairs."""
    nf = torch.zeros(batch.num_graphs, dtype=torch.long, device=scores.device)
    nf.index_add_(0, batch.batch, batch.label_mask.long())
    start = batch.ptr[:-1]                                # feature nodes occupy [start, start + nf)
    g = torch.arange(batch.num_graphs, device=scores.device).repeat_interleave(n_pairs)
    i = start[g] + (torch.rand(len(g), device=scores.device) * nf[g]).long()
    j = start[g] + (torch.rand(len(g), device=scores.device) * nf[g]).long()
    diff = targets[i] - targets[j]
    w = diff.abs()                                        # down-weight tiny near-ties
    return (F.softplus(-(scores[i] - scores[j]) * torch.sign(diff)) * w).sum() / w.sum().clamp_min(1e-12)

# Training step inside epoch loop over PyG DataLoader
for batch in DataLoader(train_graphs, batch_size=8, shuffle=True):
    x_norm = (batch.x - x_mean) / x_std
    scores = model(x_norm, batch.edge_index, batch.edge_attr)
    mk = batch.label_mask
    l_reg = F.mse_loss(scores[mk], batch.target[mk]) / target_var
    l_rank = ranknet_loss(scores, batch.target, batch) / np.log(2)
    loss = (1.0 - lam) * l_reg + lam * l_rank
    optimizer.zero_grad(); loss.backward(); optimizer.step()
```

---

## 5. Experiments, Ablations, and Insights

We evaluate every model per test graph on its 1,000 feature nodes, then average across the **714 test prompts** (and separately on the **500 FineWeb OOD prompts**). Our metrics are **Spearman $\rho$** (overall ranking), **Precision@10 / @50** (top-of-list accuracy needed for pruning), **$R^2$** on the target $t_v$, and **real joint-pruning faithfulness** in Gemma-3-1B.

### 5.1 Loss-Weight Ablation: Why Combining Regression and Ranking Wins
Sweeping $\lambda \in \{0, 0.1, 0.25, 0.5, 0.75, 0.9, 1\}$ (width 32, 2 seeds, both Directed GINE and Node MLP) reveals a clean trade-off:

![Loss weight ablation](/home/mridulag/cs224w-final-project/artifacts/gnn-loss-ablation/loss_weight.png)
*Figure 5. Test metrics against ranking weight λ (mean ± spread over 2 seeds, width 32 × 4). Dashed lines show attribution baselines. Increasing λ steadily lifts Spearman, while P@10 peaks at λ = 0.75–0.9 and drops sharply at pure ranking (λ = 1).*

- **Pure ranking ($\lambda = 1$) hurts the top of the list:** Spearman rises monotonically to `0.639`, but **P@10 drops from `0.532` to `0.487`** and $R^2$ collapses to `-47`. Random pairs are mostly small-vs.-small comparisons, so pure ranking spends capacity on the long tail while letting the top-10 magnitudes drift.
- **Keeping a small regression anchor ($\lambda = 0.75\text{–}0.9$) gives the best pruning rankings**, while $\lambda = 0.5$ preserves calibrated effect sizes ($R^2 \approx 0.50$) at tiny ranking cost.
- **Clipping the heavy tail hurts:** In a separate ablation capping $t_v$ at its 99th percentile (`2.26`), P@10 dropped from `0.532` to `0.494` at $\lambda = 0$ (and `0.541` to `0.522` at $\lambda = 0.75$). Hard clipping tells the model that the largest nodes are all equally important, blurring the exact top-10 distinctions pruning needs. Our log compression is enough.

### 5.2 Scaling Up & Comparing Graph Architectures
<details>
<summary><strong>Quick cheat sheet: How do the GNN architectures in Figure 6 differ?</strong></summary>

All models share the exact same 4-layer residual skeleton; only the neighbor-aggregation step changes:
- **Node MLP (no edges):** ignores edges completely — tests how far per-node features alone can get.
- **GCN:** averages neighbor vectors weighted by node degree (undirected, ignores edge weights).
- **GraphSAGE:** averages neighbor vectors and combines them with the node's own vector (undirected, ignores edge weights).
- **GATv2:** uses learned **attention weights** to decide which neighbors matter most, conditioned on edge features.
- **Directed GINE (ours):** **sums** edge-conditioned neighbor messages separately for incoming (upstream) and outgoing (downstream) edges with a learned balance `α`.

</details>

Scaling from our CPU prototype (`32 × 4`, 8–30 epochs) to GPUs (`128 / 256 / 512 × 4 / 6 / 8` layers, 80 epochs, $\lambda = 0.9$) and comparing against standard PyG baselines (**GraphSAGE, GATv2, GCN**) plus direction ablations inside GINE yielded strong gains and an illuminating architectural story:

![Architecture comparison and scaling trajectory](/home/mridulag/cs224w-final-project/blog/figures/fig5_arch_scaling.png)
*Figure 6. Left: In-distribution test Spearman (filled) vs. FineWeb OOD Spearman (ring) across architectures at 256 × 4 layers, 80 epochs. Right: Scaling width and epochs lifts both Spearman and P@10 while preserving the GNN's margin over the no-edges Node MLP.*

| Model | Test Spearman | P@10 | P@50 | FineWeb OOD |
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

**Four honest takeaways from this sweep:**
1. **Substantial gain over attribution:** Directed GINE (`512 × 4`) jumps **+0.128 Spearman** and **+0.263 P@10** over `circuit-tracer` influence, beating influence on **99.4%** of test prompts.
2. **Why the Node MLP is strong (`0.655`) — and proof that message passing does the heavy lifting (`+0.126` Spearman when truly graph-blind!):** Our 17-feature Node MLP is *not* graph-blind: its inputs deliberately include **precomputed multi-hop and 1-hop graph summaries** (`log_influence`, `direct_symlog`, `in_degree`, `out_degree`, and `in_sum` vs. `in_abs_sum`, akin to SIGN precomputation). When we strip those precomputed graph summaries out and give both models **only intrinsic node features** (`node_type`, `layer`, `position`, `is_last_position`, `log_activation`), the **Node MLP drops to `0.518` Spearman (`30.5%` P@10)**, whereas 4-layer **Directed GINE climbs to `0.644` Spearman (`56.2%` P@10, `+25.7 pts`) — winning on 100.0% of test prompts (`714 / 714`)**! Even on top of all 17 precomputed features, message passing still adds **+0.022 Spearman** and **+0.027 P@10** (winning on **95.5%** of test prompts, matching Tan et al. [4]'s `+0.020` gap).
3. **Depth 4 is optimal; generalization is the bottleneck:** Width 256–512 at 4 layers is the sweet spot; 6–8 layers do not help, and `512 × 8` degrades (`0.653`). Training Spearman keeps rising to `0.73` while validation plateaus near `0.68`.
4. **Standard GNNs match Directed GINE:** At `256 × 4`, undirected **GraphSAGE (`0.678`)** and **GATv2 (`0.675`, best on FineWeb at `0.575`)** match Directed GINE (`0.674`). Inside GINE, having *both* directions (`0.674`) beats incoming-only (`0.665`) and outgoing-only (`0.656`, barely above MLP), confirming that bidirectional context is key.

### 5.3 Generalization Across Prompt Families & Out-of-Distribution Text
- **One pooled model beats per-family specialists:** Training separate GNNs on each family (30 epochs, width 32) matched the pooled model on the two large families (SVA, IOI) and slightly hurt the three smaller families (facts, antonyms, multi-hop). Sharing structural knowledge across tasks helps.
- **Leave-one-family-out transfer:** Holding an entire family out of training and validation drops Directed GINE (`256 × 4`) from `0.674` to **0.606** average Spearman — still clearly ahead of influence (**0.567**). Facts (~`0.65`), multi-hop (~`0.64`), and antonyms (~`0.63`) transfer smoothly, while IOI (~`0.54`) and SVA (~`0.57`) rely more on task-specific multi-token routing.
- **FineWeb OOD plateau:** All GNNs beat influence on natural web text (`0.568–0.575` vs. `0.497`), though scaling from width 32 (`0.577`) to width 512 (`0.569`) did not improve FineWeb further — extra capacity mostly fits the five template families.

### 5.4 Pushing Further: Directed Attention, GraphGPS, and Inductive Structure vs. Feature-ID Memorization
Finally, we explored richer graph-transformer layers, JumpReLU cliff features, and a classic CS224W question: **what happens if we let the GNN memorize feature identities (`(layer, feature_id)` embeddings) instead of relying purely on graph structure?**

| Model Variant | Mode | Test Spearman | P@10 | FineWeb OOD | Zero-Shot `4B` / `12B` Transfer |
|---|---|---:|---:|---:|---|
| `DirGINE (512 × 4)` + JumpReLU cliffs | Inductive | 0.680 ± 0.000 | 0.631 | 0.576 | **Yes** (`+0.417` vs. `−0.001` on `12B`!) |
| **`DirGATv2 (256 × 4)` + v2 features** | Inductive | **0.682 ± 0.001** | **0.647** | **0.586** | **Yes** (ID-free) |
| `GraphGPS` (`DirGINE` + global attention) | Inductive | 0.675 | 0.630 | 0.581 | Yes (`3×` training cost) |
| `Node MLP (512)` + `64-d` Feature-ID | Transductive | 0.713 ± 0.000 | 0.639 | 0.542 (−0.04) | No (`1B`-specific IDs) |
| **`DirGATv2` + v2 + `64-d` Feature-ID** | Transductive | **0.719 ± 0.001** | 0.642 | 0.549 (−0.04) | No (`1B`-specific IDs) |
| **Rank-Blend: 3 ID + 3 non-ID `DirGATv2`** | Hybrid (`1B`) | **0.724** | **0.664** | **0.591** | Partial |

Four crisp Graph-ML lessons emerge:
1. **Local directed attention (`DirGATv2`) + JumpReLU cliff features push inductive P@10 to `63.1%–64.7%`:** Extracting each feature's exact JumpReLU threshold margin $a_v - \theta_v$ reveals that **7.2% of kept feature$\to$feature edges alone exceed their child's entire threshold margin** (flipping the child off on ablation!), lifting `DirGINE` to `0.680` Spearman / `63.1%` P@10 (`0.578` FineWeb at `256 × 4`), while `DirGATv2` with richer edge/rank features (`v2`) reaches `0.682` Spearman / `64.7%` P@10 and **`0.586` FineWeb**.
2. **`GraphGPS` global attention adds zero gain at `3×` cost:** Augmenting local `DirGINE` layers with all-pairs Transformer self-attention (`GraphGPS` [15]) matches `DirGATv2` (`0.675`) while costing `3×` more compute—confirming that **4-hop directed neighborhoods already capture the relevant causal context**.
3. **The Inductive vs. Transductive trade-off:** Adding a learned `64-d` lookup embedding per `(layer, feature_id)` jumps in-distribution test Spearman to **`0.719`** (**`0.732` / `67.0%` P@10** for an 8-model ensemble, since `99.4%` of test IDs appear in train), with `DirGATv2 + ID` still beating `Node MLP + ID` ($p = 2 \times 10^{-83}$). However, feature-ID embeddings **hurt FineWeb OOD (`0.586 → 0.549`)** and held-out families because they memorize prompt-template priors rather than transferable circuit physics. Blending 3 ID + 3 non-ID models gets both on Gemma-3-1B (`0.724` ID, `0.591` FineWeb).
4. **Why ID-free inductive GNNs shine — Zero-Shot Transfer to `Gemma-3-4B` & `12B` (`48` Layers!):** Because our inductive GNNs use normalized depth `layer / L` and zero model-specific IDs, we froze our `Gemma-3-1B` (`26`-layer) `DirGINE` and evaluated it **100% zero-shot** on **`Gemma-3-4B`** (`34` layers), **`Gemma-3-12B`** (`48` layers), and **`1B` Cross-Layer Transcoders (`CLT-262k`)**. On `48`-layer `Gemma-3-12B`, `circuit-tracer` influence **collapses completely to `-0.001` Spearman** (`4.5%` P@10) because row-normalized power iteration piles mass onto layers `0–5`, whereas our frozen `1B` `DirGINE` recovers **`+0.417` Spearman** (`thr20`) and **`3.4×–4.9×` higher P@10/P@20** (`15.5% / 16.0%`) in **`5.4 ms`** (`700×` faster than 500 knockouts)!

---

## 6. The Ultimate Test: Real Joint Circuit Pruning in Gemma-3-1B

High Spearman and P@10 on *single-node* knockouts are encouraging, but they do not guarantee that a pruned circuit works when **hundreds of nodes are removed simultaneously**. To test real circuit faithfulness, we ran a joint-pruning evaluation in Gemma-3-1B (strict FP32, full downstream recomputation of JumpReLU transcoder activations at every layer, matching `circuit-tracer`'s `feature_intervention`) across **all 714 test prompts + 200 FineWeb prompts**.

For every prompt, method, and budget $k \in \{0, 5, 10, 20, 50, 100, 200, 300, 500, 750\}$, we **keep only the top-$k$ predicted nodes** and zero-ablate the remaining $1{,}000 - k$ candidate features together in one batched forward pass:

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

<details>
<summary><strong>Quick guide to our evaluation metrics: Spearman, P@k, Sufficiency, and Necessity</strong></summary>

- **Spearman ρ (-1 to 1):** measures whether the *full ordering* of all 1,000 nodes matches the true knockout ranking (`1.0` = identical order, `0.0` = random).
- **Precision@10 (P@10):** out of the 10 truly most important nodes in a graph, what fraction landed in the model's top 10? (`0.62` means ~6.2 of the true top 10 were found.)
- **Sufficiency (keep top-k):** keep *only* the predicted top-k nodes and zero out the other `1,000 - k` together. A faithful circuit reproduces the full model's original logit gap (`exact faithfulness = 1.0`).
- **Necessity (drop top-k):** zero out *only* the predicted top-k nodes while keeping the rest. A higher disruption means those `k` nodes really were carrying the decision.

</details>

We measure **exact faithfulness** $1 - |m_{\text{clean}} - m_{\text{kept-}k}| / |m_{\text{clean}}|$ (which equals `1.0` when the pruned circuit reproduces the full model's exact logit gap, penalizing both drops and overshoots), **retained margin ratio** $m_{\text{kept-}k} / m_{\text{clean}}$, and **necessity** (disruption when knocking out *only* the top-$k$ nodes).

![Joint circuit pruning faithfulness curves](/home/mridulag/cs224w-final-project/artifacts/gnn-faithfulness/faithfulness_curves.png)
*Figure 7. Real joint circuit pruning in Gemma-3-1B (FP32, 714 test prompts) using our saved 30-epoch width-32 Directed GINE and Node MLP. Left: exact logit-gap faithfulness vs. kept circuit size k. Middle: retained margin ratio. Right: necessity (disruption from knocking out only the top-k nodes together).*

| Method (714 test prompts, exact faithfulness) | $k=0$ | $k=10$ | $k=20$ | $k=50$ | $k=100$ | $k=200$ | $k=500$ | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| True \|knockout\| (single-node oracle) | 0.470 | 0.507 | 0.564 | 0.645 | 0.723 | 0.813 | 0.941 | **0.892** |
| **Directed GINE (ours, width 32)** | 0.470 | 0.495 | 0.585 | **0.675** | **0.730** | **0.814** | **0.919** | **0.883** |
| Node MLP (no edges, width 32) | 0.470 | 0.482 | 0.568 | 0.649 | 0.712 | 0.807 | 0.918 | 0.879 |
| Influence (circuit-tracer) | 0.470 | **0.550** | **0.596** | 0.651 | 0.703 | 0.767 | 0.898 | 0.865 |
| \|Direct effect\| | 0.470 | 0.445 | 0.467 | 0.546 | 0.598 | 0.656 | 0.799 | 0.783 |
| Random | 0.470 | 0.472 | 0.475 | 0.480 | 0.492 | 0.507 | 0.606 | 0.648 |

**Our Directed GINE wins overall AUC (`0.883` vs. `0.865` for influence, closing 67% of the gap to the `0.892` oracle)**, beats every baseline across the practical pruning regime ($k = 50\text{–}500$), and preserves the model's correct answer ($m_{\text{kept-}k} > 0$) on **98.9%** of prompts at $k = 50$ (**99.9%** at $k = 100$). Even more remarkably, this evaluation uncovered **two sharp mechanistic insights**:

1. **Why Influence leads at extreme sparsity ($k \le 10$) — even over the single-node oracle!**
   Inspecting the top-10 picks on SVA explains the crossover immediately: single-node knockouts (and therefore our GNN) favor **late-layer, final-token features** (median layer **16–17**, ~65% at the last token), because those carry huge individual effects when the rest of the model is intact. `circuit-tracer` influence favors **early-layer upstream roots** (median layer **4**, 19% at the last token). When you wipe out 990 nodes and keep only 10, keeping 10 late-layer nodes starves them of upstream input, whereas keeping 10 early roots preserves downstream signal. As soon as $k \ge 50$, GINE captures both upstream and downstream pieces and beats Influence everywhere (especially on **IOI** and **SVA**).
2. **Why unsigned $|\Delta_v|$ is essential for faithful circuits:**
   We also tested a *signed* oracle that keeps helpful ($+\Delta_v$) nodes and removes inhibitory ($-\Delta_v$) nodes. Instead of recovering the clean model (`1.0×`), its retained margin explodes to **`1.74×` at $k = 50$ and `3.24×` at $k = 500$** (exact faithfulness `-1.24`). Real language-model circuits balance strong promoters against strong suppressors; unsigned $|\Delta_v|$ keeps both.
3. **Closing the $k \le 20$ gap with a Mask-Conditioned GNN Surrogate $\hat{m}(G, z)$:**
   Why did every single-node predictor—even the ground-truth single-node oracle!—lag at $k = 10$? Because circuit pruning is fundamentally a *combinatorial subset* problem, not an additive sum of isolated knockouts (pairwise conditional-knockout weighting gave `+1.7` pts P@10, confirming non-additivity). To test this directly on a strict **zero-entity-overlap split**, we sampled just **`M = 32` random multi-node coalition masks per prompt** (`56.5 ms/prompt` in one batched pass—**`21.9×` cheaper** than 1,000 single-node knockouts!) and trained a **Mask-Conditioned `DirGINE`** $\hat{m}(G, z)$ that takes a candidate binary mask $z \in \{0, 1\}^{1000}$ as an extra node input and predicts the resulting circuit output. On 4,800 unseen-entity masks, **`Mask-DirGINE` achieves `2.1×–3.3×` higher $R^2$ (`0.211`) than no-edge `Mask-MLP` (`0.102`) and `DeepSets` (`0.065`)**—because an edge-free model cannot tell whether a node's parents or backups are kept in $z$! Optimizing $z$ directly inside `Mask-DirGINE` (`102 ms`, **zero LLM passes**) **eliminates the early-layer starvation dip**, lifting unseen-entity faithfulness at $k = 5 / 10 / 20$ from `0.395 / 0.400 / 0.493` (single-node `DirGINE`) to **`0.538 / 0.591 / 0.630`**, decisively beating both `Influence` (`0.490 / 0.498 / 0.527`) and the `1,000`-pass single-node oracle (`0.406 / 0.416 / 0.467`)!

### Second Semantically Labeled Circuit (Held-Out Test Prompt): Textbook IOI Recovered in 2 ms
Just as **Figure 3** showed our GNN recovering `Japan + currency → yen` on a training prompt while linear attribution got only `1/10`, **Figure 8** inspects a held-out test prompt from Indirect Object Identification (`ioi_00995`: *"While Michael and Tom were working at the store, Tom gave a basket to"* → `"Michael"` vs. `"Tom"`, clean gap $m = +4.59$). In Wang et al.'s classic IOI mechanism [12], the model must detect that **`"Tom"` is repeated at token 11 ($S_2$)** so *S-Inhibition* suppresses `"Tom"` and *Name-Mover* features output `"Michael"` at `"to"`:
- **Why linear attribution's top-10 circuit is broken (Figure 8b, `4/10` correct, `44%` of top-10 $|\text{effect}|$):** Influence spends 5 of its 10 nodes on a generic sentence-start chain at `"While"` (`L0–L9`) plus redundant backups at `"Michael"` (`L16 f394` has direct edge `+0.78` but true knockout `0.00`!). Worse, it selects **zero nodes on the repeated subject `"Tom"` at position 11 ($S_2$)** and **zero nodes at the prediction token `"to"`** — completely missing the core duplicate-name mechanism!
- **Why our Directed GINE's top-10 circuit makes complete sense (Figure 8c & 8d, `7/10` correct, `94%` of top-10 $|\text{effect}|$):** In 2 ms, the GNN recovers every piece of the textbook IOI circuit: ① the `"Michael"` name detector at pos 2 (`L16 f6242`, KO `+0.48`), ② & ③ the **exact same `"Tom"` feature (`L16 f4257`) firing with opposite causal roles** at 1st `"Tom"` (`pos 4`, KO `-0.61`, promoting `"Tom"`) vs. 2nd `"Tom"` (`pos 11`, KO `+0.36`, triggering S-Inhibition against `"Tom"`!), and ④ the final-token Name-Mover / confidence-calibrating features at `"to"` (`L25 f3540`, `f11418`, `f434`).

![Semantically labeled held-out IOI test circuit](/home/mridulag/cs224w-final-project/blog/figures/fig8_test_ioi_semantic.png)
*Figure 8. Held-out test IOI prompt (`ioi_00995`, "While Michael and Tom were working at the store, Tom gave a basket to" → "Michael" vs. "Tom", clean gap +4.59) with verified Gemma Scope 2 feature meanings. (a) True FP32 knockout top-10. (b) Linear `circuit-tracer` influence top-10 (4/10 correct; misses both repeated subject S₂ at pos 11 and output routers at pos 15). (c) Directed GINE top-10 (7/10 correct, 94% of top-10 |effect|), recovering IO detection, S₁ vs. S₂ polarity flip (`L16 f4257`), and output routing. (d) Gemma Scope 2 corpus examples and unembedding readouts.*

---

## 7. How Much Compute Time Does the GNN Save?

To measure real wall-clock savings apples-to-apples, we benchmarked sequential one-by-one knockouts (`bs=1`), custom batched knockouts (`bs=128` and `bs=250`), and Directed GINE inference (`32 × 4` and `512 × 4`) on the **exact same GPU (`Tesla V100-PCIE-32GB`, strict FP32)** across 25 stratified test prompts (lengths 3–27 tokens).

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

**Honest end-to-end view:** At test time, you still run `circuit-tracer` once to build the attribution graph (~**1.30 s/prompt** on H100). End-to-end, `attribution + GNN` (**1.31 s**) is **~34× faster** than `attribution + one-by-one knockouts` (≥45.1 s), and **1.64× faster** than `attribution + heavily batched knockouts` on short prompts in a 1B model (2.15 s). Crucially, as Figure 9 (right) shows, **LLM knockout cost grows linearly with both prompt length and model size** (and `bs=250` cannot fit in VRAM on 12B–27B models), whereas **GNN inference stays flat at ~2–6 ms** because it depends only on the 1,000-node graph.

---

## 8. Limitations and What Comes Next

- **Off-graph dormant sleepers & frozen Q/K attention:** Even with exact JumpReLU cliff indicators (`0.680` Spearman), our GNN sees only the 1,000 candidate features traced under clean frozen attention. Modeling *dormant off-graph features* that wake up after upstream ablations and *dynamic Q/K attention shifts* is the primary frontier beyond `0.68`.
- **Scaling combinatorial mask surrogates:** Our `M = 32` `Mask-DirGINE` prototype already resolved the $k \le 20$ sparsity dip on unseen entities; scaling coalition training across diverse natural-text corpora and Cross-Layer Transcoders is a natural next step.
- **Downstream safety & alignment interventions:** Plugging millisecond GNN-pruned circuits directly into automated spurious-shortcut removal (like *SHIFT* [14], where our zero-shot `1B → 4B` `DirGINE` lifted `Bias-in-Bios` worst-group accuracy from `60%` to `70%`) opens the door to scalable, real-time circuit auditing.

We hope our public FP32 dataset ([mridulag/gemma3-1b-attribution-knockouts](https://huggingface.co/datasets/mridulag/gemma3-1b-attribution-knockouts)) and PyG pipeline give both the mechanistic interpretability and graph ML communities a concrete real-LLM benchmark for amortized circuit discovery.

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
