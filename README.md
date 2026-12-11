# Learning to Prune Language Model Circuits with Graph Neural Networks

**Stanford CS224W final project** by Arjun Gupte, Mridul Agarwal, and Sarthak Mangla.

When a language model answers a prompt, attribution tools such as `circuit-tracer` produce a graph of ~1,000
interpretable features linked by linear edge estimates. Ranking those features by linear attribution is fast but
often wrong, because real features interact through activation thresholds, backups, and cancellations. Measuring
true importance requires one model pass per knocked-out feature. We pay that cost once to build a public dataset
of real knockout effects for Gemma-3-1B, then train directed graph neural networks (`DirGINE`, `DirGAT`) that
predict every feature's knockout effect from the attribution graph in a single pass.

| Deliverable | Link |
|---|---|
| Blog post (source) | [`blog/medium_draft.md`](blog/medium_draft.md) |
| Google Colab (runs end-to-end) | [Open in Colab](https://colab.research.google.com/gist/mridulagarwal03/d5712d04bd83f152504724c67668510d/cs224w_gnn_attribution_pruning.ipynb) · source: [`blog/cs224w_gnn_attribution_pruning.ipynb`](blog/cs224w_gnn_attribution_pruning.ipynb) |
| Dataset (5,252 FP32 attribution graphs, 5.24M knockout labels) | [`mridulag/gemma3-1b-attribution-knockouts`](https://huggingface.co/datasets/mridulag/gemma3-1b-attribution-knockouts) |

## Where each part of the blog lives

| Blog section | Code | Results |
|---|---|---|
| 2.2 Dataset (Gemma-3-1B, FP32 knockouts, five task families + FineWeb) | `scripts/gemma3/`, `src/ag_pruning/` | `artifacts/dataset/`, [`docs/GEMMA3_COUNTERFACTUAL_DATASET.md`](docs/GEMMA3_COUNTERFACTUAL_DATASET.md) |
| 2.3 PyG graphs and node/edge features | `gnn/build_dataset.py` (17 base features), `gnn/dirgat/features.py` (signed paths), `gnn/dirgat/threshold_features.py` (JumpReLU margins) | — |
| 2.4 Models and loss | `gnn/model.py` (`DirGINE`, Node MLP), `gnn/dirgat/models.py` (`DirGAT`), `gnn/train.py`, `gnn/dirgat/train_dirgat.py` | `artifacts/dirgat/` (runs, checkpoint) |
| RQ1 Learned vs. linear attribution; loss weight λ | `gnn/train.py`, `gnn/run_ablation.sh`, `gnn/summarize_ablation.py` | `artifacts/rq1-loss-ablation/` |
| RQ2 Message passing vs. node features alone | `gnn/rq2_rq3_feature_ablation.py` | `artifacts/rq2-rq3-feature-ablation/` |
| RQ3 Architecture, edge direction and depth, extended features | `gnn/train.py`, `gnn/run_suite.sh`, `gnn/rq2_rq3_feature_ablation.py`, `gnn/dirgat/train_dirgat.py` | `artifacts/rq3-architectures/`, `artifacts/rq2-rq3-feature-ablation/`, `artifacts/dirgat/runs/` |
| AQ1 Generalization: unseen task families, FineWeb, 4B/12B models, cross-layer transcoders | `gnn/aq1_generalization.py`, `gnn/aq1_scale_transfer.py` | `artifacts/aq1-generalization/`, `artifacts/aq1-scale-transfer/` |
| AQ2 Joint circuit-pruning faithfulness | `gnn/dirgat/eval_dirgat_faithfulness.py`, `gnn/eval_faithfulness.py`, `gnn/aq2_shift_debias.py` | `artifacts/dirgat/faithfulness/`, `artifacts/aq2-aq3-faithfulness-speed/`, `artifacts/aq2-shift-debias/` |
| AQ3 Wall-clock speed (incl. feature calculation and end-to-end) | `gnn/bench_speed.py`, `gnn/dirgat/bench_latency.py` | `artifacts/aq2-aq3-faithfulness-speed/SPEED.md`, `artifacts/dirgat/latency.json` |
| AQ4 Failure modes; mask-conditioned GNN | `gnn/aq4_mask_surrogate.py` | `artifacts/aq4-mask-surrogate/` |
| All figures and tables | `blog/make_*.py` | `blog/figures/` |

## Reproduce

**Fastest path:** open the Colab above and run all cells. It downloads a stratified subset of the dataset and the
Gemma Scope 2 JumpReLU thresholds from Hugging Face, then trains and evaluates every model family in the blog.

**Locally** (Python 3.11+, PyTorch, PyTorch Geometric):

```bash
pip install torch torch_geometric huggingface_hub scipy matplotlib nbformat
huggingface-cli download mridulag/gemma3-1b-attribution-knockouts --repo-type dataset --local-dir data/hf

# Build PyG graphs and train the models (CPU works for small widths; GPU recommended)
python gnn/build_dataset.py --data data/hf/data --out data/graphs_k16.pt --k 16
python gnn/train.py --help                 # DirGINE / Node MLP / standard PyG baselines
python gnn/dirgat/train_dirgat.py --help   # DirGAT with signed-path features

# Regenerate every blog figure and table
export ATTRGNN_DATA_DIR=data/hf/data ATTRGNN_GRAPHS=data/graphs_k16.pt
for s in blog/make_*.py; do python "$s"; done
python blog/build_medium_html.py           # Medium-importable HTML of the blog
```

Scripts that run Gemma models directly (`gnn/aq1_scale_transfer.py`, `gnn/aq2_shift_debias.py`,
`gnn/aq4_mask_surrogate.py`, `gnn/dirgat/eval_dirgat_faithfulness.py`) need a CUDA GPU. All model computation is
strict FP32 (TF32 disabled).

Dataset generation (`scripts/`, `src/ag_pruning/`) has its own unit tests:

```bash
python -m unittest discover -s tests
```

See [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md) for the pinned `circuit-tracer` environment used to collect the
dataset.
