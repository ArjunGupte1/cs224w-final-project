#!/usr/bin/env python3
"""Generate the reproducible CS224W Google Colab notebook (blog/cs224w_gnn_attribution_pruning.ipynb)."""
from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "colab": {"provenance": [], "toc_visible": True},
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md(r'''
# Learning to Prune Language Model Circuits with Graph Neural Networks

**Authors:** Arjun Gupte, Mridul Agarwal, and Sarthak Mangla (Stanford CS224W)
**Public Dataset:** [`mridulag/gemma3-1b-attribution-knockouts`](https://huggingface.co/datasets/mridulag/gemma3-1b-attribution-knockouts) (5,252 FP32 attribution graphs, 5.24M node knockout labels)
**Repository:** [`ArjunGupte1/cs224w-final-project`](https://github.com/ArjunGupte1/cs224w-final-project)

---

### High-Level Summary & Task Overview

When a language model answers a prompt (e.g., *"When John and Mary went to the store, John gave a drink to ___"* $\to$ *"Mary"*), `circuit-tracer` + Gemma Scope 2 transcoders produce an **attribution graph** of ~1,000 active features connected by linear edge estimates. Linear attribution scores (`influence`, `|direct effect|`) are fast, but can misrank nodes because real features interact nonlinearly through **activation thresholds, backups, and cancellations**.

True causal importance is measured by **feature knockouts** (zeroing a feature in Gemma-3-1B and measuring the shift in the correct-vs.-counterfactual logit gap $m(x)$), which costs ~1,000 forward passes per prompt.

This notebook reproduces our complete **PyTorch Geometric (PyG)** pipeline matching the **Motivation → Methods → Research Questions (RQ1–RQ3) → Analysis Questions (AQ1–AQ4)** structure of our blog post:
1. **Load & inspect** FP32 knockout-labeled attribution graphs directly from our public Hugging Face dataset (`mridulag/gemma3-1b-attribution-knockouts`).
2. **Preprocess** each prompt's DAG into a PyG `Data` object — with the same **36-d node and 11-d edge feature vectors** as our best model in the blog: 17 base structural/attribution features, 16 signed-path and structural features, exact Gemma Scope 2 **JumpReLU threshold-margin features**, and **parent→child threshold-flip edge indicators** (`1[a_v - w_uv ≤ θ_v]`).
3. **Implement & compare (RQ1–RQ3):** our **Directed Edge-Aware `DirGAT`** & **Directed `GINE` (`DirGINE`)**, standard PyG baselines (`GraphSAGE`, `GAT`, `GCN`), an edge-free **Node MLP** control (with all features, and with intrinsic features only), and linear attribution baselines (`Influence`, `|Direct effect|`, `Random`).
4. **Train** with our normalized **MSE regression + RankNet pairwise ranking** objective (`L = (1 - λ) * MSE + λ * RankNet`), reproducing the loss-weight ablation (RQ1) and isolating message passing vs. node features (RQ2).
5. **Visualize & benchmark (AQ1–AQ3):** FineWeb OOD generalization, a qualitative top-10 circuit overlay, and **wall-clock latency (including feature extraction + GNN forward)** vs. sequential/batched knockouts.
6. **Optional GPU cell (AQ2 & AQ4):** Full dynamic FP32 **joint circuit-pruning faithfulness** evaluator in Gemma-3-1B.

> **Runtime tip:** Set `MODE = "quick"` (default) to run end-to-end on a stratified subset (240 prompts) in ~1–2 minutes on a free Colab GPU (or ~2 minutes on CPU). Switch to `MODE = "full"` with `DIM = 256`, `EPOCHS = 80` on a GPU to reproduce our full 5,252-graph numbers.
''')

md("## 1. Environment Setup & Configuration")

code(r'''
# Install PyTorch Geometric and Hugging Face Hub automatically if running in a fresh Google Colab runtime.
import importlib, subprocess, sys

for pkg in ("torch_geometric", "huggingface_hub", "scipy", "matplotlib"):
    if importlib.util.find_spec(pkg) is None:
        print(f"Installing {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import json
import os
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv, GCNConv, SAGEConv

# Project visual palette (matches the blog post figures)
NAVY, TEAL, ORANGE, GRAY = "#233b53", "#248788", "#c9653e", "#b9c2cb"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRAY,
    "text.color": NAVY, "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY,
})

# ---- Experiment configuration ----
CONFIG = {
    "mode": "quick",             # "quick" (240 stratified prompts, ~1-2 min) or "full" (all 5,252 prompts)
    "hf_repo": "mridulag/gemma3-1b-attribution-knockouts",
    "local_raw_dir": os.environ.get("ATTRGNN_RAW_DIR", ""),
    "download_dir": "/tmp/cs224w_attr_data",
    "per_family_quick": 40,      # 40 * 5 task families + 40 FineWeb OOD = 240 graphs in quick mode
    "k_edges": 16,               # strongest incoming edges kept per node
    "dim": 32,                   # hidden width (set 256 or 512 on GPU for scaled results)
    "layers": 4,                 # message-passing layers
    "epochs": 8,                 # epochs per model (set 30-80 on GPU)
    "batch_size": 4,
    "lr": 1e-3,
    "pairs_per_graph": 2048,     # same-graph pairs sampled per step for RankNet
    "seed": 0,
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])
random.seed(CONFIG["seed"])
print(f"PyTorch {torch.__version__} | Device: {DEVICE} | Mode: {CONFIG['mode']}")
''')

md(r'''
## 2. Downloading & Inspecting the Public FP32 Knockout Dataset

Each `.pt` file in [`mridulag/gemma3-1b-attribution-knockouts`](https://huggingface.co/datasets/mridulag/gemma3-1b-attribution-knockouts) stores one prompt's Gemma-3-1B attribution graph (`features`, `acts`, `edge_src`, `edge_w`, `logit_row`, `influence`, `direct`) alongside its **strict FP32 single-feature knockout labels** (`effect`, `delta = effect / m`, `dlogprob`).

The cell below uses a local cache if available; otherwise it downloads a stratified subset directly from Hugging Face (no authentication token required because the dataset is public).
''')

code(r'''
FAMILIES = ["sva", "ioi", "facts", "antonyms", "multihop", "fineweb"]


def fetch_dataset_files(cfg: dict) -> list[Path]:
    """Return a stratified list of local .pt prompt files, downloading from HF if needed."""
    local_dir = Path(cfg["local_raw_dir"])
    n_per = cfg["per_family_quick"] if cfg["mode"] == "quick" else 10_000

    # Fast path: use pre-downloaded local directory if present
    if local_dir.is_dir() and any(local_dir.glob("*.pt")):
        chosen = []
        for fam in FAMILIES:
            fam_files = sorted(local_dir.glob(f"{fam}_*.pt"))[:n_per]
            chosen.extend(fam_files)
        print(f"Using {len(chosen)} local .pt files from {local_dir}")
        return chosen

    # Otherwise download directly from the public Hugging Face dataset
    from huggingface_hub import HfApi

    out_dir = Path(cfg["download_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    all_remote = [f for f in HfApi().list_repo_files(cfg["hf_repo"], repo_type="dataset") if f.startswith("data/")]
    wanted = []
    for fam in FAMILIES:
        fam_remote = sorted(f for f in all_remote if Path(f).name.startswith(f"{fam}_"))[:n_per]
        wanted.extend(fam_remote)

    base_url = f"https://huggingface.co/datasets/{cfg['hf_repo']}/resolve/main/"

    def _download_one(rel_path: str) -> Path:
        dst = out_dir / Path(rel_path).name
        if dst.exists():
            return dst
        for attempt in range(5):
            try:
                data = urllib.request.urlopen(base_url + rel_path, timeout=60).read()
                dst.write_bytes(data)
                return dst
            except Exception:
                time.sleep(3 * (attempt + 1))
        raise RuntimeError(f"Failed to download {rel_path}")

    print(f"Downloading {len(wanted)} files from Hugging Face ({cfg['hf_repo']})...")
    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = list(pool.map(_download_one, wanted))
    print(f"Downloaded {len(paths)} files to {out_dir}")
    return sorted(paths)


raw_files = fetch_dataset_files(CONFIG)

# Inspect one example file to verify FP32 precision and schema
sample = torch.load(raw_files[0], map_location="cpu", weights_only=False)
rec = sample["record"]
print("\n--- Sample Prompt Inspection ---")
print(f"ID / Family      : {rec['id']} ({rec['family']})")
print(f"Prompt           : {rec['prompt']!r}")
print(f"Answer vs. Foil  : {rec['answer']!r} vs. {rec['foil']!r}  (clean margin m = {sample['m']:.3f} logits)")
print(f"Feature nodes    : {len(sample['effect'])}  | Total graph nodes: {sample['n_nodes']}")
print(f"Label dtype      : {sample['effect'].dtype}  | Distinct values: {sample['effect'].unique().numel()}/{len(sample['effect'])}")
assert sample["effect"].dtype == torch.float32, "Expected FP32 knockout labels"
''')

code(r'''
# Plot the heavy-tailed knockout label distribution across the loaded prompts
deltas_by_fam = {f: [] for f in FAMILIES}
for fp in raw_files:
    d = torch.load(fp, map_location="cpu", weights_only=False)
    deltas_by_fam[d["record"]["family"]].append(d["delta"].float().numpy())
deltas_by_fam = {f: np.concatenate(v) for f, v in deltas_by_fam.items() if v}

main5 = np.concatenate([deltas_by_fam[f] for f in FAMILIES[:5] if f in deltas_by_fam])
target_t = np.log1p(100.0 * np.abs(main5))

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3))
axes[0].hist(target_t, bins=np.linspace(0, 5.5, 50), color=TEAL, alpha=0.85)
for pct, ls in [(50, "-"), (90, "--"), (99, ":")]:
    val = np.percentile(target_t, pct)
    axes[0].axvline(val, color=ORANGE, ls=ls, lw=1.2, label=f"{pct}th pct: {val:.2f}")
axes[0].set_yscale("log")
axes[0].set(xlabel=r"Training target $t = \log(1 + 100|\Delta_v|)$", ylabel="Feature nodes (log scale)")
axes[0].set_title(f"Heavy-tailed target distribution ({len(main5):,} nodes)", loc="left", fontweight="bold")
axes[0].legend(frameon=False, fontsize=8)

xs = np.logspace(-5, 0.5, 160)
for fam, col in zip(FAMILIES, [NAVY, TEAL, ORANGE, "#8a6bb1", "#5b9f4a", GRAY]):
    if fam not in deltas_by_fam:
        continue
    a = np.sort(np.abs(deltas_by_fam[fam]))
    axes[1].plot(xs, 1.0 - np.searchsorted(a, xs, side="right") / len(a), color=col, lw=1.4,
                 ls="--" if fam == "fineweb" else "-", label=fam)
axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].set_ylim(1e-5, 1.2)
axes[1].set(xlabel=r"$|\Delta_v|$ (fraction of logit gap)", ylabel=r"Fraction of nodes with $|\Delta_v| > x$")
axes[1].set_title("Share of nodes above each effect size", loc="left", fontweight="bold")
axes[1].legend(frameon=False, fontsize=7.5)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e7ebee", lw=0.5)
fig.tight_layout()
plt.show()
''')

md(r'''
## 3. Methods (Part 1): PyTorch Geometric `Data` & JumpReLU Threshold Feature Construction

Each prompt's attribution DAG is converted into a PyG `Data` object with zero knockout leakage:
**36 leak-free node features (`x`) = 17 base + 16 signed-path/structural + 3 JumpReLU** — the same vector as our best model in the blog (Section 2.3):
- **17 base features:** `node_type`, `layer/L`, `position`, `is_last_position`, `log_activation`, `direct_symlog` + rank, `log_influence` + rank, degrees, and signed vs. unsigned input sums.
- **16 signed-path and structural node features:** a signed multi-hop total effect $T_v$ on the logit gap (unlike `influence`, it keeps signs, so cancelling paths sum to ~0) with its rank, sign and ratio to the direct effect; within-graph and within-layer activation ranks; how many other features fire at the same layer and token (possible backups); top-64 outgoing-edge statistics; and the share of each node's input that comes from error nodes, token nodes, or its single strongest parent.
- **3 exact JumpReLU threshold-margin features**, fetched via lightweight HTTP byte-range reads from Gemma Scope 2's `.safetensors` headers (`log_threshold`, `log_margin = log(1 + a_v - θ_v)`, and `log(a_v / θ_v)`).
- **11 directed edge features (`edge_attr`) = 2 base + 7 structural + 2 JumpReLU:** `symlog(w_uv)`, signed input share, sign, $\log|w_{uv}|$, the fraction of the child's activation this edge supplies, the fraction of the parent's output it carries, its rank among the child's inputs, layer and position gaps, `symlog(w_uv / (a_v - θ_v))`, and the **binary threshold-flip indicator** `1[a_v - w_uv ≤ θ_v]` (which fires on ~7.2% of kept feature edges).
- **Stratified 70 / 15 / 15 by-prompt split** across the five task families, plus **FineWeb** held out exclusively for out-of-distribution testing (`test_ood`).
''')

code(r'''
import struct

NODE_FEATURES = [
    "is_feature", "is_error", "is_token", "is_output",
    "layer", "position", "is_last_position", "log_activation",
    "direct_symlog", "direct_rank", "log_influence", "influence_rank",
    "log_in_degree", "in_sum_symlog", "in_abs_sum_symlog",
    "log_out_degree", "out_abs_sum_symlog",
    # 16 signed-path and structural features (gnn/dirgat/features.py)
    "lin_te_symlog", "lin_te_absrank", "lin_te_sign", "lin_te_direct_ratio",
    "act_z", "act_rank", "act_layer_rank", "direct_abs_z", "peers_same_site", "peers_same_layer",
    "out64_log_degree", "out64_abs_symlog", "out64_max_symlog", "in_frac_error", "in_frac_token", "in_top1_share",
    # 3 JumpReLU threshold features
    "log_threshold", "log_margin", "log_act_over_thr",
]
EDGE_FEATURES = [
    "symlog_w", "input_share",
    "sign", "log_abs_w", "w_over_target_act", "w_over_source_out", "slot", "layer_delta", "pos_delta",
    "w_over_margin", "flips_child",
]
INTRINSIC_COLS = list(range(8))  # Intrinsic node features only (RQ2 control): first 8 columns


def fetch_jumprelu_thresholds(cache_path: Path = Path("/tmp/gemma_scope2_1b_thresholds.pt")) -> torch.Tensor:
    """Fetch exact [26, 16384] JumpReLU threshold tensors (~1.7 MB total) via HTTP byte-range reads."""
    local_env = os.environ.get("ATTRGNN_THR_PT", "")
    if local_env and Path(local_env).exists():
        return torch.load(local_env, map_location="cpu", weights_only=False)["threshold"].float()
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)["threshold"].float()

    repo = "mwhanna/gemma-scope-2-1b-pt"
    sub = "transcoder_all/width_16k_l0_small_affine"

    def _one_layer(layer: int):
        url = f"https://huggingface.co/{repo}/resolve/main/{sub}/layer_{layer}.safetensors"
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"Range": "bytes=0-16383"})
                head = urllib.request.urlopen(req, timeout=20).read()
                hlen = struct.unpack("<Q", head[:8])[0]
                meta = json.loads(head[8 : 8 + hlen].decode("utf-8"))
                s, e = meta["activation_function.threshold"]["data_offsets"]
                base = 8 + hlen
                r2 = urllib.request.Request(url, headers={"Range": f"bytes={base+s}-{base+e-1}"})
                raw = urllib.request.urlopen(r2, timeout=20).read()
                return layer, torch.frombuffer(bytearray(raw), dtype=torch.float32).clone()
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = sorted(pool.map(_one_layer, range(26)), key=lambda x: x[0])
    thr = torch.stack([r[1] for r in rows])
    torch.save({"threshold": thr}, cache_path)
    return thr


THR_TABLE = fetch_jumprelu_thresholds()
print(f"Loaded JumpReLU thresholds: shape={tuple(THR_TABLE.shape)} (median θ = {THR_TABLE.median():.2f})")


def symlog(x: torch.Tensor) -> torch.Tensor:
    """Signed log transform: preserves sign while compressing heavy tails."""
    return torch.sign(x) * torch.log1p(x.abs())


def rank01(v: torch.Tensor) -> torch.Tensor:
    """Within-graph percentile rank in [0, 1]."""
    r = torch.empty_like(v)
    r[v.argsort()] = torch.linspace(0.0, 1.0, len(v))
    return r


def zscore(v: torch.Tensor) -> torch.Tensor:
    """Within-graph z-score."""
    return (v - v.mean()) / v.std().clamp_min(1e-6)


def linear_total_effect(d: dict, nF: int, N: int, m: float, n_iter: int = 40) -> torch.Tensor:
    """Signed effect of every node on the logit gap through all stored (top-64) edges, relative to |m|.

    A source u that supplies w_uw of feature w's activation a_w passes on (w_uw / a_w) of w's total effect T_w.
    Unlike circuit-tracer influence, signs are kept, so paths that cancel each other add up to ~0.
    The graph is a DAG over layers, so this fixed-point sweep converges in <= n_layers + 1 steps."""
    rows = d["edge_rows"].long()
    src = d["edge_src"].long()
    w = d["edge_w"].float()
    dst = rows[:, None].expand_as(src)
    keep = (w != 0) & (dst < nF)  # feature targets only; the output row is the direct term
    src, dst, w = src[keep], dst[keep], w[keep]
    pre = torch.zeros(N)
    pre[:nF] = d["acts"].float()
    ratio = w / pre[dst].clamp_min(1e-6)
    direct = d["logit_row"].float() / abs(m)
    direct[N - 1] = 0
    T = direct.clone()
    for _ in range(n_iter):
        T_new = direct.clone().index_add_(0, src, ratio * T[dst])
        if torch.allclose(T_new, T, rtol=1e-5, atol=1e-7):
            return T_new
        T = T_new
    return T


def attribution_graph_to_pyg(d: dict, k: int = 16) -> Data:
    """Convert one saved prompt dictionary into a PyG Data object (36 node features, 11 edge features)."""
    nF, N, T, L = len(d["effect"]), int(d["n_nodes"]), int(d["n_pos"]), int(d["n_layers"])
    n_err = L * T
    assert N == nF + n_err + T + 1, f"Unexpected node layout: {N} vs {nF}+{n_err}+{T}+1"
    m = float(d["m"])

    # ---- Directed edges: top-k incoming edges per node (matches gnn/build_dataset.py) ----
    rows = d["edge_rows"].long()
    src = d["edge_src"][:, :k].long()
    w = d["edge_w"][:, :k].float()
    dst = rows[:, None].expand_as(src)
    keep = w != 0
    slot = torch.arange(src.shape[1]).float()[None].expand_as(w)[keep]
    src, dst, w = src[keep], dst[keep], w[keep]

    lr_g = d["logit_row"].float()
    in_abs = torch.zeros(N)
    in_abs[rows] = d["in_abs_sum"].float()
    share = w / in_abs[dst].clamp_min(1e-12)

    feat_l = d["features"][:, 0].long()
    feat_i = d["features"][:, 2].long()
    acts = d["acts"].float().clamp_min(0)
    thrs = THR_TABLE[feat_l, feat_i]
    margin_thr = (acts - thrs).clamp_min(1e-6)

    e_over_m = torch.zeros_like(w)
    e_flips = torch.zeros_like(w)
    is_f_dst = dst < nF
    df = dst[is_f_dst]
    e_over_m[is_f_dst] = symlog(w[is_f_dst] / margin_thr[df].clamp_min(1e-3))
    e_flips[is_f_dst] = ((acts[df] - w[is_f_dst]) <= thrs[df]).float()
    # ---- 36 leak-free node features ----
    x = torch.zeros(N, len(NODE_FEATURES))
    col = {name: i for i, name in enumerate(NODE_FEATURES)}
    fe, er, tk, out = slice(0, nF), slice(nF, nF + n_err), slice(nF + n_err, nF + n_err + T), N - 1
    x[fe, col["is_feature"]] = 1.0
    x[er, col["is_error"]] = 1.0
    x[tk, col["is_token"]] = 1.0
    x[out, col["is_output"]] = 1.0

    layer, pos = torch.zeros(N), torch.zeros(N)
    layer[fe], pos[fe] = feat_l.float(), d["features"][:, 1].float()
    layer[er] = torch.arange(L).repeat_interleave(T).float()
    pos[er] = torch.arange(T).repeat(L).float()
    pos[tk] = torch.arange(T).float()
    layer[out], pos[out] = float(L), float(T - 1)

    x[:, col["layer"]] = layer / L
    x[:, col["position"]] = pos / max(T - 1, 1)
    x[:, col["is_last_position"]] = (pos == T - 1).float()
    x[fe, col["log_activation"]] = torch.log1p(acts)

    direct_rel = lr_g / abs(m)
    x[:, col["direct_symlog"]] = symlog(100.0 * direct_rel)
    x[out, col["direct_symlog"]] = 0.0
    x[fe, col["direct_rank"]] = rank01(d["direct"].float().abs())

    infl = d["influence"].float()
    x[fe, col["log_influence"]] = torch.log10(infl.clamp_min(1e-8)) / 8.0 + 1.0
    x[fe, col["influence_rank"]] = rank01(infl)

    in_deg = torch.zeros(N).index_add_(0, dst, torch.ones(len(dst)))
    out_deg = torch.zeros(N).index_add_(0, src, torch.ones(len(src)))
    out_abs = torch.zeros(N).index_add_(0, src, w.abs())
    in_sum = torch.zeros(N)
    in_sum[rows] = d["in_sum"].float()

    x[:, col["log_in_degree"]] = torch.log1p(in_deg)
    x[:, col["in_sum_symlog"]] = symlog(in_sum)
    x[:, col["in_abs_sum_symlog"]] = symlog(in_abs)
    x[:, col["log_out_degree"]] = torch.log1p(out_deg)
    x[:, col["out_abs_sum_symlog"]] = symlog(out_abs)

    # ---- 16 signed-path and structural node features ----
    te = linear_total_effect(d, nF, N, m)
    x[:, col["lin_te_symlog"]] = symlog(100.0 * te)
    x[fe, col["lin_te_absrank"]] = rank01(te[fe].abs())
    x[:, col["lin_te_sign"]] = torch.sign(te)
    x[fe, col["lin_te_direct_ratio"]] = symlog((te[fe] - direct_rel[fe]) / (direct_rel[fe].abs() + 1e-3))
    x[fe, col["act_z"]] = zscore(torch.log1p(acts))
    x[fe, col["act_rank"]] = rank01(acts)
    f_layer, f_pos = feat_l, d["features"][:, 1].long()
    for l in f_layer.unique():
        idx = (f_layer == l).nonzero().squeeze(1)
        if len(idx) > 1:
            x[idx, col["act_layer_rank"]] = rank01(acts[idx])
        x[idx, col["peers_same_layer"]] = float(np.log1p(len(idx)))
    _, inv, cnt = (f_layer * 10000 + f_pos).unique(return_inverse=True, return_counts=True)
    x[fe, col["peers_same_site"]] = torch.log1p(cnt[inv].float())
    x[fe, col["direct_abs_z"]] = zscore(torch.log1p(100.0 * d["direct"].float().abs() / abs(m)))
    src64, w64 = d["edge_src"].long(), d["edge_w"].float()            # all stored top-64 edges
    dst64 = rows[:, None].expand_as(src64)
    kp = w64 != 0
    s64, d64, ww = src64[kp], dst64[kp], w64[kp]
    out_abs64 = torch.zeros(N).index_add_(0, s64, ww.abs())
    x[:, col["out64_log_degree"]] = torch.log1p(torch.zeros(N).index_add_(0, s64, torch.ones(len(s64))))
    x[:, col["out64_abs_symlog"]] = symlog(out_abs64)
    x[:, col["out64_max_symlog"]] = symlog(torch.zeros(N).scatter_reduce_(0, s64, ww.abs(), reduce="amax"))
    is_err_src = (s64 >= nF) & (s64 < nF + n_err)
    is_tok_src = (s64 >= nF + n_err) & (s64 < N - 1)
    in_abs64 = torch.zeros(N).index_add_(0, d64, ww.abs()).clamp_min(1e-12)
    x[:, col["in_frac_error"]] = torch.zeros(N).index_add_(0, d64, ww.abs() * is_err_src) / in_abs64
    x[:, col["in_frac_token"]] = torch.zeros(N).index_add_(0, d64, ww.abs() * is_tok_src) / in_abs64
    x[rows, col["in_top1_share"]] = w64[:, 0].abs() / in_abs[rows].clamp_min(1e-12)

    # ---- 3 JumpReLU threshold node features ----
    x[fe, col["log_threshold"]] = torch.log1p(thrs.clamp_min(0))
    x[fe, col["log_margin"]] = torch.log1p(margin_thr)
    x[fe, col["log_act_over_thr"]] = torch.log(acts.clamp_min(1e-6) / thrs.clamp_min(1e-6))

    # ---- 11 edge features: base (2) + structural (7) + JumpReLU (2) ----
    lay_e, pos_e = layer.clone(), pos.clone()
    lay_e[tk] = -1                                                     # token nodes sit below layer 0
    pre_e = torch.ones(N)
    pre_e[fe] = acts.clamp_min(1e-6)
    pre_e[out] = abs(m)
    edge_attr = torch.stack([
        symlog(w), share,
        torch.sign(w), torch.log10(w.abs().clamp_min(1e-8)) / 4, symlog(w / pre_e[dst]),
        w / out_abs64[src].clamp_min(1e-12), slot / k,
        (lay_e[dst] - lay_e[src]) / L, (pos_e[dst] - pos_e[src]) / max(T - 1, 1),
        e_over_m, e_flips,
    ], dim=1)

    # ---- Knockout ground truth (only on feature nodes) ----
    delta = torch.zeros(N)
    delta[fe] = d["delta"].float()
    mask = torch.zeros(N, dtype=torch.bool)
    mask[fe] = True

    return Data(
        x=x,
        edge_index=torch.stack([src, dst], dim=0),
        edge_attr=edge_attr,
        delta=delta,
        target=torch.log1p(100.0 * delta.abs()),
        label_mask=mask,
        influence=torch.cat([infl, torch.zeros(N - nF)]),
        direct=torch.cat([d["direct"].float(), torch.zeros(N - nF)]),
        family=FAMILIES.index(d["record"]["family"]),
        pid=d["record"]["id"],
        num_nodes=N,
    )


# Convert all loaded prompt files into PyG Data objects and build a stratified 70/15/15 split
graphs = [attribution_graph_to_pyg(torch.load(fp, map_location="cpu", weights_only=False), k=CONFIG["k_edges"])
          for fp in raw_files]

rng = random.Random(CONFIG["seed"])
split = {}
for fam in FAMILIES:
    ids = sorted(g.pid for g in graphs if FAMILIES[g.family] == fam)
    rng.shuffle(ids)
    if fam == "fineweb":
        split.update({p: "test_ood" for p in ids})
    else:
        n_tr, n_va = int(0.70 * len(ids)), int(0.15 * len(ids))
        split.update({p: "train" for p in ids[:n_tr]})
        split.update({p: "val" for p in ids[n_tr:n_tr + n_va]})
        split.update({p: "test" for p in ids[n_tr + n_va:]})

sets = {s: [g for g in graphs if split[g.pid] == s] for s in ("train", "val", "test", "test_ood")}

# Compute feature standardization statistics strictly on the training split (zero test leakage)
x_train = torch.cat([g.x for g in sets["train"]], dim=0)
X_NORM = (x_train.mean(0), x_train.std(0).clamp_min(1e-6))
TARGET_VAR = float(torch.cat([g.target[g.label_mask] for g in sets["train"]]).var())

assert all(torch.isfinite(g.x).all() and torch.isfinite(g.edge_attr).all() for g in graphs)
print("Split sizes:", {k: len(v) for k, v in sets.items()})
print(f"Mean nodes/graph: {np.mean([g.num_nodes for g in graphs]):.0f} | "
      f"Mean edges/graph (k={CONFIG['k_edges']}): {np.mean([g.edge_index.shape[1] for g in graphs]):.0f}")
''')

md(r'''
## 4. Methods (Part 2): `DirGAT`, `DirGINE`, Standard PyG Baselines, and `Node MLP`

Every architecture shares the exact same skeleton (`Node Encoder -> L × (Message Layer + Residual + LayerNorm) -> Linear Head`) so comparisons isolate what message passing, edge features, and directionality contribute:
- **`DirGATLayer` (`model="dirgat"`):** Separate multi-head edge-conditioned `GATv2Conv` operators over incoming (`u -> v`) and outgoing (`v -> w`) edges mixed by $\alpha = \sigma(\text{mix})$.
- **`DirGINELayer` (`model="dirgine"`):** Separate edge-conditioned `GINE` sum-aggregation over incoming and outgoing edges (Rossi et al., 2023).
- **`PygBaselineLayer` (`"sage"`, `"gat"`, `"gcn"`):** Standard undirected PyG layers wrapped in the identical residual + LayerNorm block.
- **`NoGraphLayer` (`"mlp"`):** No-edges control baseline updating each node solely from its own feature vector.
''')

code(r'''
def mlp_block(dim: int) -> nn.Sequential:
    """Two-layer ReLU MLP used as the update block inside every GNN and MLP layer."""
    return nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))


class DirGINELayer(nn.Module):
    """Directed, edge-aware GINE layer aggregating upstream and downstream edges separately."""

    def __init__(self, dim: int, edge_dim: int):
        super().__init__()
        self.edge_in = nn.Linear(edge_dim, dim)
        self.edge_out = nn.Linear(edge_dim, dim)
        self.update = mlp_block(dim)
        self.norm = nn.LayerNorm(dim)
        self.eps = nn.Parameter(torch.zeros(1))
        self.mix = nn.Parameter(torch.zeros(1))  # alpha = sigmoid(mix), initialized at 0.5

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        # Upstream messages (u -> v) delivered to target v = dst
        msg_in = torch.relu(h[src] + self.edge_in(edge_attr))
        agg_in = torch.zeros_like(h).index_add_(0, dst, msg_in)

        # Downstream messages (v -> w) delivered back to source v = src
        msg_out = torch.relu(h[dst] + self.edge_out(edge_attr))
        agg_out = torch.zeros_like(h).index_add_(0, src, msg_out)

        alpha = torch.sigmoid(self.mix)
        agg = (1.0 + self.eps) * h + alpha * agg_in + (1.0 - alpha) * agg_out
        return self.norm(h + self.update(agg))


class PygBaselineLayer(nn.Module):
    """Standard PyG conv (SAGEConv, GATv2Conv, or GCNConv) on the undirected graph with residual + LayerNorm."""

    def __init__(self, kind: str, dim: int, edge_dim: int):
        super().__init__()
        self.kind = kind
        if kind == "sage":
            self.conv = SAGEConv(dim, dim)
        elif kind == "gat":
            self.conv = GATv2Conv(dim, dim // 4, heads=4, edge_dim=edge_dim)
        elif kind == "gcn":
            self.conv = GCNConv(dim, dim)
        else:
            raise ValueError(f"Unknown PyG layer kind: {kind}")
        self.update = mlp_block(dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        undir_ei = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        if self.kind == "gat":
            m = self.conv(h, undir_ei, torch.cat([edge_attr, edge_attr], dim=0))
        else:
            m = self.conv(h, undir_ei)
        return self.norm(h + self.update(torch.relu(m)))


class NoGraphLayer(nn.Module):
    """No-edges control layer: ignores edge_index and edge_attr completely."""

    def __init__(self, dim: int):
        super().__init__()
        self.update = mlp_block(dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, edge_index=None, edge_attr=None) -> torch.Tensor:
        return self.norm(h + self.update(h))


class DirGATLayer(nn.Module):
    """Directed, edge-aware GAT attention layer over incoming (u -> v) and outgoing (v -> w) edges."""

    def __init__(self, dim: int, edge_dim: int, heads: int = 4):
        super().__init__()
        mk = lambda: GATv2Conv(dim, dim // heads, heads=heads, edge_dim=edge_dim, add_self_loops=False)
        self.conv_in = mk()
        self.conv_out = mk()
        self.update = mlp_block(dim)
        self.norm = nn.LayerNorm(dim)
        self.mix = nn.Parameter(torch.zeros(1))

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        alpha = torch.sigmoid(self.mix)
        m = alpha * self.conv_in(h, edge_index, edge_attr) + (1.0 - alpha) * self.conv_out(h, edge_index.flip(0), edge_attr)
        return self.norm(h + self.update(h + m))


class AttributionScorer(nn.Module):
    """Unified node scorer: Encoder -> L message-passing (or MLP) layers -> Linear readout."""

    def __init__(self, in_dim: int, edge_dim: int, dim: int = 32, layers: int = 4, model: str = "dirgine"):
        super().__init__()
        self.model_name = model
        self.encode = nn.Sequential(nn.Linear(in_dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        if model == "dirgine":
            self.layers = nn.ModuleList(DirGINELayer(dim, edge_dim) for _ in range(layers))
        elif model == "dirgat":
            self.layers = nn.ModuleList(DirGATLayer(dim, edge_dim) for _ in range(layers))
        elif model == "mlp":
            self.layers = nn.ModuleList(NoGraphLayer(dim) for _ in range(layers))
        elif model in ("sage", "gat", "gcn"):
            self.layers = nn.ModuleList(PygBaselineLayer(model, dim, edge_dim) for _ in range(layers))
        else:
            raise ValueError(f"Unknown model: {model}")
        self.head = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = self.encode(x)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        return self.head(h).squeeze(-1)


EDGE_DIM = sets["train"][0].edge_attr.shape[1]
for name in ("dirgat", "dirgine", "sage", "gat", "gcn", "mlp"):
    m = AttributionScorer(len(NODE_FEATURES), EDGE_DIM, dim=CONFIG["dim"], layers=CONFIG["layers"], model=name)
    print(f"{name:10s} parameters: {sum(p.numel() for p in m.parameters()):,}")
''')

md(r'''
## 5. Combined Regression + Ranking Loss, Training Loop, and Evaluation

Each feature node $v$ gets a score $s_v$, trained against the log-compressed knockout effect $t_v = \log(1 + 100\,|\Delta_v|)$. The loss mixes **regression** and **pairwise ranking** with weight $\lambda$:

$$\text{Loss} = (1 - \lambda)\,\frac{\text{MSE}(s, t)}{\text{Var}(t)} \;+\; \lambda\,\frac{\text{RankNet}(s, t)}{\log 2}$$

- **MSE** is divided by the variance of $t$ on the training set, and **RankNet** by $\log 2$ (its value for a constant score), so both terms start near 1 and $\lambda$ mixes comparable quantities.
- **RankNet** compares random pairs of feature nodes from the same graph, and each pair is weighted by $|t_i - t_j|$, so pairs with a large difference in true effect count more.
- The epoch with the best **validation Spearman** is kept.
- For each graph we compute **Spearman $\rho$** (score vs. $|\Delta_v|$), **Precision@10** and **Precision@50** (overlap of the predicted and true top-$k$ nodes), and **$R^2$** of $s$ against $t$. We then average over graphs, separately for the in-distribution test split and the FineWeb out-of-distribution split.
''')

code(r'''
def _ranks(v: torch.Tensor) -> torch.Tensor:
    r = torch.empty_like(v)
    r[v.argsort()] = torch.arange(len(v), dtype=v.dtype, device=v.device)
    return r


def graph_metrics(score: torch.Tensor, delta: torch.Tensor, target: torch.Tensor) -> dict:
    """Compute Spearman rho, P@10, P@50, and target R^2 on one graph's feature nodes."""
    a = delta.abs()
    rs, ra = _ranks(score.double()), _ranks(a.double())
    rs, ra = rs - rs.mean(), ra - ra.mean()
    out = {"spearman": float((rs * ra).sum() / (rs.norm() * ra.norm()).clamp_min(1e-12))}
    for k in (10, 50):
        kk = min(k, len(a))
        out[f"p@{k}"] = len(set(score.topk(kk).indices.tolist()) & set(a.topk(kk).indices.tolist())) / kk
    out["r2"] = float(1.0 - ((score - target) ** 2).sum() / ((target - target.mean()) ** 2).sum().clamp_min(1e-12))
    return out


@torch.no_grad()
def evaluate_scorer(model, graph_list, norm, device, score_fn=None, cols=None) -> dict:
    """Evaluate a trained model (or baseline score_fn) across a list of PyG graphs."""
    if not graph_list:
        return {}
    if model is not None:
        model.eval()
    mean_x, std_x = norm[0].to(device), norm[1].to(device)
    rows = []
    for batch in DataLoader(graph_list, batch_size=8):
        batch = batch.to(device)
        if score_fn is not None:
            s = score_fn(batch)
        else:
            xn = (batch.x - mean_x) / std_x
            s = model(xn if cols is None else xn[:, cols], batch.edge_index, batch.edge_attr)
        for g in range(batch.num_graphs):
            sl = slice(int(batch.ptr[g]), int(batch.ptr[g + 1]))
            mk = batch.label_mask[sl]
            rows.append(graph_metrics(s[sl][mk].cpu(), batch.delta[sl][mk].cpu(), batch.target[sl][mk].cpu()))
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} | {"n": len(rows)}


def ranknet_loss(scores: torch.Tensor, targets: torch.Tensor, batch, n_pairs: int) -> torch.Tensor:
    """Vectorized RankNet pairwise logistic loss on random same-graph feature-node pairs."""
    dev = scores.device
    nf = torch.zeros(batch.num_graphs, dtype=torch.long, device=dev).index_add_(0, batch.batch, batch.label_mask.long())
    start = batch.ptr[:-1]
    g = torch.arange(batch.num_graphs, device=dev).repeat_interleave(n_pairs)
    i = start[g] + (torch.rand(len(g), device=dev) * nf[g]).long()
    j = start[g] + (torch.rand(len(g), device=dev) * nf[g]).long()
    diff = targets[i] - targets[j]
    w = diff.abs()
    return (F.softplus(-(scores[i] - scores[j]) * torch.sign(diff)) * w).sum() / w.sum().clamp_min(1e-12)


def train_model(model_name: str, lam: float, cfg: dict, sets: dict, norm, target_var: float, device, cols=None):
    """Train one AttributionScorer configuration and return (best_model, test_metrics, ood_metrics, history)."""
    torch.manual_seed(cfg["seed"])
    in_dim = len(NODE_FEATURES) if cols is None else len(cols)
    edge_dim = sets["train"][0].edge_attr.shape[1]
    model = AttributionScorer(in_dim, edge_dim, dim=cfg["dim"], layers=cfg["layers"], model=model_name).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    mean_x, std_x = norm[0].to(device), norm[1].to(device)

    best_val, best_state, history = -1.0, None, []
    for epoch in range(cfg["epochs"]):
        model.train()
        t0, tot_loss, steps = time.time(), 0.0, 0
        for batch in DataLoader(sets["train"], batch_size=cfg["batch_size"], shuffle=True):
            batch = batch.to(device)
            xn = (batch.x - mean_x) / std_x
            s = model(xn if cols is None else xn[:, cols], batch.edge_index, batch.edge_attr)
            mk = batch.label_mask
            l_reg = F.mse_loss(s[mk], batch.target[mk]) / target_var
            l_rank = ranknet_loss(s, batch.target, batch, cfg["pairs_per_graph"]) / np.log(2.0)
            loss = (1.0 - lam) * l_reg + lam * l_rank
            opt.zero_grad(); loss.backward(); opt.step()
            tot_loss += float(loss.detach()); steps += 1
        sched.step()
        val_m = evaluate_scorer(model, sets["val"], norm, device, cols=cols)
        history.append({"epoch": epoch, "loss": tot_loss / steps, "val_spearman": val_m["spearman"], "sec": time.time() - t0})
        if val_m["spearman"] > best_val:
            best_val = val_m["spearman"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_m = evaluate_scorer(model, sets["test"], norm, device, cols=cols)
    ood_m = evaluate_scorer(model, sets["test_ood"], norm, device, cols=cols)
    return model, test_m, ood_m, history
''')

md(r'''
## 6. Running Attribution Baselines, Loss-Weight Ablation (RQ1), Intrinsic Control (RQ2), and Architectures (RQ3)

Next we score the linear attribution baselines (`Random`, `|Direct effect|`, `Influence`), then train:
- **RQ2 (Intrinsic graph-blind control):** `Intrinsic MLP` vs. `Intrinsic DirGAT` using *only* the 8 intrinsic node features (`node_type`, `layer`, `position`, `is_last_position`, `log_activation`) — stripping out precomputed `influence`, `direct`, and degree summaries to isolate what message passing learns from the edges. (Our full-scale blog run uses `DirGINE` for this control; in this quick notebook we use `DirGAT`, our other directed GNN.)
- **RQ1 (Loss-weight sweep $\lambda$):** `DirGINE` across $\lambda \in \{0.0, 0.75, 1.0\}$ (pure regression vs. combined vs. pure ranking; see also `gnn/rq1/lambda_sweep.py` for our 7-point 3-seed Node MLP 256 sweep showing $R^2$ holds up to $\lambda = 0.75$ and P@10 drops sharply at $\lambda = 1.0$).
- **RQ3 (Architecture comparison):** `Node MLP` (all 36 features), **`DirGAT`**, **`DirGINE`**, and **`GraphSAGE`** ($\lambda = 0.75$).

> **Reading these numbers:** quick mode trains on only 140 graphs at width 32 for a few epochs, so differences of a few points between the learned models are within noise. The robust signals here are (1) every learned model beats linear `Influence` on Precision@10, and (2) on intrinsic features only, message passing (`Intrinsic DirGAT`) clearly beats the edge-free `Intrinsic MLP`. The blog's numbers come from full mode (all 5,252 graphs, larger models, multiple seeds).
''')

code(r'''
# 1. Non-learned attribution baselines
baseline_fns = {
    "Random": lambda b: torch.rand(b.num_nodes, device=b.x.device),
    "|Direct effect|": lambda b: b.direct.abs(),
    "Influence (circuit-tracer)": lambda b: b.influence,
}
results = {}
for label, fn in baseline_fns.items():
    results[label] = {
        "test": evaluate_scorer(None, sets["test"], X_NORM, DEVICE, score_fn=fn),
        "ood": evaluate_scorer(None, sets["test_ood"], X_NORM, DEVICE, score_fn=fn),
    }

# 2. Trained models (loss-weight sweep + architecture comparison)
runs_to_train = [
    ("Intrinsic MLP (no graph stats)", "mlp", 0.75, INTRINSIC_COLS),
    ("Intrinsic DirGAT (edges only)", "dirgat", 0.75, INTRINSIC_COLS),
    ("Node MLP (all 36 features)", "mlp", 0.75, None),
    ("DirGINE (λ=0.0, pure reg)", "dirgine", 0.0, None),
    ("DirGINE (λ=0.75, combined)", "dirgine", 0.75, None),
    ("DirGINE (λ=1.0, pure rank)", "dirgine", 1.0, None),
    ("DirGAT (λ=0.75, combined)", "dirgat", 0.75, None),
    ("GraphSAGE (λ=0.75)", "sage", 0.75, None),
]
trained_models = {}
for label, mname, lam, cols in runs_to_train:
    t0 = time.time()
    m, tm, om, hist = train_model(mname, lam, CONFIG, sets, X_NORM, TARGET_VAR, DEVICE, cols=cols)
    trained_models[label] = m
    results[label] = {"test": tm, "ood": om, "history": hist}
    print(f"{label:28s} | test rho={tm['spearman']:.3f} P@10={tm['p@10']:.3f} P@50={tm['p@50']:.3f} "
          f"R2={tm['r2']:6.2f} | FineWeb rho={om['spearman']:.3f} ({time.time() - t0:.1f}s)")

# Summary table
print("\n" + f"{'Method':28s} | {'Spearman':>8s} | {'P@10':>6s} | {'P@50':>6s} | {'FineWeb':>7s}")
print("-" * 68)
for label, r in results.items():
    t, o = r["test"], r["ood"]
    print(f"{label:28s} | {t['spearman']:8.3f} | {t['p@10']:6.3f} | {t['p@50']:6.3f} | {o['spearman']:7.3f}")
''')

md(r'''
## 7. Visualizing Model Performance, One Pruned Circuit, and Wall-Clock Speedup

Below we:
1. Plot the test-set comparison across baselines and learned architectures.
2. Visualize one held-out test prompt's **top-10 circuit** side by side under **Ground-Truth Knockouts**, **Attribution Influence**, and our trained **`DirGAT`**.
3. Measure live per-prompt inference latency for our trained GNN and compare it against the measured Gemma-3-1B knockout times (`43.83 s` sequential, `1.64 s` batched-250 on V100-32GB).
''')

code(r'''
# Plot 1: Test Spearman and P@10 across methods
names = list(results.keys())
sp_vals = [results[n]["test"]["spearman"] for n in names]
p10_vals = [results[n]["test"]["p@10"] for n in names]

fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6))
y = np.arange(len(names))[::-1]
cols = [TEAL if ("DirGINE" in n or "SAGE" in n or "GAT" in n) else ORANGE if "Influence" in n else NAVY if "MLP" in n else GRAY for n in names]

for ax, vals, title, xl in [(axes[0], sp_vals, "Test Spearman correlation", "Spearman ρ"),
                            (axes[1], p10_vals, "Test Precision@10 (top-10 overlap)", "P@10")]:
    ax.barh(y, vals, color=cols, height=0.62)
    ax.set_yticks(y, names if ax is axes[0] else [""] * len(names), fontsize=8)
    for yi, v in zip(y, vals):
        ax.annotate(f"{v:.3f}", (max(v, 0), yi), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=NAVY)
    ax.set_xlim(0, max(vals) + 0.12)
    ax.set_xlabel(xl)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e7ebee", lw=0.5)
fig.tight_layout()
plt.show()

# Plot 2: Qualitative top-10 node comparison on one held-out test prompt
best_gnn = trained_models["DirGAT (λ=0.75, combined)"].eval()
g_ex = sets["test"][0]
d_ex = torch.load([fp for fp in raw_files if fp.stem == g_ex.pid][0], map_location="cpu", weights_only=False)
with torch.no_grad():
    gx = ((g_ex.x - X_NORM[0]) / X_NORM[1]).to(DEVICE)
    gnn_scores = best_gnn(gx, g_ex.edge_index.to(DEVICE), g_ex.edge_attr.to(DEVICE)).cpu()[g_ex.label_mask].numpy()

eff = d_ex["effect"].numpy()
feats = d_ex["features"].numpy()
top_truth = set(np.argsort(-np.abs(eff))[:10].tolist())
top_infl = np.argsort(-d_ex["influence"].numpy())[:10].tolist()
top_gnn = np.argsort(-gnn_scores)[:10].tolist()

fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
vmax = float(np.abs(eff[list(top_truth)]).max())
for ax, (title, nodes) in zip(axes, [
    ("Knockout top-10 (ground truth)", list(top_truth)),
    (f"Influence top-10 ({len(set(top_infl) & top_truth)}/10 hits)", top_infl),
    (f"DirGAT top-10 ({len(set(top_gnn) & top_truth)}/10 hits)", top_gnn),
]):
    xs_n = [int(feats[i][1]) for i in nodes]
    ys_n = [int(feats[i][0]) for i in nodes]
    cs = [ORANGE if eff[i] > 0 else TEAL for i in nodes]
    lws = [2.2 if i in top_truth else 0.6 for i in nodes]
    ax.scatter(xs_n, ys_n, s=110, c=cs, edgecolors=NAVY, linewidths=lws, alpha=0.85, zorder=3)
    ax.set(xlabel="Token position", title=title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#eef1f4", lw=0.5)
axes[0].set_ylabel("Layer")
fig.suptitle(f"Example test prompt ({g_ex.pid}): {d_ex['record']['prompt']!r}  "
             f"({d_ex['record']['answer'].strip()} vs. {d_ex['record']['foil'].strip()})",
             fontweight="bold", fontsize=9.5)
fig.tight_layout()
plt.show()

# Live wall-clock latency benchmark for our trained DirGAT
test_sample = sets["test"][:min(20, len(sets["test"]))]
with torch.no_grad():
    for g in test_sample[:2]:  # warmup
        _ = best_gnn(((g.x - X_NORM[0]) / X_NORM[1]).to(DEVICE), g.edge_index.to(DEVICE), g.edge_attr.to(DEVICE))
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for g in test_sample:
        _ = best_gnn(((g.x - X_NORM[0]) / X_NORM[1]).to(DEVICE), g.edge_index.to(DEVICE), g.edge_attr.to(DEVICE))
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    ms_per_prompt = 1e3 * (time.perf_counter() - t0) / len(test_sample)

raw_dicts_sample = [torch.load([fp for fp in raw_files if fp.stem == g.pid][0], map_location="cpu", weights_only=False) for g in test_sample]
t_f0 = time.perf_counter()
for rd in raw_dicts_sample:
    _ = attribution_graph_to_pyg(rd, k=CONFIG["k_edges"])
feat_ms = 1e3 * (time.perf_counter() - t_f0) / len(raw_dicts_sample)
tot_ms = feat_ms + ms_per_prompt
print(f"\nFeature + PyG graph build time (CPU)                : {feat_ms:.2f} ms / prompt")
print(f"Live DirGAT ({CONFIG['dim']}x{CONFIG['layers']}) forward pass on {DEVICE}       : {ms_per_prompt:.2f} ms / prompt")
print(f"Total scoring time (feature calc + GNN forward)     : {tot_ms:.2f} ms / prompt")
print(f"Speedup vs. sequential 1-by-1 Gemma-3-1B knockouts on V100 (43.83 s): {43830.0 / tot_ms:,.0f}x")
print(f"Speedup vs. batched-250 Gemma-3-1B knockouts on V100 (1.64 s)      : {1640.0 / tot_ms:,.0f}x")
''')

md(r'''
### 7b. The Labelled Pruned Circuit

The scatter above shows *where* the kept nodes are. This cell shows *what they are*: the pruned attribution graph made of our trained `DirGAT`'s top-10 nodes on one held-out test prompt, with the attribution edges between them, their direct edges to the answer-vs-foil logit gap, and a label for every node read live from its **Gemma Scope 2 feature card** (the corpus snippet where the feature fires most strongly, and the output tokens it promotes). Node colour is the *true* knockout effect, and a thick ring marks nodes that are in the true knockout top-10. By default it picks the IOI test prompt where the GNN's top-10 best matches the truth; set `EXAMPLE_PID` to inspect any other test prompt.
''')

code(r'''
# ---- Labelled pruned circuit: GNN top-10 on one held-out test prompt, with live Gemma Scope 2 feature cards ----
import gzip

CARD_BASE = ("https://huggingface.co/mwhanna/gemma-scope-2-1b-pt/resolve/main/"
             "transcoder_all/width_16k_l0_small_affine/features/")
_CARD_INDEX = None


def load_card_index() -> dict:
    """Download (once) the index of byte offsets for every Gemma Scope 2 feature card (~1.8 MB)."""
    global _CARD_INDEX
    if _CARD_INDEX is None:
        cache = Path("/tmp/gemma_scope2_card_index.json.gz")
        if not cache.exists():
            tmp = cache.with_suffix(".part")
            tmp.write_bytes(urllib.request.urlopen(CARD_BASE + "index.json.gz", timeout=120).read())
            tmp.rename(cache)
        _CARD_INDEX = json.loads(gzip.decompress(cache.read_bytes()))
    return _CARD_INDEX


def fetch_feature_card(layer: int, feature: int) -> dict:
    """Read one Gemma Scope 2 feature card (top-activating text + promoted tokens) with an HTTP range request."""
    entry = load_card_index()[str(layer)]
    a, b = entry["offsets"][feature], entry["offsets"][feature + 1]
    req = urllib.request.Request(CARD_BASE + entry["filename"], headers={"Range": f"bytes={a}-{b - 1}"})
    blob = urllib.request.urlopen(req, timeout=30).read()
    return json.loads(gzip.decompress(blob[4:]))          # 4-byte length prefix, then a gzip-compressed JSON card


def card_summary(card: dict) -> tuple[str, str]:
    """Return (strongest activating token in context, top promoted output tokens)."""
    ex = card["examples_quantiles"][0]["examples"][0]
    toks, acts = ex["tokens"], ex["tokens_acts_list"]
    i = int(np.argmax(acts))
    ctx = "".join(toks[max(0, i - 6):i]).replace("\n", " ")[-38:]
    fires = f"…{ctx}[{toks[i].replace(chr(10), ' ')}]"
    fires = fires.replace("\u23ce", " ").replace("\r", " ")                      # newline markers in the corpus text
    fires = "".join(ch if ord(ch) < 0x250 or ch in "…" else "?" for ch in fires)
    shown = [t.strip() for t in card["top_logits"] if t.strip() and all(ord(ch) < 0x250 for ch in t)]  # skip glyphs the font lacks
    promotes = ", ".join(shown[:4]) or "(non-Latin tokens)"
    return fires, promotes


def prompt_token_strings(d: dict) -> list[str]:
    """Decode the prompt's token ids with the Gemma tokenizer (falls back to position numbers)."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("unsloth/gemma-3-1b-pt")
        return [tok.decode([int(t)]) for t in d["tokens"]]
    except Exception:
        return [f"t{i}" for i in range(len(d["tokens"]))]


# Pick a held-out test prompt (change EXAMPLE_PID to inspect any other test prompt).
EXAMPLE_PID = None
if EXAMPLE_PID is None:  # default: the IOI test prompt where DirGAT's top-10 overlaps the true top-10 the most
    best_hits = -1
    for g in sets["test"]:
        if FAMILIES[g.family] != "ioi":
            continue
        with torch.no_grad():
            s = best_gnn(((g.x - X_NORM[0]) / X_NORM[1]).to(DEVICE), g.edge_index.to(DEVICE), g.edge_attr.to(DEVICE)).cpu()[g.label_mask]
        hits = len(set(s.topk(10).indices.tolist()) & set(g.delta[g.label_mask].abs().topk(10).indices.tolist()))
        if hits > best_hits:
            best_hits, EXAMPLE_PID = hits, g.pid
g_c = next(g for g in sets["test"] if g.pid == EXAMPLE_PID)
d_c = torch.load([fp for fp in raw_files if fp.stem == EXAMPLE_PID][0], map_location="cpu", weights_only=False)
with torch.no_grad():
    s_c = best_gnn(((g_c.x - X_NORM[0]) / X_NORM[1]).to(DEVICE), g_c.edge_index.to(DEVICE), g_c.edge_attr.to(DEVICE)).cpu()[g_c.label_mask].numpy()

feats_c = d_c["features"].numpy()                      # (layer, position, feature id) per feature node
effect_c = d_c["delta"].numpy()                        # true knockout effect, as a fraction of the logit gap
kept = np.argsort(-s_c)[:10].tolist()                  # the pruned circuit: DirGAT's top-10 nodes
true_top = set(np.argsort(-np.abs(effect_c))[:10].tolist())
tokens_c = prompt_token_strings(d_c)
T_c, L_c = len(tokens_c), int(d_c["n_layers"])

load_card_index()
cards = {}
with ThreadPoolExecutor(max_workers=10) as pool:
    for i, card in zip(kept, pool.map(lambda i: fetch_feature_card(int(feats_c[i][0]), int(feats_c[i][2])), kept)):
        cards[i] = card_summary(card)

# Node positions: x = token position, y = layer (small jitter separates nodes sharing a (layer, token) slot)
pos_xy, seen = {}, {}
for i in kept:
    l, p = int(feats_c[i][0]), int(feats_c[i][1])
    k = seen.get((l, p), 0); seen[(l, p)] = k + 1
    pos_xy[i] = (p + 0.22 * k, l)
out_xy = (T_c - 1, L_c + 1.2)

# Edges among kept nodes, from all stored (top-64) incoming edges
rows_c, src_c, w_c = d_c["edge_rows"].numpy(), d_c["edge_src"].numpy(), d_c["edge_w"].numpy()
kept_set = set(kept)
edges = [(int(src_c[r, j]), int(rows_c[r]), float(w_c[r, j]))
         for r in range(len(rows_c)) if int(rows_c[r]) in kept_set
         for j in range(src_c.shape[1]) if w_c[r, j] != 0 and int(src_c[r, j]) in kept_set]
direct_c = d_c["logit_row"].numpy()

fig = plt.figure(figsize=(13.5, 10.5))
ax = fig.add_axes([0.06, 0.40, 0.90, 0.53])
wmax = max([abs(w) for *_, w in edges] + [abs(direct_c[i]) for i in kept] + [1e-6])
for u, v, w in edges:
    (x0, y0), (x1, y1) = pos_xy[u], pos_xy[v]
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=ORANGE if w > 0 else TEAL, lw=0.6 + 3.5 * abs(w) / wmax, alpha=0.75))
for i in kept:  # direct edge from each kept node to the answer-vs-foil logit gap
    x0, y0 = pos_xy[i]
    ax.annotate("", xy=out_xy, xytext=(x0, y0), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=ORANGE if direct_c[i] > 0 else TEAL,
                                lw=0.4 + 2.5 * abs(direct_c[i]) / wmax, alpha=0.35, ls="--"))
for n, i in enumerate(kept, 1):
    x, y = pos_xy[i]
    ax.scatter([x], [y], s=520, c=ORANGE if effect_c[i] > 0 else TEAL, edgecolors=NAVY,
               linewidths=3.0 if i in true_top else 0.8, zorder=3)
    ax.text(x, y, str(n), ha="center", va="center", color="white", fontsize=10, fontweight="bold", zorder=4)
ax.scatter([out_xy[0]], [out_xy[1]], s=900, marker="s", c=NAVY, zorder=3)
ax.text(out_xy[0], out_xy[1], "logit\ngap", ha="center", va="center", color="white", fontsize=8, fontweight="bold", zorder=4)
ax.set_xticks(range(T_c), [t.replace("\n", "\\n") for t in tokens_c], rotation=35, ha="right", fontsize=9)
ax.set_ylabel("Layer")
ax.set_xlim(-0.7, T_c - 0.3); ax.set_ylim(-1, L_c + 2.2)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(color="#eef1f4", lw=0.5)
hits = len(set(kept) & true_top)
rec = d_c["record"]
ax.set_title(f"Pruned circuit from DirGAT's top-10 nodes ({hits}/10 in the true knockout top-10)\n"
             f"{EXAMPLE_PID}: {rec['prompt']!r} → {rec['answer'].strip()!r} vs. {rec['foil'].strip()!r}",
             loc="left", fontweight="bold", fontsize=10.5)

# Label table: what each kept feature responds to and what it promotes (from its Gemma Scope 2 card)
tx = fig.add_axes([0.06, 0.02, 0.90, 0.30]); tx.axis("off")
tx.text(0, 1.0, "#   feature (layer, id) @ token          true knockout effect   strongest activation in the corpus                 promotes",
        family="monospace", fontsize=8.3, fontweight="bold", va="top", color=NAVY)
for n, i in enumerate(kept, 1):
    l, p, f = (int(v) for v in feats_c[i])
    fires, promotes = cards[i]
    star = "*" if i in true_top else " "
    line = (f"{n:<3d} L{l:<2d} f{f:<6d} @ {tokens_c[p].strip()[:10]!r:<13s} {star}{effect_c[i]:+.2f}{' ' * 15}"
            f"{fires[:48]:<50s} {promotes[:38]}")
    tx.text(0, 1.0 - 0.092 * n, line, family="monospace", fontsize=8.3, va="top",
            color=ORANGE if effect_c[i] > 0 else TEAL)
tx.text(0, -0.06, "Orange = knocking the feature out lowers the answer-vs-foil gap (it supports the answer); teal = it opposes the answer. "
        "Thick ring / * = in the true knockout top-10. Edges: solid = attribution edges between kept nodes, dashed = direct edge to the logit gap; "
        "width ∝ |weight|.", fontsize=8, color=NAVY, va="top", wrap=True)
plt.show()
''')

md(r'''
## 8. Reference: Joint Circuit-Pruning Faithfulness in Gemma-3-1B (Optional GPU Cell)

To test whether keeping only the GNN's top-$k$ nodes actually preserves the model's answer when the remaining $1{,}000 - k$ candidate features are **zero-ablated simultaneously**, we hook `pre_feedforward_layernorm` and `post_feedforward_layernorm` in Gemma-3-1B (strict FP32, TF32 off), dynamically recomputing JumpReLU transcoder activations at every layer (matching `circuit-tracer`'s `feature_intervention(..., freeze_attention=False, constrained_layers=None)`).

Set `RUN_GEMMA_FAITHFULNESS = True` on a Colab GPU (requires ~10 GB VRAM + downloading ~4 GB of weights) to execute live joint pruning on 5 test prompts directly.
''')

code(r'''
RUN_GEMMA_FAITHFULNESS = False  # Set True on a Colab GPU (>=12 GB VRAM) to run live joint knockouts


@torch.no_grad()
def run_joint_pruning_gemma(hf_model, transcoders, tokens, feats, remove_masks, answer_id, foil_id):
    """Exact batched joint zero-ablation with dynamic JumpReLU recomputation at every layer (FP32)."""
    dev = next(hf_model.parameters()).device
    W_enc, W_dec, b_enc, thr = transcoders
    tokens_d = tokens.long().to(dev)
    layers_np, pos_np, fid_np = feats[:, 0].numpy(), feats[:, 1].numpy(), feats[:, 2].numpy()

    by_layer = {}
    for l in sorted(set(layers_np.tolist())):
        c_idx = np.where(layers_np == l)[0]
        pos_l = torch.tensor(pos_np[c_idx], dtype=torch.long, device=dev)
        fid_l = torch.tensor(fid_np[c_idx], dtype=torch.long, device=dev)
        c_t = torch.tensor(c_idx, dtype=torch.long, device=dev)
        pos_groups = [
            (p, torch.tensor(np.where(pos_np[c_idx] == p)[0], dtype=torch.long, device=dev),
             W_dec[l][fid_l[np.where(pos_np[c_idx] == p)[0]]])
            for p in sorted(set(pos_np[c_idx].tolist()))
        ]
        by_layer[l] = (c_t, pos_l, W_enc[l][fid_l], b_enc[l][fid_l], thr[l][fid_l], pos_groups)

    B = remove_masks.shape[0]
    rm_d = remove_masks.to(dev, dtype=torch.float32)
    state, handles = {}, []
    for l, (c_t, pos_l, we_l, be_l, th_l, pos_groups) in by_layer.items():
        rm_l = rm_d[:, c_t]

        def pre_hook(mod, inp, out, l=l, pos_l=pos_l, we_l=we_l, be_l=be_l, th_l=th_l, pos_groups=pos_groups, rm_l=rm_l):
            x_sel = out[:, pos_l, :]
            pre = (x_sel * we_l).sum(-1) + be_l
            acts_curr = pre * (pre > th_l)                      # recomputed JumpReLU activations
            rem_acts = acts_curr[1:] * rm_l                     # zero out removed nodes
            delta = torch.zeros_like(out)
            for p, sub_t, wd_lp in pos_groups:
                delta[1:, p, :] = -(rem_acts[:, sub_t] @ wd_lp)
            state[l] = delta

        def post_hook(mod, inp, out, l=l):
            return out + state.pop(l)

        handles.append(hf_model.model.layers[l].pre_feedforward_layernorm.register_forward_hook(pre_hook))
        handles.append(hf_model.model.layers[l].post_feedforward_layernorm.register_forward_hook(post_hook))

    try:
        h = hf_model.model(input_ids=tokens_d.unsqueeze(0).expand(B + 1, -1)).last_hidden_state[:, -1]
        logits = hf_model.lm_head(h)
    finally:
        for hd in handles:
            hd.remove()

    nofoil = foil_id is None or foil_id < 0
    md = (logits[:, answer_id] - (logits.mean(-1) if nofoil else logits[:, foil_id])).double().cpu().numpy()
    return float(md[0]), md[1:]


if RUN_GEMMA_FAITHFULNESS:
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    torch.backends.cuda.matmul.allow_tf32 = False
    hf = AutoModelForCausalLM.from_pretrained("unsloth/gemma-3-1b-pt", dtype=torch.float32).to(DEVICE).eval()
    sub = "transcoder_all/width_16k_l0_small_affine"
    tc_dir = Path(snapshot_download("mwhanna/gemma-scope-2-1b-pt", allow_patterns=[f"{sub}/layer_*.safetensors"]))
    W_enc, W_dec, b_enc, thr = [], [], [], []
    for l in range(hf.config.num_hidden_layers):
        sd = load_file(str(tc_dir / sub / f"layer_{l}.safetensors"), device="cpu")
        W_enc.append(sd["W_enc"].float().to(DEVICE)); W_dec.append(sd["W_dec"].float().to(DEVICE))
        b_enc.append(sd["b_enc"].float().to(DEVICE)); thr.append(sd["activation_function.threshold"].float().to(DEVICE))

    # Run k=50 sufficiency check on 5 test prompts comparing Influence vs. DirGAT
    for g in sets["test"][:5]:
        d = torch.load([fp for fp in raw_files if fp.stem == g.pid][0], map_location="cpu", weights_only=False)
        nF = len(d["effect"])
        with torch.no_grad():
            s_gnn = best_gnn(((g.x - X_NORM[0]) / X_NORM[1]).to(DEVICE), g.edge_index.to(DEVICE), g.edge_attr.to(DEVICE)).cpu()[g.label_mask].numpy()
        masks = []
        for scores in (d["influence"].numpy(), s_gnn):
            rm = torch.ones(nF, dtype=torch.bool)
            rm[np.argsort(-scores)[:50]] = False
            masks.append(rm)
        m_clean, m_kept = run_joint_pruning_gemma(hf, (W_enc, W_dec, b_enc, thr), d["tokens"], d["features"],
                                                  torch.stack(masks), int(d["answer_id"]), int(d["foil_id"]))
        print(f"{g.pid}: m_clean={m_clean:.2f} | keep-50 ratio: infl={m_kept[0]/m_clean:.2f}, DirGAT={m_kept[1]/m_clean:.2f}")
else:
    print("Skipped live Gemma-3-1B download (RUN_GEMMA_FAITHFULNESS=False). Full 714-test-prompt FP32 results are in artifacts/aq2-aq3-faithfulness-speed/ and artifacts/dirgat/faithfulness/ (Section AQ2 of the blog).")
''')

md(r"""
## 9. What This Notebook Reproduces, and Where the Rest Lives

**Runs here, end to end:** loading the public dataset; building the 36-d node / 11-d edge PyG graphs (Section 2.3); every model family (`DirGAT`, `DirGINE`, standard PyG GNNs, Node MLP) and the loss (Section 2.4); RQ1 (learned vs. linear attribution, loss weight λ), RQ2 (intrinsic features only, with vs. without message passing) and RQ3 (architectures) on a stratified subset; the labelled pruned circuit; and the AQ3 speed numbers (feature calculation + GNN forward).

**Needs a large GPU, so it lives in the repository** ([`ArjunGupte1/cs224w-final-project`](https://github.com/ArjunGupte1/cs224w-final-project)):

| Blog result | Script | Saved results |
|---|---|---|
| Full-scale RQ1–RQ3 numbers (all 5,252 graphs, wider models, several seeds) | `gnn/train.py`, `gnn/dirgat/train_dirgat.py`, `gnn/rq2_rq3_feature_ablation.py` | `artifacts/rq1-loss-ablation/`, `artifacts/rq2-rq3-feature-ablation/`, `artifacts/rq3-architectures/`, `artifacts/dirgat/runs/` |
| AQ1: unseen task families; zero-shot transfer to Gemma-3-4B/12B and cross-layer transcoders | `gnn/aq1_generalization.py`, `gnn/aq1_scale_transfer.py` | `artifacts/aq1-generalization/`, `artifacts/aq1-scale-transfer/` |
| AQ2: joint circuit pruning in Gemma-3-1B on all 714 test prompts (Section 8 above runs it on 5) | `gnn/dirgat/eval_dirgat_faithfulness.py` | `artifacts/dirgat/faithfulness/` |
| AQ4: mask-conditioned GNN | `gnn/aq4_mask_surrogate.py` | `artifacts/aq4-mask-surrogate/` |

Every figure in the blog is regenerated from those saved results by `blog/make_*.py`.
""")

nb.cells = cells
out_path = Path(__file__).resolve().parent / "cs224w_gnn_attribution_pruning.ipynb"
nbf.write(nb, out_path)
print("Wrote", out_path, "with", len(cells), "cells")
