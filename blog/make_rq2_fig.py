#!/usr/bin/env python3
"""Build crisp single-panel RQ2 Figure (Intrinsic-Only Message-Passing Ablation):
Compares truly edge-blind Node MLP vs. DirGINE when precomputed graph summaries are stripped
(8 intrinsic node features only: node type, layer, position, is_last_position, log_activation).
Uses exact saved 2-seed ablation logs in artifacts/rq2-rq3-feature-ablation/*.json.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
THR_DIR = REPO / "artifacts" / "rq2-rq3-feature-ablation"
OUT_DIR = REPO / "blog" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_2seed_metrics(prefix: str):
    d0 = json.loads((THR_DIR / f"{prefix}_s0.json").read_text())
    d1 = json.loads((THR_DIR / f"{prefix}_s1.json").read_text())
    pids = sorted(d0["per_graph_test"].keys())
    sp = np.array([(d0["per_graph_test"][p]["spearman"] + d1["per_graph_test"][p]["spearman"]) / 2.0 for p in pids])
    p10 = np.array([(d0["per_graph_test"][p]["p@10"] + d1["per_graph_test"][p]["p@10"]) / 2.0 for p in pids])
    ood_sp = (d0["test_ood"]["all"]["spearman"] + d1["test_ood"]["all"]["spearman"]) / 2.0
    return float(sp.mean()), float(p10.mean()), float(ood_sp)


def main():
    mlp_sp, mlp_p10, mlp_ood = load_2seed_metrics("intrinsic8_fullsink_mlp_d256")
    gine_sp, gine_p10, gine_ood = load_2seed_metrics("intrinsic8_fullsink_dirgine_d256")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, ax = plt.subplots(figsize=(8.6, 4.7), dpi=220)
    fig.patch.set_facecolor("white")

    metrics = ["In-Distribution\nSpearman", "In-Distribution\nPrecision@10", "FineWeb OOD\nSpearman"]
    x = np.arange(len(metrics))
    w = 0.25

    v_inf = [0.549, 0.360, 0.497]
    v_mlp = [mlp_sp, mlp_p10, mlp_ood]
    v_gine = [gine_sp, gine_p10, gine_ood]

    b1 = ax.bar(x - w, v_inf, width=w, color="#C62828", alpha=0.85, label="circuit-tracer Influence (linear)", edgecolor="white")
    b2 = ax.bar(x, v_mlp, width=w, color="#F57C00", alpha=0.92, label="Node MLP (intrinsic features only, no edges)", edgecolor="white")
    b3 = ax.bar(x + w, v_gine, width=w, color="#0277BD", alpha=0.94, label="DirGINE (same intrinsic features + edges)", edgecolor="white")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.010, f"{h:.3f}",
                    ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#222222")

    ax.annotate(
        "+25.7 pts P@10\nfrom edges alone",
        xy=(1 + w, gine_p10 + 0.045),
        xytext=(0.76, 0.675),
        fontsize=8.8, fontweight="bold", color="#01579B",
        bbox=dict(boxstyle="round,pad=0.28", fc="#E1F5FE", ec="#0277BD", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#0277BD", lw=1.2),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10.0)
    ax.set_ylabel("Score (higher is better)", fontsize=10.5, fontweight="bold")
    ax.set_title("RQ2: Intrinsic Features Only (Zero Precomputed Graph Summaries)", fontsize=11.8, fontweight="bold", pad=12)
    ax.set_ylim(0.20, 0.77)
    ax.grid(axis="x", alpha=0.0)
    ax.legend(loc="lower left", fontsize=8.6, framealpha=0.95, edgecolor="#CFD8DC")

    plt.tight_layout()
    for ext in ("png", "pdf"):
        out_path = OUT_DIR / f"fig6_rq2_message_passing.{ext}"
        fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
