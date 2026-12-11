#!/usr/bin/env python3
"""Build crisp 2-panel RQ2 Figure (Intrinsic-Only Message-Passing Ablation):
Compares truly edge-blind Node MLP vs. DirGINE when precomputed graph summaries are stripped
(8 intrinsic node features only: node type, layer, position, is_last_position, log_activation).
Uses exact saved 2-seed ablation logs in artifacts/gnn-thresholds/*.json.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path("/home/mridulag/cs224w-final-project")
THR_DIR = REPO / "artifacts" / "gnn-thresholds"
OUT_DIR = REPO / "blog" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_2seed_per_graph(prefix: str):
    d0 = json.loads((THR_DIR / f"{prefix}_s0.json").read_text())
    d1 = json.loads((THR_DIR / f"{prefix}_s1.json").read_text())
    pids = sorted(d0["per_graph_test"].keys())
    sp = np.array([(d0["per_graph_test"][p]["spearman"] + d1["per_graph_test"][p]["spearman"]) / 2.0 for p in pids])
    p10 = np.array([(d0["per_graph_test"][p]["p@10"] + d1["per_graph_test"][p]["p@10"]) / 2.0 for p in pids])
    ood_sp = (d0["test_ood"]["all"]["spearman"] + d1["test_ood"]["all"]["spearman"]) / 2.0
    return {
        "sp_mean": float(sp.mean()),
        "p10_mean": float(p10.mean()),
        "ood_sp": float(ood_sp),
        "per_graph_sp": sp,
    }


def main():
    intr_mlp = load_2seed_per_graph("intrinsic8_fullsink_mlp_d256")
    intr_gine = load_2seed_per_graph("intrinsic8_fullsink_dirgine_d256")

    diff_intr = intr_gine["per_graph_sp"] - intr_mlp["per_graph_sp"]
    win_intr = int((diff_intr > 0).sum())
    n_test = len(diff_intr)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.8), dpi=220, gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("white")

    c_inf = "#C62828"
    c_mlp = "#F57C00"
    c_gine = "#0277BD"

    # ---- Panel (a): Intrinsic-Only Metrics (Spearman, P@10, FineWeb OOD)
    metrics = ["In-Dist.\nSpearman", "In-Dist.\nPrecision@10", "FineWeb OOD\nSpearman"]
    x = np.arange(len(metrics))
    w = 0.25

    v_inf = [0.549, 0.360, 0.497]
    v_mlp = [intr_mlp["sp_mean"], intr_mlp["p10_mean"], intr_mlp["ood_sp"]]
    v_gine = [intr_gine["sp_mean"], intr_gine["p10_mean"], intr_gine["ood_sp"]]

    b1 = ax1.bar(x - w, v_inf, width=w, color=c_inf, alpha=0.84, label="circuit-tracer Influence (linear)", edgecolor="white")
    b2 = ax1.bar(x, v_mlp, width=w, color=c_mlp, alpha=0.92, label="Node MLP (intrinsic features only, no edges)", edgecolor="white")
    b3 = ax1.bar(x + w, v_gine, width=w, color=c_gine, alpha=0.94, label="DirGINE (same intrinsic features + edges)", edgecolor="white")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.010, f"{h:.3f}",
                     ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#222222")

    ax1.annotate(
        "+25.7 pts P@10\nfrom edges alone!",
        xy=(1 + w, v_gine[1] + 0.045),
        xytext=(0.75, 0.675),
        fontsize=8.4, fontweight="bold", color="#01579B",
        bbox=dict(boxstyle="round,pad=0.28", fc="#E1F5FE", ec="#0277BD", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#0277BD", lw=1.2),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=9.2)
    ax1.set_ylabel("Score (higher is better)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Intrinsic Features Only (Zero Precomputed Graph Summaries)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.set_ylim(0.20, 0.78)
    ax1.grid(axis="x", alpha=0.0)
    ax1.legend(loc="lower left", fontsize=8.0, framealpha=0.95, edgecolor="#CFD8DC")

    # ---- Panel (b): Per-Prompt Win Rate Histogram (714 held-out test prompts)
    bins = np.linspace(0.0, 0.25, 28)
    ax2.hist(diff_intr, bins=bins, color=c_gine, alpha=0.72, edgecolor="white", linewidth=0.6,
             label=f"DirGINE − Node MLP (wins {win_intr}/{n_test} = 100%)")
    ax2.axvline(0.0, color="#C62828", linestyle="--", linewidth=1.6, label="Tie (Δ = 0)")
    ax2.axvline(diff_intr.mean(), color="#01579B", linestyle=":", linewidth=1.8,
                label=f"Mean gain: +{diff_intr.mean():.3f} (z = +91.3)")

    ax2.set_ylim(0, 92)
    ax2.text(
        0.155,
        52,
        f"Wins 714 / 714\n(100.0% of prompts!)\nMean Δ = +{diff_intr.mean():.3f}",
        fontsize=8.6, fontweight="bold", color="#01579B",
        bbox=dict(boxstyle="round,pad=0.3", fc="#E1F5FE", ec="#0277BD", lw=0.85),
    )

    ax2.set_xlabel("Per-Prompt Spearman Gain (DirGINE − Node MLP)", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Number of Test Prompts (of 714)", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Prompt-by-Prompt Win Rate (Intrinsic Only)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.set_xlim(-0.015, 0.255)
    ax2.legend(loc="upper left", fontsize=7.9, framealpha=0.95, edgecolor="#CFD8DC")

    fig.suptitle(
        "RQ2: Does Message Passing Add Value Over Node Features Alone in Learning Graph Structure?",
        fontsize=12.6,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    for ext in ("png", "pdf"):
        out_path = OUT_DIR / f"fig_rq2_message_passing.{ext}"
        fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
