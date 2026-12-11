#!/usr/bin/env python3
"""Build first-time-reader-friendly 3-panel RQ2 Figure:
'Does message passing add value over node features alone in learning graph structure?'
Uses exact saved 2-seed ablation logs in artifacts/gnn-thresholds/*.json and verified DirGATv2 results.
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
        "p10_mean": float(p10.mean() * 100.0),
        "ood_sp": float(ood_sp),
        "per_graph_sp": sp,
    }


def main():
    intr_mlp = load_2seed_per_graph("intrinsic8_fullsink_mlp_d256")
    intr_gine = load_2seed_per_graph("intrinsic8_fullsink_dirgine_d256")
    base_mlp = load_2seed_per_graph("base17_e2_mlp_d512")
    base_gine = load_2seed_per_graph("base17_e2_dirgine_d512")
    full_mlp = load_2seed_per_graph("thr20_e4_fullsink_mlp_d512")
    full_gine = load_2seed_per_graph("thr20_e4_fullsink_dirgine_d512")

    # Verified DirGATv2 (inductive) numbers: r1_dirgat (base17) and dgat_v3thr_noid_s0 (topological + cliffs)
    dgat_base = {"sp_mean": 0.6753, "p10_mean": 63.2, "ood_sp": 0.5758}
    dgat_full = {"sp_mean": 0.6821, "p10_mean": 65.2, "ood_sp": 0.5860}

    diff_intr = intr_gine["per_graph_sp"] - intr_mlp["per_graph_sp"]
    diff_base = base_gine["per_graph_sp"] - base_mlp["per_graph_sp"]
    win_intr = int((diff_intr > 0).sum())
    win_base = int((diff_base > 0).sum())
    n_test = len(diff_intr)

    print(f"Intrinsic8: MLP={intr_mlp['sp_mean']:.4f} / {intr_mlp['p10_mean']:.1f}% / OOD {intr_mlp['ood_sp']:.4f}")
    print(f"Intrinsic8: GINE={intr_gine['sp_mean']:.4f} / {intr_gine['p10_mean']:.1f}% / OOD {intr_gine['ood_sp']:.4f}")
    print(f"Base17:     MLP={base_mlp['sp_mean']:.4f} / {base_mlp['p10_mean']:.1f}% / OOD {base_mlp['ood_sp']:.4f}")
    print(f"Base17:     GINE={base_gine['sp_mean']:.4f} / {base_gine['p10_mean']:.1f}% / OOD {base_gine['ood_sp']:.4f}")
    print(f"Full/Thr:   MLP={full_mlp['sp_mean']:.4f} / {full_mlp['p10_mean']:.1f}% / OOD {full_mlp['ood_sp']:.4f}")
    print(f"Full/Thr:   GINE={full_gine['sp_mean']:.4f} / {full_gine['p10_mean']:.1f}% / OOD {full_gine['ood_sp']:.4f}")
    print(f"Win rates ({n_test} test prompts): Intrinsic8={win_intr}/{n_test} ({100*win_intr/n_test:.1f}%), mean Δ={diff_intr.mean():+.4f}")
    print(f"Win rates ({n_test} test prompts): Base17={win_base}/{n_test} ({100*win_base/n_test:.1f}%), mean Δ={diff_base.mean():+.4f}")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 5.1), dpi=220, gridspec_kw={"width_ratios": [1.05, 1.05, 1.0]})
    fig.patch.set_facecolor("white")

    tiers = ["Intrinsic Only\n(8-d, zero graph\nsummaries)", "Base Features\n(17-d, adds graph\nsummaries)", "Full Inductive\n(+ JumpReLU Cliffs\n& Topology)"]
    x = np.arange(len(tiers))
    w = 0.25

    c_mlp = "#F57C00"
    c_gine = "#0277BD"
    c_dgat = "#1B5E20"

    # ---- Panel (a): Precision@10 (%)
    p10_mlp = [intr_mlp["p10_mean"], base_mlp["p10_mean"], full_mlp["p10_mean"]]
    p10_gine = [intr_gine["p10_mean"], base_gine["p10_mean"], full_gine["p10_mean"]]
    p10_dgat = [np.nan, dgat_base["p10_mean"], dgat_full["p10_mean"]]

    x_mlp = np.array([x[0] - w * 0.55, x[1] - w, x[2] - w])
    x_gine = np.array([x[0] + w * 0.55, x[1], x[2]])
    x_dgat = np.array([x[1] + w, x[2] + w])

    b1 = ax1.bar(x_mlp, p10_mlp, width=w, color=c_mlp, alpha=0.92, label="Node MLP (ignores edges)", edgecolor="white")
    b2 = ax1.bar(x_gine, p10_gine, width=w, color=c_gine, alpha=0.92, label="DirGINE (message passing)", edgecolor="white")
    b3 = ax1.bar(x_dgat, p10_dgat[1:], width=w, color=c_dgat, alpha=0.94, label="DirGATv2 (directed attention)", edgecolor="white")

    ax1.axhline(36.0, color="#C62828", linestyle="--", linewidth=1.3, label="circuit-tracer Influence (baseline)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#222222")

    ax1.annotate(
        "+25.7 pts from\nedges alone!",
        xy=(x_gine[0], p10_gine[0] + 5.2),
        xytext=(-0.38, 69.5),
        fontsize=8.2, fontweight="bold", color="#01579B",
        bbox=dict(boxstyle="round,pad=0.25", fc="#E1F5FE", ec="#0277BD", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#0277BD", lw=1.2),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(tiers, fontsize=8.6)
    ax1.set_ylabel("Precision@10 (%)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Finding Top-10 Causal Nodes (In-Dist.)", fontsize=11.0, fontweight="bold", pad=10)
    ax1.set_ylim(0, 79)
    ax1.grid(axis="x", alpha=0.0)

    # ---- Panel (b): FineWeb OOD Spearman
    ood_mlp = [intr_mlp["ood_sp"], base_mlp["ood_sp"], full_mlp["ood_sp"]]
    ood_gine = [intr_gine["ood_sp"], base_gine["ood_sp"], full_gine["ood_sp"]]
    ood_dgat = [np.nan, dgat_base["ood_sp"], dgat_full["ood_sp"]]

    b1 = ax2.bar(x_mlp, ood_mlp, width=w, color=c_mlp, alpha=0.92, edgecolor="white")
    b2 = ax2.bar(x_gine, ood_gine, width=w, color=c_gine, alpha=0.92, edgecolor="white")
    b3 = ax2.bar(x_dgat, ood_dgat[1:], width=w, color=c_dgat, alpha=0.94, edgecolor="white")

    ax2.axhline(0.497, color="#C62828", linestyle="--", linewidth=1.3)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}",
                     ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#222222")

    ax2.annotate(
        "MLP drops on web text\n(0.552 → 0.545);\nDirGATv2 climbs to 0.586!",
        xy=(x_mlp[2], ood_mlp[2] + 0.015),
        xytext=(0.70, 0.616),
        fontsize=8.0, fontweight="bold", color="#1B5E20",
        bbox=dict(boxstyle="round,pad=0.25", fc="#E8F5E9", ec="#2E7D32", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#D84315", lw=1.2, connectionstyle="arc3,rad=0.15"),
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(tiers, fontsize=8.6)
    ax2.set_ylabel("FineWeb OOD Spearman", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Generalization to Natural Web Text", fontsize=11.0, fontweight="bold", pad=10)
    ax2.set_ylim(0.44, 0.66)
    ax2.grid(axis="x", alpha=0.0)

    # ---- Panel (c): Per-Prompt Gain Distribution (714 held-out test prompts)
    bins = np.linspace(-0.04, 0.24, 34)
    ax3.hist(diff_intr, bins=bins, color=c_gine, alpha=0.58, edgecolor="white", linewidth=0.5,
             label=f"Intrinsic Only (8-d): GNN wins {win_intr}/{n_test} (100%)")
    ax3.hist(diff_base, bins=bins, color=c_dgat, alpha=0.70, edgecolor="white", linewidth=0.5,
             label=f"Base Features (17-d): GNN wins {win_base}/{n_test} ({100*win_base/n_test:.1f}%)")
    ax3.axvline(0.0, color="#C62828", linestyle="--", linewidth=1.6, label="Tie (Δ = 0)")
    ax3.axvline(diff_intr.mean(), color="#01579B", linestyle=":", linewidth=1.6)
    ax3.axvline(diff_base.mean(), color="#1B5E20", linestyle=":", linewidth=1.6)

    ax3.set_ylim(0, 195)
    ax3.text(diff_base.mean() + 0.014, 158,
             f"Base 17-d:\nMean +{diff_base.mean():.3f}\n({100*win_base/n_test:.1f}% wins)",
             fontsize=8.2, fontweight="bold", color="#1B5E20",
             bbox=dict(boxstyle="round,pad=0.25", fc="#E8F5E9", ec="#2E7D32", lw=0.7))
    ax3.text(diff_intr.mean() + 0.008, 92,
             f"Intrinsic 8-d:\nMean +{diff_intr.mean():.3f}\n(100% wins!)",
             fontsize=8.2, fontweight="bold", color="#01579B",
             bbox=dict(boxstyle="round,pad=0.25", fc="#E1F5FE", ec="#0277BD", lw=0.7))

    ax3.set_xlabel("Per-Prompt Gain: ΔSpearman (GNN − Node MLP)", fontsize=9.8, fontweight="bold")
    ax3.set_ylabel("Number of Test Prompts (of 714)", fontsize=10, fontweight="bold")
    ax3.set_title("(c) Prompt-by-Prompt Win Rate (714 Test)", fontsize=11.0, fontweight="bold", pad=10)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), fontsize=7.8, ncol=1,
               framealpha=0.95, edgecolor="#CFD8DC")

    # Shared legend for Panels (a) & (b) below
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=2,
        frameon=True,
        facecolor="#FAFAFA",
        edgecolor="#CFD8DC",
        fontsize=8.5,
        bbox_to_anchor=(0.34, -0.05),
    )

    fig.suptitle(
        "RQ2: Does Message Passing Add Value Over Node Features Alone in Learning Graph Structure?",
        fontsize=13.0,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0.07, 1, 0.94])

    for ext in ("png", "pdf"):
        out_path = OUT_DIR / f"fig_rq2_message_passing.{ext}"
        fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
