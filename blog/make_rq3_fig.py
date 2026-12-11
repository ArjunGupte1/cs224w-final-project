#!/usr/bin/env python3
"""Build crisp 3-panel RQ3 Figure ('Which inductive graph design choices matter most?')
so RQ3 conveys all architecture, directionality, JumpReLU cliff, and transductive-control
comparisons visually — eliminating both dense tables from RQ3.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path("/home/mridulag/cs224w-final-project")
OUT_DIR = REPO / "blog" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.6, 5.4), dpi=220, gridspec_kw={"width_ratios": [1.22, 0.88, 1.12]})
    fig.patch.set_facecolor("white")

    # ---- Panel (a): Message-Passing Operator Ladder (Precision@10 % + Test Spearman label)
    ops = [
        ("Influence (linear)", 36.0, 0.549, "#C62828"),
        ("GCN (undirected)", 56.2, 0.664, "#78909C"),
        ("GraphSAGE (undirected)", 56.8, 0.678, "#607D8B"),
        ("GATv2 (undirected)", 57.5, 0.675, "#546E7A"),
        ("Node MLP (no edges)", 59.3, 0.655, "#F57C00"),
        ("DirGINE (bidirectional)", 62.6, 0.677, "#0277BD"),
        ("GraphGPS (global, 3× cost)", 63.0, 0.675, "#00838F"),
        ("DirGATv2 (Topo, 3-seed)", 64.7, 0.682, "#2E7D32"),
        ("DirGATv2 (+ JumpReLU Cliffs)", 65.2, 0.682, "#1B5E20"),
        ("8-GNN Inductive Ensemble", 66.1, 0.696, "#004D40"),
    ]
    y1 = np.arange(len(ops))
    bars1 = ax1.barh(y1, [o[1] for o in ops], color=[o[3] for o in ops], height=0.66, alpha=0.92, edgecolor="white")
    ax1.set_yticks(y1)
    ax1.set_yticklabels([o[0] for o in ops], fontsize=8.3)
    ax1.set_xlabel("In-Distribution Precision@10 (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title("(a) Operator Ladder (Local Directed Attn Wins)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.set_xlim(25, 84)
    ax1.grid(axis="y", alpha=0.0)

    for bar, (lbl, p10, rho, col) in zip(bars1, ops):
        hi = p10 >= 64.5
        ax1.text(p10 + 0.7, bar.get_y() + bar.get_height() / 2, f"{p10:.1f}%  (ρ={rho:.3f})",
                 va="center", ha="left", fontsize=7.8,
                 fontweight="bold" if hi else "normal",
                 color="#1B5E20" if hi else "#222222")

    # ---- Panel (b): Directionality & Depth Ablation (DirGINE Test Spearman)
    dir_items = [
        ("Outgoing\nOnly\n(4L)", 0.656, "#90A4AE"),
        ("Incoming\nOnly\n(4L)", 0.665, "#4FC3F7"),
        ("Bidirectional\n(4 Layers)\nOptimal", 0.674, "#0277BD"),
        ("Bidirectional\n(8 Layers)\nOverfits", 0.653, "#EF5350"),
    ]
    x2 = np.arange(len(dir_items))
    bars2 = ax2.bar(x2, [d[1] for d in dir_items], width=0.58, color=[d[2] for d in dir_items], alpha=0.93, edgecolor="white")
    ax2.axhline(0.655, color="#F57C00", linestyle="--", linewidth=1.2, label="Node MLP (0.655)")
    for bar, (lbl, v, col) in zip(bars2, dir_items):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.0012, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=8.6,
                 fontweight="bold" if v >= 0.67 else "normal",
                 color="#01579B" if v >= 0.67 else "#222222")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([d[0] for d in dir_items], fontsize=8.2)
    ax2.set_ylabel("Test Spearman ρ", fontsize=9.8, fontweight="bold")
    ax2.set_title("(b) Edge Direction & Depth (DAG Physics)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.set_ylim(0.640, 0.684)
    ax2.grid(axis="x", alpha=0.0)
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.95, edgecolor="#CFD8DC")

    # ---- Panel (c): Inductive Progression vs. Transductive Feature-ID Trap
    comp = [
        ("DirGINE\n+ Base", 62.6, 57.1, False),
        ("DirGINE\n+ Cliffs", 63.1, 57.6, False),
        ("DirGATv2\n+ Topo/Cliffs", 65.2, 58.6, False),
        ("8-GNN\nInd. Ens.", 66.1, 59.7, False),
        ("Neg. Control:\n+64-d ID", 64.2, 54.9, True),
    ]
    x3 = np.arange(len(comp))
    w3 = 0.36
    p10_vals = [c[1] for c in comp]
    ood_vals = [c[2] for c in comp]

    c_p10 = ["#1B5E20" if not c[3] else "#9C27B0" for c in comp]
    c_ood = ["#0288D1" if not c[3] else "#CE93D8" for c in comp]

    b_p10 = ax3.bar(x3 - w3 / 2, p10_vals, width=w3, color=c_p10, alpha=0.92, edgecolor="white", label="In-Dist. Precision@10 (%)")
    b_ood = ax3.bar(x3 + w3 / 2, ood_vals, width=w3, color=c_ood, alpha=0.92, edgecolor="white", label="FineWeb OOD Spearman (×100)")

    ax3.axvline(3.5, color="#7B1FA2", linestyle=":", linewidth=1.3)
    for bar in b_p10:
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#222222")
    for bar in b_ood:
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h/100:.3f}",
                 ha="center", va="bottom", fontsize=7.3, color="#333333")

    ax3.annotate(
        "Transductive IDs:\nOOD drops −0.037,\nworse k=50/100 pruning,\nno 4B/12B transfer!",
        xy=(4 + w3 / 2, 54.9 + 2.0),
        xytext=(2.15, 68.5),
        fontsize=7.6, fontweight="bold", color="#6A1B9A",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F3E5F5", ec="#8E24AA", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#7B1FA2", lw=1.1, connectionstyle="arc3,rad=-0.18"),
    )

    ax3.set_xticks(x3)
    ax3.set_xticklabels([c[0] for c in comp], fontsize=8.0)
    ax3.set_ylabel("Score (% / Spearman ×100)", fontsize=9.8, fontweight="bold")
    ax3.set_title("(c) Circuit Physics vs. Transductive ID Trap", fontsize=10.8, fontweight="bold", pad=10)
    ax3.set_ylim(50, 76)
    ax3.grid(axis="x", alpha=0.0)
    ax3.legend(loc="lower left", fontsize=7.7, framealpha=0.95, edgecolor="#CFD8DC")

    fig.suptitle(
        "RQ3: Which Inductive Graph Design Choices Matter Most for Causal Circuit Pruning?",
        fontsize=13.0,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    for ext in ("png", "pdf"):
        out_path = OUT_DIR / f"fig_rq3_inductive_design.{ext}"
        fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
