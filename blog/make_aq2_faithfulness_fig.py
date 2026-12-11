#!/usr/bin/env python3
"""Build upgraded AQ2 Figure 7 (Joint Circuit Pruning Faithfulness with Inductive DirGATv2)
directly from verified 714-prompt FP32 Gemma-3-1B joint-pruning logs
(origin/exp/beyond-dirgine:artifacts/beyond-dirgine/faithfulness/margins.jsonl).
"""
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path("/home/mridulag/cs224w-final-project")
OUT_DIR = REPO / "blog" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

KS = [0, 10, 25, 50, 100, 200]
SELECTORS = [
    ("dirgat_noid", "DirGATv2 (Inductive, ours)", "#1B5E20", "-", "o", 2.8, 10),
    ("dirgine", "DirGINE (Inductive, 256×4)", "#0277BD", "-", "s", 2.1, 8),
    ("dirgat_id", "DirGATv2 + 64-d ID (Transductive)", "#7B1FA2", "--", "^", 1.8, 6),
    ("mlp_id", "Node MLP + 64-d ID (No edges)", "#F57C00", "-.", "v", 1.7, 5),
    ("influence", "circuit-tracer Influence", "#C62828", "-", "D", 2.2, 7),
    ("knockout_oracle", "Single-Knockout Oracle", "#37474F", ":", "P", 1.8, 6),
    ("direct", "|Direct Effect|", "#8D6E63", "--", "x", 1.4, 3),
    ("random", "Random", "#9E9E9E", ":", ".", 1.4, 2),
]


def load_test_margins():
    raw = subprocess.check_output(
        ["git", "-C", str(REPO), "show", "origin/exp/beyond-dirgine:artifacts/beyond-dirgine/faithfulness/margins.jsonl"],
        text=True,
    )
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    return [r for r in rows if r["split"] == "test"]


def compute_curves(rows):
    n = len(rows)
    clean = np.array([r["clean_margin"] for r in rows], dtype=np.float64)
    abs_clean = np.abs(clean)
    all_rem = np.array([r["margins"]["all_removed"] for r in rows], dtype=np.float64)

    stats = {}
    for key, *_ in SELECTORS:
        mae_m, mae_se = [], []
        faith_m, faith_se = [], []
        ratio_m, ratio_se = [], []
        pres_m = []
        for k in KS:
            if k == 0:
                kept = all_rem
                err = np.abs(clean - kept)
                f = np.maximum(0.0, 1.0 - err / abs_clean)
                rat = kept / clean
                pr = (kept > 0).astype(np.float64)
            elif key == "random":
                vals = np.array([r["margins"]["random"][str(k)] for r in rows], dtype=np.float64)  # (N, 3)
                err = np.abs(clean[:, None] - vals).mean(axis=1)
                f = np.maximum(0.0, 1.0 - np.abs(clean[:, None] - vals) / abs_clean[:, None]).mean(axis=1)
                rat = (vals / clean[:, None]).mean(axis=1)
                pr = (vals > 0).mean(axis=1)
            else:
                kept = np.array([r["margins"][key][str(k)] for r in rows], dtype=np.float64)
                err = np.abs(clean - kept)
                f = np.maximum(0.0, 1.0 - err / abs_clean)
                rat = kept / clean
                pr = (kept > 0).astype(np.float64)
            mae_m.append(float(err.mean()))
            mae_se.append(float(err.std(ddof=1) / np.sqrt(n)))
            faith_m.append(float(f.mean()))
            faith_se.append(float(f.std(ddof=1) / np.sqrt(n)))
            ratio_m.append(float(rat.mean()))
            ratio_se.append(float(rat.std(ddof=1) / np.sqrt(n)))
            pres_m.append(float(pr.mean() * 100.0))

        # Normalized trapezoid AUC over k in [0, 200]
        xs = np.array(KS, dtype=np.float64) / 200.0
        auc_faith = float(np.trapezoid(faith_m, xs))
        stats[key] = {
            "mae": mae_m,
            "mae_se": mae_se,
            "faith": faith_m,
            "faith_se": faith_se,
            "ratio": ratio_m,
            "ratio_se": ratio_se,
            "preserved": pres_m,
            "auc_faith_0_200": auc_faith,
        }
    return stats


def main():
    rows = load_test_margins()
    assert len(rows) == 714, f"Expected 714 test prompts, got {len(rows)}"
    stats = compute_curves(rows)

    # Print exact summary table
    print(f"Loaded {len(rows)} FP32 held-out test prompts.")
    print("\n--- MAE (logits, lower is better) ---")
    for key, label, *_ in SELECTORS:
        s = stats[key]
        vals = " | ".join(f"{v:.3f}" for v in s["mae"])
        print(f"{label:38s} | {vals} | FaithAUC[0..200]={s['auc_faith_0_200']:.3f}")
    print("\n--- Exact Faithfulness 1 - |m_clean - m_kept|/|m_clean| (higher is better) ---")
    for key, label, *_ in SELECTORS:
        s = stats[key]
        vals = " | ".join(f"{v:.3f}" for v in s["faith"])
        print(f"{label:38s} | {vals} | AUC={s['auc_faith_0_200']:.3f}")
    print("\n--- Preserved % (m_kept > 0) ---")
    for key, label, *_ in SELECTORS:
        s = stats[key]
        vals = " | ".join(f"{v:5.1f}%" for v in s["preserved"])
        print(f"{label:38s} | {vals}")

    # Save exact summary JSON
    out_json = REPO / "artifacts" / "gnn-faithfulness" / "aq2_dirgatv2_summary.json"
    with open(out_json, "w") as f:
        json.dump({"n_test_prompts": len(rows), "ks": KS, "stats": stats}, f, indent=2)

    # Plot clean 3-panel publication figure
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel A: Margin MAE (lower is better)
    ax = axes[0]
    for key, label, color, ls, mk, lw, zo in SELECTORS:
        s = stats[key]
        y = np.array(s["mae"])
        se = np.array(s["mae_se"])
        ax.plot(KS, y, label=label, color=color, linestyle=ls, marker=mk,
                linewidth=lw, markersize=5.5 if lw > 2 else 4.5, zorder=zo)
        if key in ("dirgat_noid", "influence"):
            ax.fill_between(KS, y - 1.96 * se, y + 1.96 * se, color=color, alpha=0.11, zorder=zo - 1)
    ax.set_title("(a) Logit-Gap MAE  (↓ lower is better)", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xlabel("Kept Circuit Size k (of 1,000 nodes)", fontsize=10)
    ax.set_ylabel("|m_clean − m_kept|  (logits)", fontsize=10)
    ax.set_xticks(KS)
    ax.set_ylim(0.55, 2.82)
    ax.annotate(
        "Inductive DirGATv2 #1\nat k=50 (1.566) & k=100 (1.209)\n(beats Influence & +ID models!)",
        xy=(100, stats["dirgat_noid"]["mae"][4]),
        xytext=(58, 0.72),
        fontsize=8.3,
        fontweight="bold",
        color="#1B5E20",
        bbox=dict(boxstyle="round,pad=0.3", fc="#E8F5E9", ec="#2E7D32", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#1B5E20", lw=1.2, connectionstyle="arc3,rad=-0.15"),
        zorder=15,
    )

    # Panel B: Exact Normalized Faithfulness (higher is better)
    ax = axes[1]
    for key, label, color, ls, mk, lw, zo in SELECTORS:
        s = stats[key]
        y = np.array(s["faith"])
        se = np.array(s["faith_se"])
        ax.plot(KS, y, label=label, color=color, linestyle=ls, marker=mk,
                linewidth=lw, markersize=5.5 if lw > 2 else 4.5, zorder=zo)
        if key in ("dirgat_noid", "influence"):
            ax.fill_between(KS, y - 1.96 * se, y + 1.96 * se, color=color, alpha=0.11, zorder=zo - 1)
    ax.set_title("(b) Exact Faithfulness  (↑ higher is better)", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xlabel("Kept Circuit Size k (of 1,000 nodes)", fontsize=10)
    ax.set_ylabel("1 − |m_clean − m_kept| / |m_clean|", fontsize=10)
    ax.set_xticks(KS)
    ax.set_ylim(0.42, 0.87)
    ax.annotate(
        "k ≤ 25 dip (AQ4):\nall single-node rankers\n(incl. Oracle) trail Influence",
        xy=(10, stats["influence"]["faith"][1]),
        xytext=(36, 0.455),
        fontsize=8.0,
        color="#8E0000",
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFEBEE", ec="#C62828", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#C62828", lw=1.1, connectionstyle="arc3,rad=-0.15"),
        zorder=15,
    )

    # Panel C: Retained Margin Ratio (m_kept / m_clean)
    ax = axes[2]
    ax.axhline(1.0, color="#616161", linestyle="--", linewidth=1.0, alpha=0.7, label="Unpruned model (1.0)")
    for key, label, color, ls, mk, lw, zo in SELECTORS:
        s = stats[key]
        y = np.array(s["ratio"])
        ax.plot(KS, y, label=label, color=color, linestyle=ls, marker=mk,
                linewidth=lw, markersize=5.5 if lw > 2 else 4.5, zorder=zo)
    ax.set_title("(c) Retained Margin Ratio  (closer to 1.0)", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xlabel("Kept Circuit Size k (of 1,000 nodes)", fontsize=10)
    ax.set_ylabel("Mean m_kept / m_clean", fontsize=10)
    ax.set_xticks(KS)
    ax.set_ylim(0.50, 1.03)
    ax.annotate(
        "k=200: 94.1% margin\n(100% answer preserved)",
        xy=(200, stats["dirgat_noid"]["ratio"][5]),
        xytext=(78, 0.96),
        fontsize=8.2,
        fontweight="bold",
        color="#1B5E20",
        bbox=dict(boxstyle="round,pad=0.25", fc="#E8F5E9", ec="#2E7D32", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#1B5E20", lw=1.1),
        zorder=15,
    )

    # Shared legend across bottom
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="#FAFAFA",
        edgecolor="#CFD8DC",
        fontsize=8.7,
        bbox_to_anchor=(0.5, -0.02),
    )

    fig.suptitle(
        "Real Joint Circuit Pruning Faithfulness in Gemma-3-1B (Strict FP32, 714 Held-Out Test Prompts)",
        fontsize=13.2,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0.09, 1, 0.95])

    for ext in ("png", "pdf"):
        out_path = OUT_DIR / f"fig7_aq2_faithfulness_dirgatv2.{ext}"
        fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
