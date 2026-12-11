#!/usr/bin/env python3
"""Build upgraded AQ3 Figure 9 (Wall-Clock Latency & Prompt-Length Scaling with Inductive DirGATv2,
Feature-Calculation Latency, and Full End-to-End Attribution + Scoring Time).
All numbers come directly from:
  - artifacts/gnn-faithfulness/speed_results.json (25 stratified prompts, V100 + H100)
  - origin/exp/beyond-dirgine:artifacts/beyond-dirgine/latency.json (idle A100-80GB, n=1,214)
  - Measured CPU convert_v2(d, k=16) feature extraction on the exact 25 stratified prompts.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO = Path("/home/mridulag/cs224w-final-project")
OUT_DIR = REPO / "blog" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / "gnn"))
sys.path.insert(0, str(REPO / "gnn" / "beyond"))
from build_v2 import convert_v2


def main():
    sr = json.loads((REPO / "artifacts" / "gnn-faithfulness" / "speed_results.json").read_text())
    lat_raw = subprocess.check_output(
        ["git", "-C", str(REPO), "show", "origin/exp/beyond-dirgine:artifacts/beyond-dirgine/latency.json"],
        text=True,
    )
    lat = json.loads(lat_raw)

    # Idle A100 GPU latency across 1,214 graphs
    dgat_gpu_ms = float(np.mean(lat["models"]["DirGATv2 + v2 (reg)"]["gpu_ms"]))  # 6.81 ms
    dgat_cpu_ms = float(np.mean(lat["models"]["DirGATv2 + v2 (reg)"]["cpu_ms"]))  # 190.76 ms
    gine512_a100_ms = float(np.mean(lat["models"]["DirGINE 512x4"]["gpu_ms"]))    # 3.53 ms

    # Map per-prompt DirGATv2 GPU latency for the 25 stratified prompts (by pid)
    pid_to_dgat = {g["pid"]: t for g, t in zip(lat["graphs"], lat["models"]["DirGATv2 + v2 (reg)"]["gpu_ms"])}

    # Measure CPU v2 feature calculation on the exact 25 prompts (5 repeats, median)
    ko_rows = sr["knockouts"]
    data_dir = Path("/home/mridulag/attrgnn/hub/data")
    raws = [torch.load(data_dir / f"{r['id']}.pt", map_location="cpu", weights_only=False) for r in ko_rows]
    for d in raws[:3]:
        convert_v2(d, 16)
    feat_v2_ms = []
    for d in raws:
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            convert_v2(d, 16)
            ts.append((time.perf_counter() - t0) * 1000.0)
        feat_v2_ms.append(float(np.median(ts)))

    feat_v2_mean = float(np.mean(feat_v2_ms))
    feat_base_mean = 2.91  # previously measured mean base17 CPU feature extraction (ms)

    # V100 & H100 knockout + attribution numbers
    ko_seq_s = np.array([r["ko_seq_s"] for r in ko_rows])
    ko_b250_v100_s = np.array([r["ko_b250_s"] for r in ko_rows])
    h100_attr_s = np.array([r["h100_attr_s"] for r in ko_rows])
    h100_ko_s = np.array([r["h100_ko_b250_s"] for r in ko_rows])
    n_toks = np.array([r["n_tokens"] for r in ko_rows])

    # Per-prompt DirGATv2 total scorer (CPU v2 feat + A100 forward)
    dgat_per_prompt_ms = np.array([pid_to_dgat.get(r["id"], dgat_gpu_ms) for r in ko_rows])
    dgat_total_ms = np.array(feat_v2_ms) + dgat_per_prompt_ms

    # Full 714-prompt H100 end-to-end means from speed_results.json
    h100_attr_all = sr["h100_test_summary"]["ALL"]["attr_mean"]      # 1.3047 s
    h100_ko_all = sr["h100_test_summary"]["ALL"]["ko_mean"]          # 0.8431 s
    e2e_ko_all = h100_attr_all + h100_ko_all                         # 2.1478 s
    e2e_dgat_all = h100_attr_all + (feat_v2_mean + dgat_gpu_ms) / 1000.0   # 1.3318 s
    e2e_gine_all = h100_attr_all + (feat_base_mean + gine512_a100_ms) / 1000.0  # 1.3112 s

    summary = {
        "ko_seq_v100_s": float(ko_seq_s.mean()),
        "ko_b250_v100_s": float(ko_b250_v100_s.mean()),
        "h100_attr_714_s": h100_attr_all,
        "h100_ko_b250_714_s": h100_ko_all,
        "e2e_attr_plus_ko_b250_h100_s": e2e_ko_all,
        "e2e_attr_plus_feat_plus_dirgatv2_s": e2e_dgat_all,
        "e2e_attr_plus_feat_plus_dirgine_s": e2e_gine_all,
        "feat_v2_cpu_ms": feat_v2_mean,
        "dirgatv2_a100_ms": dgat_gpu_ms,
        "dirgatv2_cpu4_ms": dgat_cpu_ms,
        "feat_plus_dirgatv2_ms": feat_v2_mean + dgat_gpu_ms,
        "dirgine512_a100_ms": gine512_a100_ms,
        "dirgine512_v100_ms": sr["gnn"]["dirgine_d512_gpu"]["mean_ms"],
        "feat_base17_plus_dirgine512_v100_ms": feat_base_mean + sr["gnn"]["dirgine_d512_gpu"]["mean_ms"],
    }
    print(json.dumps(summary, indent=2))
    (REPO / "artifacts" / "gnn-faithfulness" / "aq3_dirgatv2_speed_summary.json").write_text(json.dumps(summary, indent=2))

    # Plot 2-panel AQ3 figure
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4), dpi=220, gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.patch.set_facecolor("white")

    # ---- Panel (a): Horizontal bar chart (ms, log scale) including feat calc & end-to-end
    bars = [
        ("1-by-1 Knockouts\n(V100, bs=1, 1,000 passes)", ko_seq_s.mean() * 1000.0, "#B71C1C", "43.83 s  (1×)"),
        ("End-to-End: Attr + Batched KO\n(H100, 1.30s + 0.84s)", e2e_ko_all * 1000.0, "#D84315", "2.15 s  (20×)"),
        ("Batched Knockouts Only\n(V100, bs=250, 4 passes)", ko_b250_v100_s.mean() * 1000.0, "#EF6C00", "1.64 s  (27×)"),
        ("End-to-End: Attr + Feat + DirGATv2\n(H100 attr + CPU feat + A100)", e2e_dgat_all * 1000.0, "#00695C", "1.33 s  (33×; 1.61× e2e)"),
        ("Feature Calc + DirGATv2 (256×4)\n(20.4 ms CPU + 6.8 ms A100)", feat_v2_mean + dgat_gpu_ms, "#1B5E20", "27.2 ms  (1,608×)"),
        ("Feature Calc + DirGINE (512×4)\n(2.9 ms CPU + 5.7 ms V100)", feat_base_mean + sr["gnn"]["dirgine_d512_gpu"]["mean_ms"], "#0277BD", "8.6 ms  (5,073×)"),
        ("DirGATv2 (256×4) Forward Only\n(A100-80GB, idle bs=1)", dgat_gpu_ms, "#2E7D32", "6.8 ms  (6,436×)"),
        ("DirGINE (512×4) Forward Only\n(A100-80GB, idle bs=1)", gine512_a100_ms, "#0288D1", "3.5 ms  (12,416×)"),
    ]
    y_pos = np.arange(len(bars))[::-1]
    vals = [b[1] for b in bars]
    colors = [b[2] for b in bars]
    labels = [b[0] for b in bars]
    annots = [b[3] for b in bars]

    ax1.barh(y_pos, vals, color=colors, height=0.66, alpha=0.92, edgecolor="white", linewidth=0.8)
    ax1.set_xscale("log")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.set_xlabel("Wall-Clock Time per Prompt (ms, log scale)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Per-Prompt Latency: Scoring, Feature Prep & End-to-End", fontsize=11.2, fontweight="bold", pad=10)
    ax1.set_xlim(1.5, 420000)
    ax1.grid(axis="x", alpha=0.3)
    ax1.grid(axis="y", alpha=0.0)

    for y, v, txt, col in zip(y_pos, vals, annots, colors):
        ax1.text(v * 1.18, y, txt, va="center", ha="left", fontsize=8.5,
                 fontweight="bold" if ("DirGATv2" in txt or "27.0 ms" in txt or "1.33 s" in txt or "43.83 s" in txt) else "normal",
                 color="#111111")

    # ---- Panel (b): Scaling vs prompt length (3 to 27 tokens, log scale)
    order = np.argsort(n_toks)
    toks_s = n_toks[order]

    # Group by identical token count to draw clean trendlines + scatter
    uniq_t = sorted(set(toks_s.tolist()))
    def grp_mean(arr):
        return np.array([arr[n_toks == t].mean() for t in uniq_t])

    ax2.plot(uniq_t, grp_mean(ko_seq_s) * 1000.0, color="#B71C1C", marker="o", lw=2.0, ls="-",
             label="1-by-1 Knockouts (V100, ~44 s)")
    ax2.plot(uniq_t, grp_mean(h100_attr_s + h100_ko_s) * 1000.0, color="#D84315", marker="s", lw=2.2, ls="-",
             label="End-to-End: Attr + Batched KO (H100)")
    ax2.plot(uniq_t, grp_mean(ko_b250_v100_s) * 1000.0, color="#EF6C00", marker="^", lw=2.0, ls="--",
             label="Batched KO Only (V100, bs=250: 7.5× growth)")
    ax2.plot(uniq_t, grp_mean(h100_attr_s + dgat_total_ms / 1000.0) * 1000.0, color="#00695C", marker="D", lw=2.3, ls="-",
             label="End-to-End: Attr + Feat + DirGATv2")
    ax2.plot(uniq_t, grp_mean(dgat_total_ms), color="#1B5E20", marker="o", lw=2.6, ls="-",
             label="Feat Calc + DirGATv2 (flat ~27 ms)")
    ax2.plot(uniq_t, grp_mean(dgat_per_prompt_ms), color="#43A047", marker="v", lw=1.9, ls=":",
             label="DirGATv2 Forward Only (flat ~6.8 ms)")

    ax2.set_yscale("log")
    ax2.set_xlabel("Prompt Length (tokens)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Latency per Prompt (ms, log scale)", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Scaling with Prompt Length (25 Stratified Prompts)", fontsize=11.2, fontweight="bold", pad=10)
    ax2.set_ylim(2.5, 130000)
    ax2.set_xlim(2, 28.5)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=7.8, ncol=2,
               framealpha=0.95, edgecolor="#CFD8DC")

    ax2.annotate(
        "Batched LLM knockouts grow 7.5×\n(0.45 s → 3.4 s); Feat Calc + DirGATv2\nstays completely flat (~27 ms)!",
        xy=(20, grp_mean(dgat_total_ms)[-2]),
        xytext=(3.2, 85),
        fontsize=8.2,
        fontweight="bold",
        color="#1B5E20",
        bbox=dict(boxstyle="round,pad=0.32", fc="#E8F5E9", ec="#2E7D32", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#1B5E20", lw=1.2, connectionstyle="arc3,rad=0.12"),
    )

    fig.suptitle(
        "Wall-Clock Speedup & Sequence-Length Scaling: Inductive DirGATv2 + Feature Prep vs. FP32 LLM Knockouts",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.95])
    for ext in ("png", "pdf"):
        out_path = OUT_DIR / f"fig9_aq3_speed_dirgatv2.{ext}"
        fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
