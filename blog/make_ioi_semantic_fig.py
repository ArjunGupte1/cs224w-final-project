#!/usr/bin/env python3
"""Render a semantically labeled held-out IOI test circuit ('ioi_00995'):
  "While Michael and Tom were working at the store, Tom gave a basket to" -> 'Michael' vs. 'Tom' (m = +4.59).

Compares:
  (a) True FP32 knockout top-10 (ground truth)
  (b) Linear attribution top-10 (circuit-tracer influence: 4/10 correct — misses the repeated-subject S2 token)
  (c) Directed GINE pruned top-10 (ours: 7/10 correct — recovers the textbook IOI circuit: IO 'Michael' @ pos 2,
      S1 'Tom' @ pos 4, duplicate-name S2 'Tom' @ pos 11, and final-position name-routing/inhibition @ 'to')
  (d) Gemma Scope 2 feature cards proving the exact polarity flip of feature L16 f4257 between S1 'Tom' (-0.61)
      and repeated S2 'Tom' (+0.36, S-inhibition).
"""
import os
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gnn"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from milestone import NAVY, TEAL, ORANGE, CMAP
from visualize_circuit import load_model, score_all, topk

OUT = ROOT / "blog" / "figures"


def spread_positions(feats, indices):
    pos, cell = {}, {}
    for i in indices:
        cell.setdefault((int(feats[i][1]), int(feats[i][0])), []).append(i)
    for (p, l), members in cell.items():
        n = len(members)
        span = min(0.40, 0.18 * (n - 1))
        offs = np.linspace(-span, span, n) if n > 1 else [0.0]
        for j, (i, o) in enumerate(zip(members, offs)):
            pos[i] = (p + float(o), l + (0.65 if j % 2 else 0.0) * (n > 1))
    return pos


def style_axes(ax, tokens, L, show_ylabel=False):
    clean_toks = ["<bos>" if i == 0 else t.strip() for i, t in enumerate(tokens)]
    ax.set_xlim(-0.7, len(tokens) - 0.15)
    ax.set_ylim(-1.7, L + 2.6)
    ax.set_xticks(range(len(tokens)), clean_toks, rotation=42, ha="right", fontsize=7.6, fontweight="bold")
    for idx, tick in enumerate(ax.get_xticklabels()):
        if idx == 2:
            tick.set_color(TEAL)       # IO = Michael
        elif idx in (4, 11):
            tick.set_color("#b45309")  # S1 & S2 = Tom
        else:
            tick.set_color("#334155")
    ax.set_yticks(list(range(0, L, 5)) + [L + 1.5], [f"L{l}" for l in range(0, L, 5)] + ["out"], fontsize=8.0)
    if show_ylabel:
        ax.set_ylabel("Transformer Layer (0 → 25)", fontsize=9.6, fontweight="bold", color=NAVY)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.grid(axis="x", color="#f1f5f9", lw=0.7, zorder=0)
    ax.grid(axis="y", color="#f8fafc", lw=0.6, zorder=0)


def callout(ax, xy, text_xy, label, border_col, bg_col="#ffffff", rad=0.0):
    ax.annotate(
        label, xy=xy, xytext=text_xy, textcoords="data",
        ha="center", va="center", fontsize=6.9, fontweight="bold", color="#0f172a",
        arrowprops=dict(arrowstyle="-|>", color=border_col, lw=1.0, shrinkA=2, shrinkB=5,
                        connectionstyle=f"arc3,rad={rad}"),
        bbox=dict(boxstyle="round,pad=0.23", fc=bg_col, ec=border_col, lw=1.15),
        zorder=7
    )


def draw_panel(ax, d, nodes, truth_set, title, subtitle, norm, tokens, mode, show_ylabel=False):
    L = int(d["n_layers"])
    T = len(tokens)
    feats = d["features"].numpy()
    eff = d["effect"].numpy()
    pos = spread_positions(feats, nodes)
    out_xy = (T - 1, L + 1.5)

    for p in range(T):
        ax.scatter([p], [-1.0], s=26, marker="s", c="#e2e8f0", edgecolors="#94a3b8", linewidths=0.5, zorder=2)

    row_of = {int(r): j for j, r in enumerate(d["edge_rows"])}
    chosen = set(nodes)
    edges = []
    for t in nodes:
        j = row_of[t]
        for s, w in zip(d["edge_src"][j].tolist(), d["edge_w"][j].tolist()):
            if s in chosen and s != t and w != 0:
                edges.append((pos[s], pos[t], float(w)))
            elif s >= len(eff) + L * T and s < int(d["n_nodes"]) - 1 and w != 0:
                tok_p = s - (len(eff) + L * T)
                edges.append(((tok_p, -1.0), pos[t], float(w)))
    lr = d["logit_row"].numpy()
    for i in nodes:
        edges.append((pos[i], out_xy, float(lr[i])))

    wmax = max([abs(w) for *_, w in edges] or [1.0])
    for a, b, w in edges:
        if abs(w) < 0.025 * wmax:
            continue
        ax.add_patch(FancyArrowPatch(
            a, b, arrowstyle="-|>", mutation_scale=7.5,
            lw=0.6 + 2.1 * abs(w) / wmax,
            color=NAVY if w > 0 else ORANGE, alpha=0.45,
            ls="-" if w > 0 else "--",
            connectionstyle="arc3,rad=0.07", shrinkA=5, shrinkB=5, zorder=2
        ))

    for i in nodes:
        x, y = pos[i]
        in_truth = i in truth_set
        ax.scatter([x], [y], s=150 if in_truth else 105,
                   c=[CMAP(norm(eff[i]))],
                   edgecolors=NAVY if in_truth else "#64748b",
                   linewidths=2.3 if in_truth else 0.65, zorder=4)

    ax.scatter([out_xy[0]], [out_xy[1]], s=175, marker="D", c=NAVY, zorder=4)
    ax.annotate("Michael − Tom", out_xy, xytext=(-6, 7), textcoords="offset points",
                ha="right", fontsize=7.6, color=NAVY, fontweight="bold")

    # Find indices by (layer, pos, feat)
    by_lpf = {(int(feats[i][0]), int(feats[i][1]), int(feats[i][2])): i for i in nodes}

    if mode == "truth":
        callout(ax, pos[by_lpf[(16, 2, 6242)]], (6.8, 20.5),
                "IO Name ('Michael' @ pos 2)\nL16 f6242 (KO +0.48)",
                border_col=TEAL, bg_col="#f0fdfa", rad=-0.08)
        callout(ax, pos[by_lpf[(16, 4, 4257)]], (7.2, 11.2),
                "1st Subject S1 ('Tom' @ pos 4)\nL16 f4257 pushes 'Tom' (KO −0.61)",
                border_col="#0e7490", bg_col="#ecfeff", rad=0.08)
        callout(ax, pos[by_lpf[(16, 11, 4257)]], (9.5, 4.5),
                "Repeated S2 ('Tom' @ pos 11)\nSAME feature L16 f4257 triggers\nS-Inhibition → pushes 'Michael' (+0.36)",
                border_col="#9a3412", bg_col="#fff7ed", rad=-0.10)

    elif mode == "influence":
        # Highlight what Influence completely misses
        ax.annotate(
            "MISSES BOTH:\n• Zero nodes on repeated 'Tom' (pos 11)\n• Zero final-token name routers @ 'to'",
            xy=(11.0, 16.0), xytext=(9.6, 21.8),
            ha="center", va="center", fontsize=7.0, fontweight="bold", color="#991b1b",
            arrowprops=dict(arrowstyle="-|>", color="#dc2626", lw=1.1, ls="--"),
            bbox=dict(boxstyle="round,pad=0.26", fc="#fef2f2", ec="#dc2626", lw=1.2), zorder=7
        )
        callout(ax, pos[by_lpf[(7, 1, 274)]], (6.8, 6.2),
                "5 of top-10 wasted on\nsentence-start 'While' chain\n(L0, L3, L4, L7, L9 @ pos 1)",
                border_col="#c2410c", bg_col="#fff7ed", rad=0.06)
        callout(ax, pos[by_lpf[(16, 2, 394)]], (7.5, 13.5),
                "Redundant 'Michael' backup\nL16 f394 (dir +0.78, true KO ≈ 0.00)",
                border_col="#c2410c", bg_col="#fff7ed", rad=-0.06)

    elif mode == "gnn":
        callout(ax, pos[by_lpf[(16, 2, 6242)]], (6.3, 21.6),
                "① IO Name ('Michael' @ pos 2)\nL16 f6242 (KO +0.48)",
                border_col=TEAL, bg_col="#f0fdfa", rad=-0.08)
        callout(ax, pos[by_lpf[(16, 4, 4257)]], (6.8, 12.0),
                "② S1 ('Tom' @ pos 4)\nL16 f4257 (KO −0.61)",
                border_col="#0e7490", bg_col="#ecfeff", rad=0.06)
        callout(ax, pos[by_lpf[(16, 11, 4257)]], (8.8, 4.6),
                "③ Duplicate S2 ('Tom' @ pos 11)\nL16 f4257 → S-Inhibition (KO +0.36)",
                border_col="#9a3412", bg_col="#fff7ed", rad=-0.08)
        callout(ax, pos[by_lpf[(25, 15, 3540)]], (9.8, 25.4),
                "④ Name-Mover & Inhibitors @ 'to'\nL25 f3540 (+0.56), f11418 (−0.95), f434 (−0.84)",
                border_col=NAVY, bg_col="#f8fafc", rad=0.04)

    style_axes(ax, tokens, L, show_ylabel=show_ylabel)
    ax.set_title(f"{title}\n{subtitle}", loc="left", fontsize=9.8, fontweight="bold", color=NAVY, pad=8)


def draw_ioi_cards(ax):
    ax.set_axis_off()
    ax.set_xlim(-0.10, 16.12)
    ax.set_ylim(0, 2.75)

    ax.text(0.0, 2.56,
            "(d) Why the GNN's pruned circuit makes complete mechanistic sense (verified Gemma Scope 2 feature cards)",
            fontsize=9.8, fontweight="bold", color=NAVY, ha="left", va="center")

    cards = [
        {
            "x": 0.0, "w": 3.85, "ec": TEAL, "fc": "#f0fdfa",
            "hdr": "① IO Name Detector: L16 f6242 @ 'Michael' (pos 2)",
            "loc": "True KO = +0.48 logits  (GNN #5, Influence #2)",
            "ex1": "• Max-act corpus: \"[Michael] 'Me...'\", \"([Michael] Jackson)\"",
            "ex2": "• Removing 'Michael' at pos 2 directly drops the answer logit;",
            "log": "Influence wastes picks on L16 f394 backup (KO = 0.00)",
        },
        {
            "x": 4.05, "w": 4.55, "ec": "#c2410c", "fc": "#fff7ed",
            "hdr": "② & ③ Same 'Tom' Feature (L16 f4257) Flips Role from S1 → S2",
            "loc": "Pos 4 ('Tom' S1): KO = −0.61   vs.   Pos 11 ('Tom' S2): KO = +0.36",
            "ex1": "• Max-act corpus: \"a [Tom] Chapman style\", \"at [Tom]sk State\"",
            "ex2": "• At 1st 'Tom' (pos 4), it promotes 'Tom' (−0.61). At 2nd 'Tom' (pos 11),",
            "log": "triggers S-Inhibition (+0.36) Influence misses pos 11",
        },
        {
            "x": 8.80, "w": 3.65, "ec": "#0e7490", "fc": "#ecfeff",
            "hdr": "④ Output Name-Mover & Brakes @ 'to' (pos 15)",
            "loc": "L25 f3540 (+0.56), f11418 (−0.95), f434 (−0.84)",
            "ex1": "• f3540 suppresses rival male names (−Dave, −Jim → +0.56)",
            "ex2": "• f11418 (−Mi) & f434 (−Michael) calibrate confidence",
            "log": "GNN catches all 3; Influence catches 0/10 at 'to'",
        },
        {
            "x": 12.65, "w": 3.35, "ec": "#94a3b8", "fc": "#f8fafc",
            "hdr": "✗ Why Linear Influence Fails (4/10)",
            "loc": "Spends 5 picks on 'While' + 3 backups on pos 2",
            "ex1": "• L0 f136, L3 f234, L4 f42, L7 f274, L9 f477 @ 'While'",
            "ex2": "• L0 f1778 (+0.05) & L16 f394 (0.00) @ 'Michael'",
            "log": "Result: misses S2 ('Tom' @ 11) AND output ('to' @ 15)",
        },
    ]

    for c in cards:
        x, w = c["x"], c["w"]
        ax.add_patch(FancyBboxPatch(
            (x, 0.08), w, 2.24, boxstyle="round,pad=0.06,rounding_size=0.10",
            fc=c["fc"], ec=c["ec"], lw=1.35
        ))
        ax.text(x + 0.12, 2.08, c["hdr"], fontsize=7.5, fontweight="bold", color=NAVY, va="center")
        ax.text(x + 0.12, 1.73, c["loc"], fontsize=6.95, fontweight="bold", color=c["ec"], va="center")
        ax.plot([x + 0.10, x + w - 0.10], [1.52, 1.52], color="#cbd5e1", lw=0.7)
        ax.text(x + 0.12, 1.24, c["ex1"], fontsize=6.75, color="#1e293b", va="center")
        ax.text(x + 0.12, 0.88, c["ex2"], fontsize=6.75, color="#1e293b", va="center")
        ax.text(x + 0.12, 0.40, c["log"], fontsize=6.8, fontweight="bold", color="#334155", va="center")


def main():
    pid = "ioi_00995"
    blob = torch.load(os.environ.get("ATTRGNN_GRAPHS", "data/graphs_k16.pt"), map_location="cpu", weights_only=False)
    assert blob["split"][pid] == "test"
    g = next(x for x in blob["graphs"] if x.pid == pid)
    d = torch.load(os.path.join(os.environ.get("ATTRGNN_DATA_DIR", "data/hf/data"), f"{pid}.pt"), map_location="cpu", weights_only=False)
    model, norm_stats = load_model(str(ROOT / "artifacts/rq3-architectures/long_dirgine_lam0.75_seed0.pt"), blob, 32, 4)
    gnn_scores = score_all(model, norm_stats, [g])[pid]

    tok = AutoTokenizer.from_pretrained("unsloth/gemma-3-1b-pt")
    tokens = [tok.decode([int(t)]) for t in d["tokens"]]

    k = 10
    eff = d["effect"].numpy()
    mag = np.abs(eff)
    truth = topk(mag, k)
    infl_top = topk(d["influence"].numpy(), k)
    gnn_top = topk(gnn_scores, k)

    vmax = float(mag[truth].max())
    cnorm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    fig = plt.figure(figsize=(16.2, 8.8), dpi=200)
    gs = fig.add_gridspec(
        2, 4,
        height_ratios=[2.35, 0.98],
        width_ratios=[1, 1, 1, 0.030],
        hspace=0.30, wspace=0.12,
        left=0.045, right=0.935, top=0.86, bottom=0.03
    )
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1], sharey=ax0)
    ax2 = fig.add_subplot(gs[0, 2], sharey=ax0)
    for ax in (ax1, ax2):
        plt.setp(ax.get_yticklabels(), visible=False)

    draw_panel(ax0, d, truth, set(truth),
               f"(a) Ground-truth knockout top-{k}",
               "10/10 true causal nodes (requires 1,000 LLM passes)",
               cnorm, tokens, mode="truth", show_ylabel=True)

    hit_inf = len(set(infl_top) & set(truth))
    sh_inf = 100.0 * mag[infl_top].sum() / mag[truth].sum()
    draw_panel(ax1, d, infl_top, set(truth),
               f"(b) Linear attribution top-{k} (influence)",
               f"{hit_inf}/{k} correct · {sh_inf:.0f}% of top-{k} |effect| (misses S2 'Tom')",
               cnorm, tokens, mode="influence")

    hit_gnn = len(set(gnn_top) & set(truth))
    sh_gnn = 100.0 * mag[gnn_top].sum() / mag[truth].sum()
    draw_panel(ax2, d, gnn_top, set(truth),
               f"(c) Directed GINE pruned top-{k} (ours, 2 ms)",
               f"{hit_gnn}/{k} correct · {sh_gnn:.0f}% of top-{k} |effect| (full IOI circuit)",
               cnorm, tokens, mode="gnn")

    r = d["record"]
    fig.suptitle(
        f"Held-Out Test IOI Circuit ({pid}):  \"{r['prompt']}\"   →   'Michael' vs. 'Tom'  (clean gap m = +{float(d['m']):.2f})",
        x=0.045, y=0.965, ha="left", fontsize=11.8, fontweight="bold", color=NAVY
    )
    fig.text(
        0.045, 0.930,
        "Textbook Indirect Object Identification (Wang et al. 2023): detect repeated subject S2 ('Tom' @ pos 11, amber) to inhibit 'Tom' and output IO 'Michael' (teal).",
        ha="left", fontsize=9.2, color="#475569"
    )

    cax = fig.add_subplot(gs[0, 3])
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=cnorm, cmap=CMAP), cax=cax)
    cbar.set_label("Measured FP32 knockout (logits)\n(+) promotes 'Michael'  |  (−) promotes 'Tom' / inhibits 'Michael'", fontsize=8.0, color=NAVY)
    cbar.ax.tick_params(labelsize=7.5)

    ax1.legend(
        handles=[
            Line2D([], [], marker="o", ls="", mfc="white", mec=NAVY, mew=2.2, ms=7.2, label=f"True knockout top-{k}"),
            Line2D([], [], color=NAVY, lw=1.8, label="Positive edge (+)"),
            Line2D([], [], color=ORANGE, lw=1.8, ls="--", label="Inhibitory edge (−)"),
        ],
        loc="lower right", fontsize=7.1, frameon=True, facecolor="white", edgecolor="#e2e8f0"
    )

    ax_cards = fig.add_subplot(gs[1, :])
    draw_ioi_cards(ax_cards)

    out_png = OUT / "fig10_test_ioi_circuit.png"
    out_pdf = OUT / "fig10_test_ioi_circuit.pdf"
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"SAVED {out_png} | inf={hit_inf}/{k} ({sh_inf:.1f}%), gnn={hit_gnn}/{k} ({sh_gnn:.1f}%)")


if __name__ == "__main__":
    main()
