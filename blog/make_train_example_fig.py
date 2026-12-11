#!/usr/bin/env python3
"""Render a super-intuitive, semantically labeled training-set attribution graph ('facts_01065'):
  "The currency of Japan is the" -> 'yen' vs. 'dollar' (clean logit gap m = +6.33).

Top row:
  (a) Unpruned attribution graph (1,000 candidate features, 360k+ raw edges / 15,595 GNN edges)
  (b) Linear attribution top-10 (circuit-tracer influence): ONLY 1/10 in true top-10 Wasted on generic 'The' chain
      and backed-up early 'Japan' / 'dollar' features.
  (c) Directed GINE pruned top-10 (ours): 6/10 in true top-10 (87% of top-10 |effect|) — cleanly recovers
      Japan entity routing + anti-dollar suppressors + currency-unit selector + Japanese calibration inhibitor

Bottom row:
  (d) Verified Gemma Scope 2 feature cards showing the exact max-activating corpus snippets and logit readouts.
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


def jitter_positions(feats, indices, seed=7):
    rng = np.random.default_rng(seed)
    pos, cell = {}, {}
    for i in indices:
        cell.setdefault((int(feats[i][1]), int(feats[i][0])), []).append(i)
    for (p, l), members in cell.items():
        n = len(members)
        if n == 1:
            pos[members[0]] = (float(p), float(l))
        else:
            span = min(0.36, 0.08 * np.sqrt(n))
            xs = rng.uniform(-span, span, size=n)
            ys = rng.uniform(-0.38, 0.38, size=n)
            for m_i, dx, dy in zip(members, xs, ys):
                pos[m_i] = (p + float(dx), l + float(dy))
    return pos


def spread_positions(feats, indices):
    pos, cell = {}, {}
    for i in indices:
        cell.setdefault((int(feats[i][1]), int(feats[i][0])), []).append(i)
    for (p, l), members in cell.items():
        n = len(members)
        span = min(0.36, 0.16 * (n - 1))
        offs = np.linspace(-span, span, n) if n > 1 else [0.0]
        for j, (i, o) in enumerate(zip(members, offs)):
            pos[i] = (p + float(o), l + (0.65 if j % 2 else 0.0) * (n > 1))
    return pos


def style_axes(ax, tokens, L, show_ylabel=False):
    clean_toks = ["<bos>" if i == 0 else t.strip() for i, t in enumerate(tokens)]
    ax.set_xlim(-0.7, len(tokens) - 0.15)
    ax.set_ylim(-1.7, L + 2.6)
    ax.set_xticks(range(len(tokens)), clean_toks, rotation=26, ha="right", fontsize=9.0, fontweight="bold")
    for idx, tick in enumerate(ax.get_xticklabels()):
        if idx == 2:
            tick.set_color("#b45309")  # 'currency'
        elif idx == 4:
            tick.set_color(TEAL)       # 'Japan'
        else:
            tick.set_color("#1e293b")
    ax.set_yticks(list(range(0, L, 5)) + [L + 1.5], [f"L{l}" for l in range(0, L, 5)] + ["out"], fontsize=8.2)
    if show_ylabel:
        ax.set_ylabel("Transformer Layer (0 → 25)", fontsize=9.8, fontweight="bold", color=NAVY)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.grid(axis="x", color="#f1f5f9", lw=0.8, zorder=0)
    ax.grid(axis="y", color="#f8fafc", lw=0.6, zorder=0)


def draw_unpruned(ax, d, norm, tokens):
    nF = len(d["effect"])
    L = int(d["n_layers"])
    T = len(tokens)
    feats = d["features"].numpy()
    eff = d["effect"].numpy()
    pos = jitter_positions(feats, range(nF), seed=7)
    out_xy = (T - 1, L + 1.5)

    for p in range(T):
        ax.scatter([p], [-1.0], s=36, marker="s", c="#cbd5e1", edgecolors="#64748b", linewidths=0.6, zorder=2)

    edge_list = []
    src_arr = d["edge_src"][:, :16].numpy()
    w_arr = d["edge_w"][:, :16].numpy()
    rows = d["edge_rows"].numpy()
    for r_idx, dst in enumerate(rows):
        dst = int(dst)
        if dst >= nF and dst != int(d["n_nodes"]) - 1:
            continue
        p_dst = out_xy if dst == int(d["n_nodes"]) - 1 else pos[dst]
        for s, w in zip(src_arr[r_idx], w_arr[r_idx]):
            s = int(s)
            if w == 0:
                continue
            if s < nF:
                p_src = pos[s]
            elif s >= nF + L * T and s < int(d["n_nodes"]) - 1:
                p_src = (s - (nF + L * T), -1.0)
            else:
                continue
            edge_list.append((abs(float(w)), p_src, p_dst, float(w)))

    edge_list.sort(key=lambda x: x[0], reverse=True)
    kept_edges = edge_list[:3500]
    wmax = kept_edges[0][0]
    for aw, a, b, w in reversed(kept_edges):
        ax.plot([a[0], b[0]], [a[1], b[1]],
                color=NAVY if w > 0 else ORANGE,
                alpha=0.07 + 0.25 * min(1.0, aw / (0.2 * wmax)),
                lw=0.35 + 0.8 * min(1.0, aw / wmax), zorder=1)

    order = np.argsort(np.abs(eff))
    xs = [pos[i][0] for i in order]
    ys = [pos[i][1] for i in order]
    cs = [CMAP(norm(eff[i])) for i in order]
    ax.scatter(xs, ys, s=23, c=cs, edgecolors="#334155", linewidths=0.25, alpha=0.88, zorder=3)

    ax.scatter([out_xy[0]], [out_xy[1]], s=175, marker="D", c=NAVY, zorder=4)
    ax.annotate("logit('yen') − logit('dollar')", out_xy, xytext=(-6, 7), textcoords="offset points",
                ha="right", fontsize=7.6, color=NAVY, fontweight="bold")

    ax.annotate("Uninterpretable hairball:\n1,000 unnamed features,\n~85% shift gap by < 1%",
                xy=(5.8, 12.0), xytext=(2.8, 22.8),
                ha="center", va="center", fontsize=7.5, fontweight="bold", color="#334155",
                arrowprops=dict(arrowstyle="->", color="#64748b", lw=1.0, connectionstyle="arc3,rad=-0.12"),
                bbox=dict(boxstyle="round,pad=0.28", fc="#f8fafc", ec="#94a3b8", lw=0.9), zorder=6)

    style_axes(ax, tokens, L, show_ylabel=True)
    raw_e = int(d["in_nnz"].sum()) // 1000
    gnn_e = int((d["edge_w"][:, :16] != 0).sum())
    ax.set_title(f"(a) Unpruned candidate graph\n1,000 features · {gnn_e:,} GNN edges ({raw_e}k raw)",
                 loc="left", fontsize=9.8, fontweight="bold", color=NAVY, pad=8)


def callout(ax, xy, text_xy, label, border_col, bg_col="#ffffff", rad=0.0):
    ax.annotate(
        label, xy=xy, xytext=text_xy, textcoords="data",
        ha="center", va="center", fontsize=7.0, fontweight="bold", color="#0f172a",
        arrowprops=dict(arrowstyle="-|>", color=border_col, lw=1.0, shrinkA=2, shrinkB=5,
                        connectionstyle=f"arc3,rad={rad}"),
        bbox=dict(boxstyle="round,pad=0.24", fc=bg_col, ec=border_col, lw=1.15),
        zorder=7
    )


def draw_pruned(ax, d, nodes, truth_set, title, subtitle, norm, tokens, mode):
    L = int(d["n_layers"])
    T = len(tokens)
    feats = d["features"].numpy()
    eff = d["effect"].numpy()
    pos = spread_positions(feats, nodes)
    out_xy = (T - 1, L + 1.5)

    for p in range(T):
        ax.scatter([p], [-1.0], s=32, marker="s", c="#e2e8f0", edgecolors="#94a3b8", linewidths=0.5, zorder=2)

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
            lw=0.6 + 2.2 * abs(w) / wmax,
            color=NAVY if w > 0 else ORANGE, alpha=0.46,
            ls="-" if w > 0 else "--",
            connectionstyle="arc3,rad=0.08", shrinkA=5, shrinkB=5, zorder=2
        ))

    for i in nodes:
        x, y = pos[i]
        in_truth = i in truth_set
        ax.scatter([x], [y], s=155 if in_truth else 108,
                   c=[CMAP(norm(eff[i]))],
                   edgecolors=NAVY if in_truth else "#64748b",
                   linewidths=2.3 if in_truth else 0.65, zorder=4)

    ax.scatter([out_xy[0]], [out_xy[1]], s=175, marker="D", c=NAVY, zorder=4)
    ax.annotate("logit('yen') − logit('dollar')", out_xy, xytext=(-6, 7), textcoords="offset points",
                ha="right", fontsize=7.6, color=NAVY, fontweight="bold")

    by_lpf = {(int(feats[i][0]), int(feats[i][1]), int(feats[i][2])): i for i in nodes}

    if mode == "influence":
        callout(ax, pos[by_lpf[(17, 6, 2236)]], (2.7, 22.8),
                "FALSE POSITIVE #1 (Ranked #1):\nL17 f2236 'dollar / exchange'\ndirect = −1.99, true KO = +0.22",
                border_col="#c2410c", bg_col="#fff7ed", rad=0.08)
        callout(ax, pos[by_lpf[(5, 4, 7866)]], (2.6, 12.2),
                "FALSE POSITIVE #2 (Backup):\nEarly 'Japan/Samurai' @ pos 4\nL5 f7866 & L3 f4398 (KO ≈ 0.04)",
                border_col="#c2410c", bg_col="#fff7ed", rad=-0.08)
        callout(ax, pos[by_lpf[(4, 1, 42)]], (2.05, 5.2),
                "FALSE POSITIVE #3:\n3 picks wasted on 'The' / BOS\n(L0 f1579, L3 f234, L4 f42)",
                border_col="#c2410c", bg_col="#fff7ed", rad=0.05)

    elif mode == "gnn":
        callout(ax, pos[by_lpf[(18, 6, 2263)]], (2.2, 7.6),
                "① 'Japan' country router\nL18 f2263 @ 'the' ('Yokohama / Japan')\nPromotes 'yen' (KO +0.86)",
                border_col=TEAL, bg_col="#f0fdfa", rad=0.08)
        callout(ax, pos[by_lpf[(23, 6, 544)]], (2.2, 14.2),
                "④ Counterbalancing inhibitor\nL23 f544 & L21 f3482 ('Japanese TV')\nCalibrates logit gap (KO −1.38)",
                border_col="#0e7490", bg_col="#ecfeff", rad=0.05)
        callout(ax, pos[by_lpf[(24, 6, 825)]], (2.2, 20.2),
                "② Anti-'$' / US-dollar suppressor\nL24 f825 ('99 cents / 20 euros')\nSuppresses '$' / 'dollar' (KO +0.51)",
                border_col="#9a3412", bg_col="#fff7ed", rad=0.04)
        callout(ax, pos[by_lpf[(25, 6, 3368)]], (2.2, 25.5),
                "③ Specific currency-unit writer\nL25 f3368 ('Indian Rupees / dollar')\nStrongest promoter (KO +2.05)",
                border_col="#9a3412", bg_col="#fff7ed", rad=0.02)

    style_axes(ax, tokens, L, show_ylabel=False)
    ax.set_title(f"{title}\n{subtitle}", loc="left", fontsize=9.8, fontweight="bold", color=NAVY, pad=8)


def draw_feature_cards(ax):
    ax.set_axis_off()
    ax.set_xlim(-0.10, 16.12)
    ax.set_ylim(0, 2.85)

    ax.text(0.0, 2.66,
            "(d) Verified Gemma Scope 2 feature meanings: how 'Japan' + 'currency' combine to output 'yen' over 'dollar'",
            fontsize=9.8, fontweight="bold", color=NAVY, ha="left", va="center")

    cards = [
        {
            "x": 0.0, "w": 3.04, "ec": TEAL, "fc": "#f0fdfa",
            "hdr": "① 'Japan' Router  (L18 f2263)",
            "loc": "Fires at final 'the'  |  KO = +0.86",
            "ex1": "• \"by Yokohama Minatom[irai] Railway\"",
            "ex2": "• \"and his father [Hiro]shi can\"",
            "log": "Top logits: +Japan, +Tsuk, +Hiro",
        },
        {
            "x": 3.22, "w": 3.04, "ec": "#c2410c", "fc": "#fff7ed",
            "hdr": "② Anti-Dollar Filter  (L24 f825)",
            "loc": "Fires at final 'the'  |  KO = +0.51",
            "ex1": "• \"priced at [9]9 cents\"",
            "ex2": "• \"for around 2[0] euros\"",
            "log": "Suppresses '$' / US-dollar rival",
        },
        {
            "x": 6.44, "w": 3.04, "ec": "#c2410c", "fc": "#fff7ed",
            "hdr": "③ Currency Writer  (L25 f3368)",
            "loc": "Ranked #1 by GNN (missed by Infl) | KO +2.05",
            "ex1": "• \"prices listed are in [Indian] Rupees\"",
            "ex2": "• \"brands. A [stronger] dollar can\"",
            "log": "Suppresses generic 'currency' → writes 'yen'",
        },
        {
            "x": 9.66, "w": 3.04, "ec": "#0e7490", "fc": "#ecfeff",
            "hdr": "④ Calibrating Brake  (L23 f544)",
            "loc": "Ranked #2 by GNN (missed by Infl) | KO −1.38",
            "ex1": "• \"was a staple [in] Japanese TV\"",
            "ex2": "• \"in Akiba[,] which has\"",
            "log": "Dampens −Japan / −Japanese (Fig 1c)",
        },
        {
            "x": 12.88, "w": 3.10, "ec": "#94a3b8", "fc": "#f8fafc",
            "hdr": "✗ Why Influence Gets 1/10",
            "loc": "Fooled by cancellation & early backups",
            "ex1": "• #1 pick L17 f2236 ('dollar'): dir −1.99,",
            "ex2": "  canceled downstream → true KO +0.22",
            "log": "• Early 'Japan' L5 f7866 backed up (KO +0.04)",
        },
    ]

    for c in cards:
        x, w = c["x"], c["w"]
        ax.add_patch(FancyBboxPatch(
            (x, 0.08), w, 2.34, boxstyle="round,pad=0.06,rounding_size=0.10",
            fc=c["fc"], ec=c["ec"], lw=1.35
        ))
        ax.text(x + 0.12, 2.18, c["hdr"], fontsize=7.55, fontweight="bold", color=NAVY, va="center")
        ax.text(x + 0.12, 1.82, c["loc"], fontsize=6.9, fontweight="bold", color=c["ec"], va="center")
        ax.plot([x + 0.10, x + w - 0.10], [1.60, 1.60], color="#cbd5e1", lw=0.7)
        ax.text(x + 0.12, 1.32, c["ex1"], fontsize=6.8, color="#1e293b", va="center")
        ax.text(x + 0.12, 0.94, c["ex2"], fontsize=6.8, color="#1e293b", va="center")
        ax.text(x + 0.12, 0.42, c["log"], fontsize=6.8, fontweight="bold", color="#334155", va="center")


def main():
    pid = "facts_01065"
    blob = torch.load(os.environ.get("ATTRGNN_GRAPHS", "data/graphs_k16.pt"), map_location="cpu", weights_only=False)
    assert blob["split"][pid] == "train"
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
        height_ratios=[2.35, 1.0],
        width_ratios=[1, 1, 1, 0.030],
        hspace=0.28, wspace=0.13,
        left=0.045, right=0.935, top=0.86, bottom=0.03
    )
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1], sharey=ax0)
    ax2 = fig.add_subplot(gs[0, 2], sharey=ax0)
    for ax in (ax1, ax2):
        plt.setp(ax.get_yticklabels(), visible=False)

    draw_unpruned(ax0, d, cnorm, tokens)

    hit_inf = len(set(infl_top) & set(truth))
    sh_inf = 100.0 * mag[infl_top].sum() / mag[truth].sum()
    draw_pruned(ax1, d, infl_top, set(truth),
                f"(b) Linear attribution top-{k} (influence)",
                f"Only {hit_inf}/{k} in true top-{k} · {sh_inf:.0f}% of top-{k} |effect|",
                cnorm, tokens, mode="influence")

    hit_gnn = len(set(gnn_top) & set(truth))
    sh_gnn = 100.0 * mag[gnn_top].sum() / mag[truth].sum()
    draw_pruned(ax2, d, gnn_top, set(truth),
                f"(c) Directed GINE pruned top-{k} (ours)",
                f"{hit_gnn}/{k} in true top-{k} · {sh_gnn:.0f}% of top-{k} |effect|",
                cnorm, tokens, mode="gnn")

    r = d["record"]
    fig.suptitle(
        f"Inside One Training Graph ({pid}):  \"{r['prompt']}\"   →   'yen' vs. 'dollar'  (clean logit gap m = +{float(d['m']):.2f})",
        x=0.045, y=0.965, ha="left", fontsize=12.0, fontweight="bold", color=NAVY
    )
    fig.text(
        0.045, 0.930,
        "Gemma-3-1B combines relation 'currency' (amber) + entity 'Japan' (teal) at the final token to predict 'yen' over 'dollar'. Thick dark rings = true FP32 knockout top-10.",
        ha="left", fontsize=9.3, color="#475569"
    )

    cax = fig.add_subplot(gs[0, 3])
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=cnorm, cmap=CMAP), cax=cax)
    cbar.set_label("Measured FP32 knockout (logits)\n(+) promotes 'yen'  |  (−) inhibits 'yen'", fontsize=8.2, color=NAVY)
    cbar.ax.tick_params(labelsize=7.5)

    ax1.legend(
        handles=[
            Line2D([], [], marker="o", ls="", mfc="white", mec=NAVY, mew=2.2, ms=7.2, label=f"True knockout top-{k}"),
            Line2D([], [], color=NAVY, lw=1.8, label="Positive edge (+)"),
            Line2D([], [], color=ORANGE, lw=1.8, ls="--", label="Inhibitory edge (−)"),
        ],
        loc="lower right", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#e2e8f0"
    )

    ax_cards = fig.add_subplot(gs[1, :])
    draw_feature_cards(ax_cards)

    out_png = OUT / "fig3_train_example.png"
    out_pdf = OUT / "fig3_train_example.pdf"
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"SAVED {out_png} | k={k}: inf={hit_inf}/{k} ({sh_inf:.1f}%), gnn={hit_gnn}/{k} ({sh_gnn:.1f}%)")


if __name__ == "__main__":
    main()
