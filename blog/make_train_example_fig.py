#!/usr/bin/env python3
"""Render a self-explanatory, semantically labeled training-set attribution graph ('sva_00221'):
  "The old men that the client saw" -> 'were' vs. 'was' (clean logit gap m = +2.62).

Top row:
  (a) Unpruned attribution graph (1,000 candidate features, 394k raw edges / 15,621 GNN edges)
  (b) Linear attribution top-15 (circuit-tracer influence): trapped in genericBOS/'The' chain
  (c) Directed GINE pruned top-15 (ours): isolates the actual linguistic SVA circuit with human-readable labels!

Bottom row:
  (d) Verified Gemma Scope 2 feature cards (max-activating corpus snippets + direct logit push + measured FP32 knockout)
      showing concrete evidence for what each labeled node actually represents inside Gemma-3-1B.
"""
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
from milestone import NAVY, TEAL, ORANGE, GRAY, CMAP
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
        span = min(0.34, 0.15 * (n - 1))
        offs = np.linspace(-span, span, n) if n > 1 else [0.0]
        for j, (i, o) in enumerate(zip(members, offs)):
            pos[i] = (p + float(o), l + (0.6 if j % 2 else 0.0) * (n > 1))
    return pos


def style_axes(ax, tokens, L, show_ylabel=False):
    clean_toks = ["<bos>" if i == 0 else t.strip() for i, t in enumerate(tokens)]
    ax.set_xlim(-0.75, len(tokens) - 0.15)
    ax.set_ylim(-1.7, L + 2.6)
    ax.set_xticks(range(len(tokens)), clean_toks, rotation=28, ha="right", fontsize=8.8, fontweight="bold")
    for idx, tick in enumerate(ax.get_xticklabels()):
        if idx == 3:
            tick.set_color(TEAL)
        elif idx == 6:
            tick.set_color("#b45309")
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
    ax.scatter(xs, ys, s=22, c=cs, edgecolors="#334155", linewidths=0.25, alpha=0.88, zorder=3)

    ax.scatter([out_xy[0]], [out_xy[1]], s=175, marker="D", c=NAVY, zorder=4)
    ax.annotate("logit('were') − logit('was')", out_xy, xytext=(-6, 7), textcoords="offset points",
                ha="right", fontsize=7.6, color=NAVY, fontweight="bold")

    # Callout explaining why unpruned is unreadable
    ax.annotate("Uninterpretable hairball:\n1,000 unnamed features,\n~80% shift gap by < 1%",
                xy=(6.7, 13.0), xytext=(3.65, 22.8),
                ha="center", va="center", fontsize=7.5, fontweight="bold", color="#334155",
                arrowprops=dict(arrowstyle="->", color="#64748b", lw=1.0, connectionstyle="arc3,rad=-0.12"),
                bbox=dict(boxstyle="round,pad=0.28", fc="#f8fafc", ec="#94a3b8", lw=0.9), zorder=6)

    style_axes(ax, tokens, L, show_ylabel=True)
    ax.set_title("(a) Unpruned candidate graph\n1,000 features · 15,621 GNN edges (394k raw)",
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
    ax.annotate("logit('were') − logit('was')", out_xy, xytext=(-6, 7), textcoords="offset points",
                ha="right", fontsize=7.6, color=NAVY, fontweight="bold")

    if mode == "influence":
        # Highlight the TWO specific attribution failure modes on real nodes!
        # 1) Early 'The' chain (idx 111 L3@The, idx 1 L0@The, idx 249 L7@The)
        callout(ax, pos[249], (3.4, 5.2),
                "FALSE POSITIVE #1 (9 of top-15!):\nSentence-start 'The' / BOS chain\n(L0–L9 @ 'The', true KO ≈ 0.01–0.13)",
                border_col="#c2410c", bg_col="#fff7ed", rad=-0.10)
        # 2) Backup-masked L24 f453 on 'saw' (huge direct -1.77, small KO -0.18!)
        callout(ax, pos[981], (3.35, 23.3),
                "FALSE POSITIVE #2 (Backup!):\nL24 f453 plural suppressor\ndirect edge = −1.77, true KO = −0.18",
                border_col="#c2410c", bg_col="#fff7ed", rad=0.08)
        # 3) What it did catch on 'men'
        callout(ax, pos[583], (3.55, 13.0),
                "Plural noun detector\nL14 f1751 @ 'men' (+0.19)",
                border_col=TEAL, bg_col="#f0fdfa", rad=0.05)

    elif mode == "gnn":
        # Attach concrete, human-readable linguistic meaning to every stage of the SVA circuit!
        callout(ax, pos[818], (1.05, 22.8),
                "① Plural subject stack @ 'men'\nL14 f1751 · L16 f1086 · L18 f4294\n('banks/features', KO +0.23)",
                border_col=TEAL, bg_col="#f0fdfa", rad=-0.10)
        callout(ax, pos[407], (1.45, 11.2),
                "② Clause bridge @ 'that'\nL11 f5404 (routes plural\nacross 'client', KO +0.31)",
                border_col=TEAL, bg_col="#f0fdfa", rad=0.05)
        callout(ax, pos[752], (5.05, 14.2),
                "③ Plural verb promoter\nL16 f4744 @ 'saw'\n(+are/−was, KO +0.73)",
                border_col="#9a3412", bg_col="#fff7ed", rad=0.0)
        callout(ax, pos[932], (5.05, 19.6),
                "④ Past-plural 'were' writer\nL21 f2338 @ 'saw'\n(+were/−was, KO +0.87)",
                border_col="#9a3412", bg_col="#fff7ed", rad=0.0)
        callout(ax, pos[996], (4.45, 25.6),
                "⑤ Counterbalancing inhibitor\nL25 f8771 @ 'saw'\n(suppresses 'were', KO −1.16)",
                border_col="#0e7490", bg_col="#ecfeff", rad=0.0)

    style_axes(ax, tokens, L, show_ylabel=False)
    ax.set_title(f"{title}\n{subtitle}", loc="left", fontsize=9.8, fontweight="bold", color=NAVY, pad=8)


def draw_feature_cards(ax):
    ax.set_axis_off()
    ax.set_xlim(-0.10, 16.12)
    ax.set_ylim(0, 2.85)

    ax.text(0.0, 2.66,
            "(d) How we know what each node means: Gemma Scope 2 feature cards (top-activating corpus snippets & unembedding readout)",
            fontsize=9.8, fontweight="bold", color=NAVY, ha="left", va="center")

    cards = [
        {
            "x": 0.0, "w": 3.04, "ec": TEAL, "fc": "#f0fdfa",
            "hdr": "① Plural Subject  (L14 f1751, L16 f1086)",
            "loc": "Fires at token 3 ('men')  |  KO = +0.23",
            "ex1": "• \"The major [banks] also issued...\"",
            "ex2": "• \"Its [features] include unlimited...\"",
            "log": "Pushes: +are, +were  |  −was, −is",
        },
        {
            "x": 3.22, "w": 3.04, "ec": TEAL, "fc": "#f0fdfa",
            "hdr": "② Clause Bridge  (L11 f5404)",
            "loc": "Fires at token 4 ('that')  |  KO = +0.31",
            "ex1": "• \"The reports [of] this aggregate...\"",
            "ex2": "• \"the demands [of] currencies have\"",
            "log": "Carries plural across singular 'client'",
        },
        {
            "x": 6.44, "w": 3.04, "ec": "#c2410c", "fc": "#fff7ed",
            "hdr": "④ 'were' Writer  (L21 f2338)",
            "loc": "Fires at token 7 ('saw')  |  KO = +0.87",
            "ex1": "• \"the next day [you] were designing\"",
            "ex2": "• \"that night we knew [we] had to\"",
            "log": "Pushes: +were, +WERE  |  −was",
        },
        {
            "x": 9.66, "w": 3.04, "ec": "#0e7490", "fc": "#ecfeff",
            "hdr": "⑤ 'were' Inhibitor  (L25 f8771)",
            "loc": "Fires at token 7 ('saw')  |  KO = −1.16",
            "ex1": "• \"exhausted New [Yorkers] and...\"",
            "ex2": "• \"compet[ences] were presented\"",
            "log": "Dampens: −were, −WERE (Fig 1c!)",
        },
        {
            "x": 12.88, "w": 3.10, "ec": "#94a3b8", "fc": "#f8fafc",
            "hdr": "✗ Attribution Trap  (L24 f453 & L3 f234)",
            "loc": "Ranked #1 & #7 by Influence, dropped by GNN",
            "ex1": "• L3 f234 @ 'The': fires on '<bos>[1]01' (KO +0.13)",
            "ex2": "• L24 f453 @ 'saw': backed up by L25 f8771!",
            "log": "Direct = −1.77, but true KO = only −0.18",
        },
    ]

    for c in cards:
        x, w = c["x"], c["w"]
        ax.add_patch(FancyBboxPatch(
            (x, 0.08), w, 2.34, boxstyle="round,pad=0.06,rounding_size=0.10",
            fc=c["fc"], ec=c["ec"], lw=1.35
        ))
        ax.text(x + 0.12, 2.18, c["hdr"], fontsize=7.6, fontweight="bold", color=NAVY, va="center")
        ax.text(x + 0.12, 1.82, c["loc"], fontsize=7.0, fontweight="bold", color=c["ec"], va="center")
        ax.plot([x + 0.10, x + w - 0.10], [1.60, 1.60], color="#cbd5e1", lw=0.7)
        ax.text(x + 0.12, 1.32, c["ex1"], fontsize=6.85, color="#1e293b", va="center", family="DejaVu Sans")
        ax.text(x + 0.12, 0.94, c["ex2"], fontsize=6.85, color="#1e293b", va="center", family="DejaVu Sans")
        ax.text(x + 0.12, 0.42, c["log"], fontsize=6.85, fontweight="bold", color="#334155", va="center")


def main():
    pid = "sva_00221"
    blob = torch.load("/home/mridulag/attrgnn/gnn/graphs_k16.pt", map_location="cpu", weights_only=False)
    assert blob["split"][pid] == "train"
    g = next(x for x in blob["graphs"] if x.pid == pid)
    d = torch.load(f"/home/mridulag/attrgnn/hub/data/{pid}.pt", map_location="cpu", weights_only=False)
    model, norm_stats = load_model(str(ROOT / "artifacts/gnn-next/long_dirgine_lam0.75_seed0.pt"), blob, 32, 4)
    gnn_scores = score_all(model, norm_stats, [g])[pid]

    tok = AutoTokenizer.from_pretrained("unsloth/gemma-3-1b-pt")
    tokens = [tok.decode([int(t)]) for t in d["tokens"]]

    k = 15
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
                f"{hit_inf}/{k} in true top-{k} · {sh_inf:.0f}% of top-{k} |effect|",
                cnorm, tokens, mode="influence")

    hit_gnn = len(set(gnn_top) & set(truth))
    sh_gnn = 100.0 * mag[gnn_top].sum() / mag[truth].sum()
    draw_pruned(ax2, d, gnn_top, set(truth),
                f"(c) Directed GINE pruned top-{k} (ours)",
                f"{hit_gnn}/{k} in true top-{k} · {sh_gnn:.0f}% of top-{k} |effect|",
                cnorm, tokens, mode="gnn")

    r = d["record"]
    fig.suptitle(
        f"Inside One Training Graph ({pid}):  \"{r['prompt']}\"   →   'were' vs. 'was'  (clean logit gap m = +{float(d['m']):.2f})",
        x=0.045, y=0.965, ha="left", fontsize=12.0, fontweight="bold", color=NAVY
    )
    fig.text(
        0.045, 0.930,
        "Gemma-3-1B must route plural number from subject 'men' (teal) across singular distractor 'client' (amber) to 'saw'. Thick dark rings = true FP32 knockout top-15.",
        ha="left", fontsize=9.3, color="#475569"
    )

    cax = fig.add_subplot(gs[0, 3])
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=cnorm, cmap=CMAP), cax=cax)
    cbar.set_label("Measured FP32 knockout (logits)\n(+) promotes 'were'  |  (−) inhibits 'were'", fontsize=8.2, color=NAVY)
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

    out_png = OUT / "fig2_train_unpruned_vs_pruned.png"
    out_pdf = OUT / "fig2_train_unpruned_vs_pruned.pdf"
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"SAVED {out_png} | k={k}: inf={hit_inf}/{k} ({sh_inf:.1f}%), gnn={hit_gnn}/{k} ({sh_gnn:.1f}%)")


if __name__ == "__main__":
    main()
