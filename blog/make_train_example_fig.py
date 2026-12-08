#!/usr/bin/env python3
"""Render a concrete training-set prompt ('sva_00221') comparing:
  (a) Unpruned candidate attribution graph (all 1,000 feature nodes, 208 error nodes, 8 token nodes,
      1 output node = 1,217 nodes; 126,184 total nonzero edges / 15,621 k=16 message-passing edges)
  (b) Pruned top-20 circuit by circuit-tracer Influence (6/20 true top-20)
  (c) Pruned top-20 circuit by our Directed GINE (11/20 true top-20)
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
from matplotlib.patches import FancyArrowPatch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gnn"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from milestone import NAVY, TEAL, ORANGE, GRAY, CMAP
from visualize_circuit import load_model, score_all, topk

OUT = ROOT / "blog" / "figures"


def jitter_positions(feats, indices, seed=0):
    rng = np.random.default_rng(seed)
    pos, cell = {}, {}
    for i in indices:
        cell.setdefault((int(feats[i][1]), int(feats[i][0])), []).append(i)
    for (p, l), members in cell.items():
        n = len(members)
        if n == 1:
            pos[members[0]] = (float(p), float(l))
        else:
            # compact deterministic grid/jitter inside cell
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
        span = min(0.38, 0.16 * (n - 1))
        offs = np.linspace(-span, span, n) if n > 1 else [0.0]
        for j, (i, o) in enumerate(zip(members, offs)):
            pos[i] = (p + float(o), l + (0.65 if j % 2 else 0.0) * (n > 1))
    return pos


def style_axes(ax, tokens, L, show_ylabel=False):
    clean_toks = ["<bos>" if i == 0 else t.strip() for i, t in enumerate(tokens)]
    ax.set_xlim(-0.7, len(tokens) - 0.25)
    ax.set_ylim(-1.6, L + 2.5)
    ax.set_xticks(range(len(tokens)), clean_toks, rotation=32, ha="right", fontsize=8.5, fontweight="bold")
    # Highlight subject 'men' (idx 3) and singular attractor 'client' (idx 6)
    for idx, tick in enumerate(ax.get_xticklabels()):
        if idx == 3:
            tick.set_color(TEAL)
        elif idx == 6:
            tick.set_color("#b45309")
        else:
            tick.set_color("#1e293b")
    ax.set_yticks(list(range(0, L, 5)) + [L + 1.5], [f"L{l}" for l in range(0, L, 5)] + ["out"], fontsize=8)
    if show_ylabel:
        ax.set_ylabel("Transformer Layer (0 → 25)", fontsize=9.5, fontweight="bold", color=NAVY)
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

    # Draw token nodes along y = -1.0
    for p in range(T):
        ax.scatter([p], [-1.0], s=36, marker="s", c="#cbd5e1", edgecolors="#64748b", linewidths=0.6, zorder=2)

    # Draw top ~2,200 strongest attribution edges among features + to output so hairball is crisp and faithful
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

    # Draw all 1,000 feature nodes colored by true knockout effect
    xs = [pos[i][0] for i in range(nF)]
    ys = [pos[i][1] for i in range(nF)]
    order = np.argsort(np.abs(eff))
    xs = [xs[i] for i in order]
    ys = [ys[i] for i in order]
    cs = [CMAP(norm(eff[i])) for i in order]
    ax.scatter(xs, ys, s=22, c=cs, edgecolors="#334155", linewidths=0.25, alpha=0.88, zorder=3)

    ax.scatter([out_xy[0]], [out_xy[1]], s=170, marker="D", c=NAVY, zorder=4)
    ax.annotate("were − was", out_xy, xytext=(-6, 8), textcoords="offset points",
                ha="right", fontsize=7.8, color=NAVY, fontweight="bold")

    style_axes(ax, tokens, L, show_ylabel=True)
    total_nnz = int(d["in_nnz"].sum())
    ax.set_title("(a) Unpruned attribution graph\n1,000 feature nodes · 15,621 GNN edges (394k raw)",
                 loc="left", fontsize=9.8, fontweight="bold", color=NAVY, pad=8)


def draw_pruned(ax, d, nodes, truth_set, title, subtitle, norm, tokens, annotate_top=False):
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
            lw=0.55 + 2.2 * abs(w) / wmax,
            color=NAVY if w > 0 else ORANGE, alpha=0.45,
            ls="-" if w > 0 else "--",
            connectionstyle="arc3,rad=0.08", shrinkA=5, shrinkB=5, zorder=2
        ))

    for i in nodes:
        x, y = pos[i]
        in_truth = i in truth_set
        ax.scatter([x], [y], s=145 if in_truth else 105,
                   c=[CMAP(norm(eff[i]))],
                   edgecolors=NAVY if in_truth else "#64748b",
                   linewidths=2.2 if in_truth else 0.6, zorder=4)

    if annotate_top:
        # Label top 3 most impactful chosen nodes cleanly in open whitespace to the left of 'saw'
        top3 = sorted(nodes, key=lambda idx: abs(eff[idx]), reverse=True)[:3]
        targets_xy = [(4.55, 25.4), (4.55, 21.2), (4.55, 16.0)]
        for idx, txy in zip(top3, targets_xy):
            x, y = pos[idx]
            l_i, _, f_i = [int(v) for v in feats[idx]]
            ax.annotate(f"L{l_i} f{f_i} ({eff[idx]:+.2f})", (x, y),
                        xytext=txy, textcoords="data", ha="center", va="center",
                        fontsize=6.8, fontweight="bold", color=NAVY,
                        arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.8, shrinkA=2, shrinkB=6),
                        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cbd5e1", alpha=0.95), zorder=6)

    ax.scatter([out_xy[0]], [out_xy[1]], s=170, marker="D", c=NAVY, zorder=4)
    ax.annotate("were − was", out_xy, xytext=(-6, 8), textcoords="offset points",
                ha="right", fontsize=7.8, color=NAVY, fontweight="bold")

    style_axes(ax, tokens, L, show_ylabel=False)
    ax.set_title(f"{title}\n{subtitle}", loc="left", fontsize=9.8, fontweight="bold", color=NAVY, pad=8)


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

    k = 20
    eff = d["effect"].numpy()
    mag = np.abs(eff)
    truth = topk(mag, k)
    infl_top = topk(d["influence"].numpy(), k)
    gnn_top = topk(gnn_scores, k)

    vmax = float(mag[truth].max())
    cnorm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    fig = plt.figure(figsize=(15.6, 6.2), dpi=200)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.032], wspace=0.13,
                          left=0.05, right=0.93, top=0.80, bottom=0.16)
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1], sharey=ax0)
    ax2 = fig.add_subplot(gs[2], sharey=ax0)
    for ax in (ax1, ax2):
        plt.setp(ax.get_yticklabels(), visible=False)

    draw_unpruned(ax0, d, cnorm, tokens)

    hit_inf = len(set(infl_top) & set(truth))
    sh_inf = 100.0 * mag[infl_top].sum() / mag[truth].sum()
    draw_pruned(ax1, d, infl_top, set(truth),
                f"(b) Linear attribution top-{k} (influence)",
                f"{hit_inf}/{k} in true top-{k} · captures {sh_inf:.0f}% of top-{k} |effect|",
                cnorm, tokens, annotate_top=False)

    hit_gnn = len(set(gnn_top) & set(truth))
    sh_gnn = 100.0 * mag[gnn_top].sum() / mag[truth].sum()
    draw_pruned(ax2, d, gnn_top, set(truth),
                f"(c) Directed GINE pruned top-{k} (ours)",
                f"{hit_gnn}/{k} in true top-{k} · captures {sh_gnn:.0f}% of top-{k} |effect|",
                cnorm, tokens, annotate_top=True)

    r = d["record"]
    fig.suptitle(
        f"Training Example ({pid}):  \"{r['prompt']}\"   →   answer {r['answer'].strip()!r} vs. foil {r['foil'].strip()!r}  (clean logit gap m = +{float(d['m']):.2f})",
        x=0.05, y=0.96, ha="left", fontsize=11.2, fontweight="bold", color=NAVY
    )
    fig.text(
        0.05, 0.915,
        "Plural subject 'men' (teal) must route across singular distractor 'client' (amber) to the prediction position 'saw'. Node color = measured FP32 knockout effect.",
        ha="left", fontsize=9.0, color="#475569"
    )

    cax = fig.add_subplot(gs[3])
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=cnorm, cmap=CMAP), cax=cax)
    cbar.set_label("Measured FP32 knockout effect (logits)\n(+) promoter of 'were'   |   (−) inhibitor / backup", fontsize=8.2, color=NAVY)
    cbar.ax.tick_params(labelsize=7.5)

    ax2.legend(
        handles=[
            Line2D([], [], marker="o", ls="", mfc="white", mec=NAVY, mew=2.2, ms=7.5, label=f"Node in true knockout top-{k}"),
            Line2D([], [], color=NAVY, lw=1.8, label="Positive attribution edge (+)"),
            Line2D([], [], color=ORANGE, lw=1.8, ls="--", label="Negative / inhibitory edge (−)"),
        ],
        loc="upper left", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#e2e8f0"
    )

    out_png = OUT / "fig2_train_unpruned_vs_pruned.png"
    out_pdf = OUT / "fig2_train_unpruned_vs_pruned.pdf"
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"SAVED {out_png} | inf={hit_inf}/{k} ({sh_inf:.1f}%), gnn={hit_gnn}/{k} ({sh_gnn:.1f}%)")


if __name__ == "__main__":
    main()
