#!/usr/bin/env python3
"""Draw one prompt's circuit three ways: its top-k nodes by measured knockout effect (the truth), by circuit-tracer
influence (attribution) and by a trained GNN.

Each panel places the k nodes at (token position, layer), colours them by their *measured* knockout effect, and
draws the attribution edges among them and to the output (the logit gap). A thick ring marks nodes that are also in
the true top k. For every family it picks the test prompt whose GNN P@k is the family median (neither a best nor a
worst case), unless ``--pid`` names one.

    python gnn/visualize_circuit.py --graphs graphs_k16.pt --raw hub/data --checkpoint run.pt --out figs/
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from milestone import NAVY, TEAL, ORANGE, GRAY, CMAP, save
from model import Scorer

NAMES = {'sva': 'Subject-verb agreement', 'ioi': 'Indirect object identification', 'facts': 'Single-hop facts',
         'antonyms': 'Antonyms', 'multihop': 'Multi-hop geography', 'fineweb': 'FineWeb'}


def load_model(path, blob, dim, layers):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    state = ck['state_dict'] if 'state_dict' in ck else ck
    if 'norm' in ck:
        norm = ck['norm']
    else:  # older checkpoints: recompute the training-set normalisation (deterministic)
        xs = torch.cat([g.x for g in blob['graphs'] if blob['split'][g.pid] == 'train'])
        norm = (xs.mean(0), xs.std(0).clamp_min(1e-6))
    graph = any(k.endswith('edge_in.weight') for k in state)
    dim = state['head.weight'].shape[1]
    model = Scorer(len(blob['features']), 2, dim, layers, graph=graph)
    model.load_state_dict(state)
    return model.eval(), norm


@torch.no_grad()
def score_all(model, norm, graphs):
    out = {}
    for b in DataLoader(graphs, batch_size=8):
        s = model((b.x - norm[0]) / norm[1], b.edge_index, b.edge_attr)
        for g in range(b.num_graphs):
            sl = slice(int(b.ptr[g]), int(b.ptr[g + 1]))
            out[b.pid[g]] = s[sl][b.label_mask[sl]].numpy()
    return out


def topk(v, k):
    return [int(i) for i in np.argsort(-v, kind='stable')[:k]]


def panel(ax, d, nodes, truth, title, norm, tokens, show_ylabel):
    nF, N = len(d['effect']), int(d['n_nodes'])
    L = int(d['n_layers'])
    feats = d['features'].numpy()
    eff = d['effect'].numpy()
    # positions: x = token position, y = layer; spread nodes that share a cell
    pos, cell = {}, {}
    for i in nodes:
        cell.setdefault((int(feats[i][1]), int(feats[i][0])), []).append(i)
    for (p, l), members in cell.items():
        n = len(members)
        span = min(.48, .2 * (n - 1))
        offs = np.linspace(-span, span, n) if n > 1 else [0.0]
        for j, (i, o) in enumerate(zip(members, offs)):
            pos[i] = (p + o, l + (0.9 if j % 2 else 0.0) * (n > 1))  # stagger crowded cells vertically too
    out_xy = (len(tokens) - 1, L + 1.6)
    # edges: stored strongest incoming edges among the chosen nodes, plus each node's direct edge to the gap
    row_of = {int(r): j for j, r in enumerate(d['edge_rows'])}
    chosen = set(nodes)
    edges = []
    for t in nodes:
        j = row_of[t]
        for s, w in zip(d['edge_src'][j].tolist(), d['edge_w'][j].tolist()):
            if s in chosen and s != t and w != 0:
                edges.append((pos[s], pos[t], w))
    lr = d['logit_row'].numpy()
    for i in nodes:
        edges.append((pos[i], out_xy, float(lr[i])))
    wmax = max([abs(w) for *_, w in edges] or [1.0])
    for a, b, w in edges:
        if abs(w) < 0.02 * wmax:
            continue
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=7, lw=.4 + 2.2 * abs(w) / wmax,
                                     color=NAVY if w > 0 else ORANGE, alpha=.35, ls='-' if w > 0 else '--',
                                     connectionstyle='arc3,rad=.08', shrinkA=7, shrinkB=7, zorder=1))
    for i in nodes:
        x, y = pos[i]
        ax.scatter([x], [y], s=150, c=[CMAP(norm(eff[i]))], edgecolors=NAVY, linewidths=2.2 if i in truth else .5, zorder=3)
        ax.annotate(f'f{int(feats[i][2])}', (x, y), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=5.5, color=NAVY)
    ax.scatter([out_xy[0]], [out_xy[1]], s=180, marker='D', c=NAVY, zorder=3)
    ax.annotate('logit gap', out_xy, xytext=(0, 8), textcoords='offset points', ha='center', fontsize=7, color=NAVY, fontweight='bold')
    ax.set_xlim(-.7, len(tokens) - .3)
    ax.set_ylim(-1, L + 2.6)
    ax.set_xticks(range(len(tokens)), [repr(t)[1:-1] for t in tokens], rotation=60, ha='right', fontsize=6)
    ax.set_yticks(list(range(0, L, 5)) + [L + 1.6], [f'L{l}' for l in range(0, L, 5)] + ['out'], fontsize=6.5)
    if show_ylabel:
        ax.set_ylabel('Layer')
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.grid(axis='x', color='#eef1f4', lw=.5)
    ax.set_title(title, loc='left', fontsize=8.5, fontweight='bold', color=NAVY)


def draw(d, gnn_scores, k, out_dir, stem):
    eff = d['effect'].numpy()
    mag = np.abs(eff)
    truth = topk(mag, k)
    sets = [('Knockout top %d (truth)' % k, truth),
            ('Attribution top %d (influence)' % k, topk(d['influence'].numpy(), k)),
            ('GNN top %d (predicted)' % k, topk(gnn_scores, k))]
    vmax = float(mag[truth].max())
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    tokens = [TOK.decode([int(t)]) for t in d['tokens']]
    fig = plt.figure(figsize=(16, 6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, .035], wspace=.12, left=.04, right=.95, top=.84, bottom=.17)
    axes = [fig.add_subplot(gs[0])]
    axes += [fig.add_subplot(gs[i], sharey=axes[0]) for i in (1, 2)]
    for ax in axes[1:]:
        plt.setp(ax.get_yticklabels(), visible=False)
    stats = []
    for n, (ax, (title, nodes)) in enumerate(zip(axes, sets)):
        hit = len(set(nodes) & set(truth))
        share = mag[nodes].sum() / mag[truth].sum()
        sub = '\n(the nodes that actually matter most)' if n == 0 else f'\n{hit}/{k} correct; {100 * share:.0f}% of the true top-{k} |effect|'
        panel(ax, d, nodes, set(truth), title + sub, norm, tokens, n == 0)
        stats.append({'set': title, 'nodes': nodes, 'hits': hit, 'share_of_true_top_mass': float(share)})
    r = d['record']
    fig.suptitle(f"{NAMES[r['family']]}: \"{r['prompt'][-110:]}\"\nanswer {r['answer'].strip()!r} vs counterfactual "
                 f"{r['foil'].strip()!r}, logit gap {float(d['m']):.2f}", x=.04, y=.99, ha='left', fontsize=9.5, fontweight='bold', color=NAVY)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=fig.add_subplot(gs[3]))
    bar.set_label('Measured knockout effect (logits)\n+ removing it hurts the answer', fontsize=7.5)
    axes[2].legend(handles=[Line2D([], [], marker='o', ls='', mfc='white', mec=NAVY, mew=2.2, ms=8, label=f'also in true top {k}'),
                            Line2D([], [], color=NAVY, label='positive edge'), Line2D([], [], color=ORANGE, ls='--', label='negative edge')],
                   loc='lower right', fontsize=6.5, frameon=False)
    save(fig, out_dir, stem)
    return {'id': r['id'], 'prompt': r['prompt'], 'answer': r['answer'], 'foil': r['foil'], 'sets': stats}


def main():
    global TOK
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--graphs', type=Path, required=True)
    ap.add_argument('--raw', type=Path, required=True, help='directory with the per-prompt .pt files')
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--pid', default='')
    ap.add_argument('--tokenizer', default='unsloth/gemma-3-1b-pt')
    args = ap.parse_args()
    from transformers import AutoTokenizer
    TOK = AutoTokenizer.from_pretrained(args.tokenizer)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': GRAY, 'text.color': NAVY,
                         'axes.labelcolor': NAVY, 'xtick.color': NAVY, 'ytick.color': NAVY, 'pdf.fonttype': 42})
    blob = torch.load(args.graphs, weights_only=False)
    model, norm = load_model(args.checkpoint, blob, 0, args.layers)
    test = [g for g in blob['graphs'] if blob['split'][g.pid] == 'test']
    if args.pid:
        test = [g for g in blob['graphs'] if g.pid == args.pid]
    scores = score_all(model, norm, test)
    fams = blob['families']
    picks = {}
    for fam in dict.fromkeys(fams[g.family] for g in test):
        cands = []
        for g in test:
            if fams[g.family] != fam:
                continue
            a = g.delta[g.label_mask].abs().numpy()
            cands.append((len(set(topk(scores[g.pid], args.k)) & set(topk(a, args.k))), g.pid))
        cands.sort()
        picks[fam] = cands[(len(cands) - 1) // 2][1]
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    for fam, pid in picks.items():
        d = torch.load(args.raw / f'{pid}.pt', map_location='cpu', weights_only=False)
        summary.append(draw(d, scores[pid], args.k, args.out, f'circuit_{fam}'))
        print(fam, pid, [(s['set'][:12], s['hits']) for s in summary[-1]['sets']], flush=True)
    (args.out / 'circuits.json').write_text(json.dumps({'checkpoint': str(args.checkpoint), 'examples': summary}, indent=1))


if __name__ == '__main__':
    main()
