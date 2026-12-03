#!/usr/bin/env python3
"""Summarise the scaling sweep (run_suite.sh group ``sweep``): where does the Directed GINE stop underfitting?

    python gnn/summarize_sweep.py --runs <runs_dir>

Writes into ``<runs_dir>``:

* ``sweep.md``: every sweep run (mean +- std over seeds) with parameter count, the epoch kept / epochs run, the
  train-probe and validation Spearman at the kept epoch (their gap is the over/underfitting signal), test Spearman,
  P@10 / P@50, FineWeb (out-of-distribution) Spearman, and paired Wilcoxon tests against circuit-tracer influence
  and against the node MLP of the same width; then the width x depth grid of test Spearman.
* ``sweep_capacity.png``: test Spearman against depth, one line per width, with the node MLP and influence as
  reference lines.
* ``sweep_curves.png``: train-probe (solid) vs validation (dashed) Spearman per epoch, one panel per width.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from summarize_suite import fmt_test, in_dist, load, ms, per_graph_mean, wilcoxon

# reference palette (dataviz skill): first three categorical slots validate all-pairs; text/axis inks
SERIES = ['#257de0', '#f47230', '#00b894']
INK, MUTED, GRID, AXIS = '#1a1a1a', '#6b6b6b', '#e7e7e7', '#c2c2c2'


def kept_row(r):
    """History row of the epoch kept by model selection (best validation Spearman)."""
    h = r['history']
    return max(h, key=lambda row: row['val_spearman'])


def describe(rows):
    k = [kept_row(r) for r in rows]
    return {
        'params': rows[0].get('n_params', 0),
        'kept': f"{np.mean([x['epoch'] + 1 for x in k]):.0f} / {np.mean([len(r['history']) for r in rows]):.0f}",
        'train': ms([x.get('train_spearman', float('nan')) for x in k]),
        'val': ms([x['val_spearman'] for x in k]),
        'test': ms([r['test']['all']['spearman'] for r in rows]),
        'p10': ms([r['test']['all']['p@10'] for r in rows]),
        'p50': ms([r['test']['all']['p@50'] for r in rows]),
        'ood': ms([r['test_ood']['all']['spearman'] for r in rows if r.get('test_ood')]),
        'test_mean': float(np.mean([r['test']['all']['spearman'] for r in rows])),
    }


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, required=True)
    args = ap.parse_args()
    runs = {k: v for k, v in load(args.runs).items() if k.startswith('sweep_')}
    if not runs:
        raise SystemExit(f'no sweep_* results in {args.runs}')
    base_path = args.runs / 'baselines.json'
    base = json.loads(base_path.read_text()) if base_path.exists() else None
    infl_pg = base['per_graph']['influence'] if base else {}
    infl_pg = in_dist({p: m['spearman'] for p, m in infl_pg.items()})
    stats = {name: describe(rows) for name, rows in runs.items()}

    def mlp_ref(name):
        m = re.search(r'_d(\d+)_', name + '_')
        return f"sweep_mlp_d{m.group(1)}_l4" if m and f"sweep_mlp_d{m.group(1)}_l4" in runs else None

    lines = ['# Scaling sweep: Directed GINE capacity, optimisation, regularisation, context', '',
             'All runs: lambda = 0.9, cosine decay, up to 80 epochs, early stopping on validation Spearman (patience 12). '
             '"kept / ran" = epoch kept by model selection / epochs trained. Train = Spearman on a fixed 300-graph '
             'probe of the training set at the kept epoch; a small train - val gap with both still rising means '
             'underfitting, a growing gap means overfitting. Wilcoxon tests are paired over test prompts '
             '(per-graph Spearman averaged over seeds).', '']
    if base:
        b = base['baselines']
        lines += ['| Baseline | test Spearman | P@10 | P@50 | FineWeb Spearman |', '|---|---|---|---|---|']
        for n in ('influence', 'abs_direct', 'random'):
            t = b[n]['test']['all']
            lines.append(f"| {n} | {t['spearman']:.3f} | {t['p@10']:.3f} | {t['p@50']:.3f} | "
                         f"{b[n]['test_ood']['all']['spearman']:.3f} |")
        lines.append('')
    lines += ['| Run | seeds | params | kept / ran | train Sp | val Sp | test Sp | P@10 | P@50 | FineWeb Sp | '
              'vs influence | vs MLP (same width) |', '|' + '---|' * 12]
    for name in sorted(runs, key=lambda n: -stats[n]['test_mean']):
        s, rows = stats[name], runs[name]
        test_pg = in_dist(per_graph_mean(rows))
        vs_infl = fmt_test(wilcoxon(test_pg, infl_pg)) if infl_pg else '-'
        ref = mlp_ref(name)
        vs_mlp = fmt_test(wilcoxon(test_pg, in_dist(per_graph_mean(runs[ref])))) if ref and ref != name else '-'
        lines.append(f"| {name.removeprefix('sweep_')} | {len(rows)} | {s['params'] / 1e6:.2f}M | {s['kept']} | "
                     f"{s['train']} | {s['val']} | **{s['test']}** | {s['p10']} | {s['p50']} | {s['ood']} | "
                     f"{vs_infl} | {vs_mlp} |")
    widths, depths = (128, 256, 512), (4, 6, 8)
    grid = {(d, l): stats.get(f'sweep_dirgine_d{d}_l{l}', {}).get('test_mean') for d in widths for l in depths}
    lines += ['', '## Width x depth (Directed GINE, test Spearman, mean over seeds)', '',
              '| width \\ depth | ' + ' | '.join(map(str, depths)) + ' |', '|---|' + '---|' * len(depths)]
    for d in widths:
        lines.append(f'| {d} | ' + ' | '.join(f'{grid[d, l]:.4f}' if grid[d, l] else '-' for l in depths) + ' |')
    (args.runs / 'sweep.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK})

    # 1. capacity: test Spearman vs depth, one line per width
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    style(ax)
    for c, d in zip(SERIES, widths):
        pts = [(l, grid[d, l]) for l in depths if grid[d, l]]
        if pts:
            x, y = zip(*pts)
            ax.plot(x, y, color=c, linewidth=2, marker='o', markersize=8, markeredgecolor='white',
                    markeredgewidth=2, label=f'GINE width {d}')
            ax.annotate(f'w{d}', (x[-1], y[-1]), xytext=(6, 0), textcoords='offset points', va='center',
                        fontsize=9, color=INK)
    refs = [(f'sweep_mlp_d{d}_l4', f'node MLP w{d} (no edges)') for d in (256, 512)]
    best_mlp = max((stats[n]['test_mean'], lab) for n, lab in refs if n in stats) if any(n in stats for n, _ in refs) else None
    if best_mlp:
        ax.axhline(best_mlp[0], color=MUTED, linewidth=1.5, linestyle='--', label=best_mlp[1])
    if base:
        ax.axhline(base['baselines']['influence']['test']['all']['spearman'], color=MUTED, linewidth=1.5,
                   linestyle=':', label='circuit-tracer influence')
    ax.set_xticks(depths)
    ax.set_xlabel('message-passing layers')
    ax.set_ylabel('test Spearman (mean over seeds)')
    ax.set_title('Directed GINE: test Spearman by width and depth', loc='left', fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    fig.savefig(args.runs / 'sweep_capacity.png', dpi=200)

    # 2. learning curves: train probe (solid) vs val (dashed), seed 0, one panel per width, colour = depth
    fig, axes = plt.subplots(1, len(widths), figsize=(11, 3.4), sharey=True)
    for ax, d in zip(axes, widths):
        style(ax)
        for c, l in zip(SERIES, depths):
            rows = [r for r in runs.get(f'sweep_dirgine_d{d}_l{l}', []) if r['args']['seed'] == 0]
            if not rows or 'train_spearman' not in rows[0]['history'][0]:
                continue
            h = rows[0]['history']
            ep = [x['epoch'] + 1 for x in h]
            ax.plot(ep, [x['train_spearman'] for x in h], color=c, linewidth=2, label=f'{l} layers, train')
            ax.plot(ep, [x['val_spearman'] for x in h], color=c, linewidth=2, linestyle='--', label=f'{l} layers, val')
        ax.set_title(f'width {d}', loc='left', fontsize=10)
        ax.set_xlabel('epoch')
    axes[0].set_ylabel('Spearman (solid train probe, dashed val)')
    legend = {}
    for ax in axes:  # union over panels: a depth may be missing from one width
        for h, lab in zip(*ax.get_legend_handles_labels()):
            legend.setdefault(lab, h)
    labels = sorted(legend, key=lambda s: (int(s.split()[0]), s))
    handles = [legend[k] for k in labels]
    if handles:
        fig.legend(handles, labels, frameon=False, fontsize=8, loc='upper center', ncol=6, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(args.runs / 'sweep_curves.png', dpi=200)
    print('wrote', args.runs / 'sweep.md', args.runs / 'sweep_capacity.png', args.runs / 'sweep_curves.png')


if __name__ == '__main__':
    main()
