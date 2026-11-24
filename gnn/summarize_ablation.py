#!/usr/bin/env python3
"""Collect the loss-weight ablation runs into a table and a figure.

Reads ``<runs>/<model>_lam<lam>_seed<seed>.json`` (from train.py) and ``<runs>/baselines.json``; writes
``ablation.md`` (mean +- std over seeds), ``ablation.tex`` and ``loss_weight.{pdf,png}`` next to them.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from milestone import NAVY, TEAL, ORANGE, GRAY, clean_axes, save

METRICS = [('spearman', 'Spearman'), ('p@10', 'P@10'), ('p@50', 'P@50'), ('r2', 'R$^2$ of target')]
NAMES = {'dirgine': 'Directed GINE', 'mlp': 'Node MLP (no edges)'}


def load(runs):
    out = {}
    for f in sorted(runs.glob('*_lam*_seed*.json')):
        m = re.match(r'(\w+)_lam([\d.]+)_seed(\d+)', f.stem)
        r = json.loads(f.read_text())
        out.setdefault((m[1], float(m[2])), []).append(r)
    return out


def stat(rows, split, group, key):
    v = [r[split][group][key] for r in rows if group in r.get(split, {})]
    return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (np.nan, np.nan, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs', type=Path, required=True)
    args = ap.parse_args()
    runs = load(args.runs)
    base = json.loads((args.runs / 'baselines.json').read_text())['baselines']
    lams = sorted({l for _, l in runs})
    models = [m for m in NAMES if any(k[0] == m for k in runs)]
    lines = ['| Model | lambda | seeds | Spearman | P@10 | P@50 | R^2 | FineWeb Spearman |', '|---|---|---|---|---|---|---|---|']
    for name, key in [('Influence (circuit-tracer)', 'influence'), ('abs direct effect', 'abs_direct'), ('Random', 'random')]:
        t, o = base[key]['test']['all'], base[key]['test_ood']['all']
        lines.append(f"| {name} | - | - | {t['spearman']:.3f} | {t['p@10']:.3f} | {t['p@50']:.3f} | - | {o['spearman']:.3f} |")
    for m in models:
        for l in lams:
            rows = runs.get((m, l))
            if not rows:
                continue
            cells = [f'{a:.3f} +- {s:.3f}' for a, s, _ in (stat(rows, 'test', 'all', k) for k, _ in METRICS)]
            ood = stat(rows, 'test_ood', 'all', 'spearman')
            lines.append(f"| {NAMES[m]} | {l:g} | {len(rows)} | " + ' | '.join(cells) + f' | {ood[0]:.3f} +- {ood[1]:.3f} |')
    fams = ['sva', 'ioi', 'facts', 'antonyms', 'multihop']
    lines += ['', 'Test Spearman by family (mean over seeds)', '',
              '| Model | lambda | ' + ' | '.join(fams) + ' |', '|---|---|' + '---|' * len(fams)]
    lines.append('| Influence | - | ' + ' | '.join(f"{base['influence']['test'][f]['spearman']:.3f}" for f in fams) + ' |')
    for m in models:
        for l in lams:
            if (m, l) in runs:
                lines.append(f'| {NAMES[m]} | {l:g} | ' + ' | '.join(f"{stat(runs[(m, l)], 'test', f, 'spearman')[0]:.3f}" for f in fams) + ' |')
    (args.runs / 'ablation.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': GRAY, 'text.color': NAVY,
                         'axes.labelcolor': NAVY, 'xtick.color': NAVY, 'ytick.color': NAVY, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, len(METRICS), figsize=(11, 2.9))
    for ax, (k, label) in zip(axes, METRICS):
        for m, color in (('dirgine', TEAL), ('mlp', NAVY)):
            pts = [(l, *stat(runs[(m, l)], 'test', 'all', k)[:2]) for l in lams if (m, l) in runs and not (k == 'r2' and l == 1)]
            if pts:
                x, y, e = map(np.array, zip(*pts))
                ax.errorbar(x, y, yerr=e, color=color, marker='o', ms=3.5, lw=1.2, capsize=2, label=NAMES[m])
        if k != 'r2':
            ax.axhline(base['influence']['test']['all'][k], color=ORANGE, ls='--', lw=1, label='Influence baseline')
            ax.axhline(base['abs_direct']['test']['all'][k], color=GRAY, ls=':', lw=1, label='|Direct effect| baseline')
        if k == 'r2':  # pure ranking leaves the score scale free, so R^2 at lam = 1 is far off the axis
            ax.set_ylim(-0.3, 0.6); ax.set_xlim(-0.05, 1.05)
            off = [stat(runs[(m, l)], 'test', 'all', k)[0] for m in models for l in lams if (m, l) in runs and l == 1]
            if off:
                ax.text(0.03, 0.04, f'$\\lambda$ = 1: R$^2$ from {min(off):.0f} to {max(off):.0f}\n(off scale)', transform=ax.transAxes,
                        ha='left', va='bottom', fontsize=6.5, color=NAVY)
        ax.set_xlabel('Ranking-loss weight $\\lambda$')
        ax.set_title(label, loc='left', fontweight='bold', color=NAVY, fontsize=9)
        clean_axes(ax)
    axes[0].legend(frameon=False, fontsize=7, loc='lower right')
    fig.tight_layout()
    save(fig, args.runs, 'loss_weight')


if __name__ == '__main__':
    main()
