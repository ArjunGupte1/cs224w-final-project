#!/usr/bin/env python3
"""Distribution of the ground-truth knockout labels (feature nodes of the five task families, plus FineWeb).

Panels: (a) signed delta = effect / clean gap on a symmetric-log axis; (b) |delta| per family on a log axis;
(c) the training target t = log(1 + 100 |delta|); (d) how concentrated the effect is inside one graph:
the k-th largest |delta| of a graph, median and interquartile band over graphs.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from milestone import NAVY, TEAL, ORANGE, GRAY, clean_axes, save

FAM_COLORS = {'sva': NAVY, 'ioi': TEAL, 'facts': ORANGE, 'antonyms': '#8e6bb5', 'multihop': '#5b9b4a', 'fineweb': GRAY}
FAM_NAMES = {'sva': 'Subject-verb agreement', 'ioi': 'IOI', 'facts': 'Single-hop facts', 'antonyms': 'Antonyms',
             'multihop': 'Multi-hop', 'fineweb': 'FineWeb (test only)'}
MAIN = ['sva', 'ioi', 'facts', 'antonyms', 'multihop']


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, required=True, help='graphs file from build_dataset.py')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    blob = torch.load(args.data, weights_only=False)
    by = {}
    for g in blob['graphs']:
        by.setdefault(blob['families'][g.family], []).append(g.delta[g.label_mask].numpy())
    allmain = np.concatenate([d for f in MAIN for d in by[f]])
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': GRAY, 'text.color': NAVY,
                         'axes.labelcolor': NAVY, 'xtick.color': NAVY, 'ytick.color': NAVY, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))

    ax = axes[0, 0]  # signed delta, symlog
    lin = 1e-3
    edges = np.concatenate([-np.logspace(np.log10(4), np.log10(lin), 40), np.linspace(-lin, lin, 9)[1:-1],
                            np.logspace(np.log10(lin), np.log10(4), 40)])
    ax.hist(allmain, bins=edges, color=TEAL, alpha=.85, zorder=3)
    ax.set_xscale('symlog', linthresh=lin)
    ax.set_yscale('log')
    ax.axvline(0, color=NAVY, lw=.6)
    ax.set_ylim(top=3e6)
    ax.set(xlabel='Signed label  $\\Delta$ = knockout effect / clean logit gap', ylabel='Feature nodes (log scale)')
    pos = (allmain > 0).mean()
    ax.set_title(f'(a) Signed labels: {pos:.0%} positive (removal hurts), {1 - pos:.0%} negative', loc='left',
                 fontweight='bold', color=NAVY, fontsize=9)
    ax.text(.02, .95, f'{len(allmain):,} nodes, 4,752 graphs\nrange {allmain.min():.2f} to {allmain.max():.2f}',
            transform=ax.transAxes, va='top', fontsize=7)
    clean_axes(ax)

    ax = axes[0, 1]  # |delta| per family, log x
    bins = np.logspace(-7, 0.7, 80)
    for f in MAIN + ['fineweb']:
        a = np.abs(np.concatenate(by[f]))
        a = a[a > 0]
        h, b = np.histogram(a, bins=bins, density=False)
        ax.plot(np.sqrt(b[1:] * b[:-1]), h / len(a), color=FAM_COLORS[f], lw=1.3 if f != 'fineweb' else 1,
                ls='-' if f != 'fineweb' else '--', label=f"{FAM_NAMES[f]} (median {np.median(a):.4f})")
    ax.set_xscale('log')
    for x, txt in [(1e-3, '0.1%'), (1e-2, '1%'), (1e-1, '10%'), (1, '100%')]:
        ax.axvline(x, color=GRAY, lw=.5, ls=':')
        ax.text(x, ax.get_ylim()[1] * .98, txt, fontsize=6.5, ha='center', va='top', color=NAVY)
    ax.set(xlabel='$|\\Delta|$ (log scale; dotted lines: % of the gap)', ylabel='Fraction of nodes per bin')
    ax.set_title('(b) Label size by family', loc='left', fontweight='bold', color=NAVY, fontsize=9)
    ax.legend(frameon=False, fontsize=6.5, loc='center right')
    clean_axes(ax)

    ax = axes[1, 0]  # training target
    t = np.log1p(100 * np.abs(allmain))
    ax.hist(t, bins=120, color=NAVY, alpha=.85, zorder=3)
    ax.set_yscale('log')
    for q, name in [(50, 'median'), (99, '99th pct')]:
        v = np.percentile(t, q)
        ax.axvline(v, color=ORANGE, lw=1, ls='--')
        ax.text(v, ax.get_ylim()[1] * .6, f' {name} {v:.2f}', fontsize=7, color=ORANGE)
    ax.set(xlabel='Training target  $t = \\log(1 + 100\\,|\\Delta|)$', ylabel='Feature nodes (log scale)')
    ax.set_title('(c) What the model regresses on (range 0 to %.1f)' % t.max(), loc='left', fontweight='bold', color=NAVY, fontsize=9)
    clean_axes(ax)

    ax = axes[1, 1]  # within-graph concentration
    K = 200
    ks = np.arange(1, K + 1)
    for f in MAIN:
        mat = np.stack([np.sort(np.abs(d))[::-1][:K] for d in by[f]])
        med, lo, hi = (np.percentile(mat, q, axis=0) for q in (50, 25, 75))
        ax.plot(ks, med, color=FAM_COLORS[f], lw=1.3, label=FAM_NAMES[f])
        ax.fill_between(ks, lo, hi, color=FAM_COLORS[f], alpha=.12, lw=0)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set(xlabel='Rank of node within its graph (1 = largest |effect|)', ylabel='$|\\Delta|$ of that node')
    ax.set_title('(d) Within one graph: a few large nodes, then a long tail', loc='left', fontweight='bold', color=NAVY, fontsize=9)
    ax.text(.98, .95, 'line: median over graphs\nband: 25th to 75th percentile', transform=ax.transAxes, ha='right', va='top', fontsize=7)
    ax.legend(frameon=False, fontsize=6.5, loc='lower left')
    clean_axes(ax)

    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    save(fig, args.out, 'label_distribution')
    print('saved', args.out / 'label_distribution.png')


if __name__ == '__main__':
    main()
