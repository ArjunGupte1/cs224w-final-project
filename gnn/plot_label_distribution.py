#!/usr/bin/env python3
"""Distribution of the knockout labels (|Delta| = |effect| / logit gap) and of the training target.

    python gnn/plot_label_distribution.py --graphs graphs_k16.pt --out artifacts/gemma3-1b-counterfactual
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from milestone import NAVY, TEAL, ORANGE, GRAY, clean_axes, save

ORDER = ['sva', 'ioi', 'facts', 'antonyms', 'multihop', 'fineweb']
NAMES = {'sva': 'SVA', 'ioi': 'IOI', 'facts': 'Facts', 'antonyms': 'Antonyms', 'multihop': 'Multi-hop', 'fineweb': 'FineWeb (test only)'}
COLORS = {'sva': NAVY, 'ioi': TEAL, 'facts': ORANGE, 'antonyms': '#8a6bb1', 'multihop': '#5b9f4a', 'fineweb': GRAY}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--graphs', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': GRAY, 'text.color': NAVY,
                         'axes.labelcolor': NAVY, 'xtick.color': NAVY, 'ytick.color': NAVY, 'pdf.fonttype': 42})
    blob = torch.load(args.graphs, weights_only=False)
    D = {}
    for g in blob['graphs']:
        D.setdefault(blob['families'][g.family], []).append(g.delta[g.label_mask].numpy())
    D = {k: np.concatenate(v) for k, v in D.items()}
    main5 = np.concatenate([D[f] for f in ORDER[:5]])
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))

    t = np.log1p(100 * np.abs(main5))
    ax[0].hist(t, bins=np.linspace(0, 6, 61), color=TEAL, alpha=.85, zorder=3)
    for p, ls in [(50, '-'), (90, '--'), (99, ':')]:
        ax[0].axvline(np.percentile(t, p), color=ORANGE, ls=ls, lw=1.1, label=f'{p}th percentile: {np.percentile(t, p):.2f}')
    ax[0].set_yscale('log'); ax[0].legend(frameon=False, fontsize=7)
    ax[0].set(xlabel='Target  t = log(1 + 100 |Δ|)', ylabel='Feature nodes (log scale)')
    ax[0].set_title(f'Training target, five task families ({len(t):,} nodes)', loc='left', fontweight='bold', fontsize=9)

    bins = np.linspace(-6, 1, 141)
    for f in ORDER:
        a = np.abs(D[f]); a = a[a > 0]
        h, e = np.histogram(np.log10(a), bins=bins)
        ax[1].plot(0.5 * (e[1:] + e[:-1]), h / len(D[f]) / np.diff(e), color=COLORS[f], lw=1.2,
                   ls='--' if f == 'fineweb' else '-', label=f"{NAMES[f]}: median {np.median(np.abs(D[f])):.4f}")
    ax[1].set_xticks(range(-6, 2, 2), ['0.0001%', '0.01%', '1%', '100%'])
    ax[1].set(xlabel='|Δ| = |knockout effect| / logit gap (log scale)', ylabel='Density (per decade)')
    ax[1].set_title(f"Size of the label by family  ({100 * (main5 > 0).mean():.0f}% of nodes positive)", loc='left', fontweight='bold', fontsize=9)
    ax[1].set_ylim(0, 1.12); ax[1].legend(frameon=False, fontsize=6.5, loc='upper left', ncol=2)

    xs = np.logspace(-5, 0.6, 200)
    for f in ORDER:
        a = np.sort(np.abs(D[f]))
        ax[2].plot(xs, 1 - np.searchsorted(a, xs, side='right') / len(a), color=COLORS[f], lw=1.2,
                   ls='--' if f == 'fineweb' else '-', label=NAMES[f])
    for x in (0.01, 0.1, 1):
        ax[2].axvline(x, color=GRAY, lw=.6, ls=':')
    ax[2].set_xscale('log'); ax[2].set_yscale('log'); ax[2].set_ylim(1e-6, 1.5)
    ax[2].set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1], ['0.01%', '0.1%', '1%', '10%', '100%'])
    ax[2].set(xlabel='|Δ| (fraction of the logit gap)', ylabel='Fraction of nodes with |Δ| above x')
    ax[2].set_title('Heavy tail: share of nodes above each size', loc='left', fontweight='bold', fontsize=9)
    for a in ax:
        clean_axes(a)
    fig.tight_layout()
    save(fig, args.out, 'label_distribution')


if __name__ == '__main__':
    main()
