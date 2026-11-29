#!/usr/bin/env python3
"""Plot the prior mixed-loss runs and the conditional knockout ablation."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1)
INK = '#24384d'
GRID = '#e4eaf0'
RUNS = (
    ('previous', 'long_mlp_lam0.75', 'Prior node MLP · mixed loss', '#a4b1bc', {'model': 'mlp', 'lam': 0.75}),
    ('previous', 'long_dirgine_lam0.75', 'Prior DirGINE · mixed loss', '#5d658e', {'model': 'dirgine', 'lam': 0.75}),
    ('current', 'dirgine_individual', 'DirGINE · ordinary MSE', '#5087b8', {'model': 'dirgine', 'objective': 'individual'}),
    ('current', 'dirgine_conditional', 'DirGINE · conditional-weighted MSE', '#238478',
     {'model': 'dirgine', 'objective': 'conditional'}),
)
ARCHITECTURE = {'dim': 32, 'layers': 4, 'epochs': 30}


def load_results(previous, current):
    directories = {'previous': previous, 'current': current}
    results = []
    for source, stem, label, color, settings in RUNS:
        seeds = []
        for seed in SEEDS:
            path = directories[source] / f'{stem}_seed{seed}.json'
            run = json.loads(path.read_text())
            expected = {'seed': seed, **ARCHITECTURE, **settings}
            for field, value in expected.items():
                actual = run['args'].get(field)
                if actual != value:
                    raise ValueError(f'{path}: expected {field}={value!r}, found {actual!r}')
            seeds.append(run)
        results.append((label, color, seeds))
    return results


def draw_bar(ax, x, values, width, color, value_format, fontsize=8):
    mean = sum(values) / len(values)
    ax.bar(x, mean, width=width, color=color, zorder=3)
    ax.scatter([x - 0.18 * width, x + 0.18 * width], values, s=13, zorder=4,
               facecolors='white', edgecolors=INK, linewidths=0.65)
    end = max(mean, *values) if mean >= 0 else min(mean, *values)
    ax.annotate(value_format.format(mean), (x, end), xytext=(0, 4 if mean >= 0 else -5),
                textcoords='offset points', ha='center', va='bottom' if mean >= 0 else 'top',
                fontsize=fontsize, color=INK, fontweight='bold')


def style_axis(ax, title):
    ax.set_title(title, loc='left', fontweight='bold', pad=12)
    ax.set_axisbelow(True)
    ax.yaxis.grid(color=GRID, linewidth=0.8)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(axis='both', length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axhline(0, color='#a9b6c2', linewidth=0.8)


def plot_split(results, split, title, output, stem):
    fig, (precision, spearman, r2) = plt.subplots(1, 3, figsize=(12.7, 4.65),
                                                  gridspec_kw={'width_ratios': [2.3, 1, 1]})
    fig.subplots_adjust(left=0.066, right=0.977, top=0.68, bottom=0.19, wspace=0.27)
    group_metrics = [(label, color, [r[split]['all'] for r in runs]) for label, color, runs in results]
    counts = {seed['n'] for _, _, seeds in group_metrics for seed in seeds}
    if len(counts) != 1:
        raise ValueError(f'The runs use different graph counts on {split}: {sorted(counts)}')

    fig.text(0.066, 0.928, title, fontsize=21, fontweight='bold', va='top')
    early_stop = any(len(run['history']) < ARCHITECTURE['epochs'] for _, _, runs in results for run in runs)
    epoch_label = f"{'up to ' if early_stop else ''}{ARCHITECTURE['epochs']} epochs"
    subtitle = (f"{counts.pop():,} prompts · {ARCHITECTURE['layers']} layers · width {ARCHITECTURE['dim']} · "
                f'{epoch_label}')
    fig.text(0.066, 0.838, subtitle, fontsize=10, color='#516578')
    fig.legend(handles=[Patch(facecolor=color, label=label) for label, color, _ in group_metrics],
               loc='upper left', bbox_to_anchor=(0.066, 0.807), borderaxespad=0, frameon=False,
               ncol=len(RUNS), handlelength=1.25, columnspacing=1.75, fontsize=9)

    for idx, (_, color, seeds) in enumerate(group_metrics):
        for group, k in enumerate((10, 20, 50)):
            draw_bar(precision, group + (idx - 1.5) * 0.216, [s[f'p@{k}'] for s in seeds],
                     0.19, color, '{:.1%}', fontsize=7)
        draw_bar(spearman, idx, [s['spearman'] for s in seeds], 0.72, color, '{:.3f}')
        draw_bar(r2, idx, [s['r2'] for s in seeds], 0.72, color, '{:.2f}')

    style_axis(precision, 'Precision by node budget')
    style_axis(spearman, 'Spearman')
    style_axis(r2, 'R² on log magnitudes')
    precision.set(xlim=(-0.5, 2.5), ylim=(0, 0.72), xticks=range(3), xticklabels=['Top 10', 'Top 20', 'Top 50'])
    precision.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    spearman.set(xlim=(-0.55, 3.55), ylim=(0, 0.76), xticks=[])
    r2_values = [seed['r2'] for _, _, seeds in group_metrics for seed in seeds]
    r2.set(xlim=(-0.55, 3.55), ylim=(min(0, min(r2_values) * 1.22), max(0, max(r2_values) * 1.22)), xticks=[])

    fig.text(0.066, 0.065, 'Bars show the mean of seeds 0 and 1. Dots show individual seeds. Mixed loss uses λ = 0.75.',
             fontsize=9, color='#516578')
    fig.savefig(output / f'{stem}.png', dpi=240, facecolor='white')
    fig.savefig(output / f'{stem}.pdf', facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--current-runs', type=Path, required=True, help='directory of current training JSON files')
    parser.add_argument('--previous-runs', type=Path, default=ROOT / 'artifacts' / 'gnn-next')
    parser.add_argument('--out', type=Path, default=ROOT / 'artifacts' / 'conditional-knockout-loss-ablation')
    args = parser.parse_args()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': INK,
                         'axes.labelcolor': INK, 'axes.titlecolor': INK, 'xtick.color': INK,
                         'ytick.color': INK, 'pdf.fonttype': 42})
    results = load_results(args.previous_runs, args.current_runs)
    args.out.mkdir(parents=True, exist_ok=True)
    plot_split(results, 'test', 'Task test set', args.out, 'task-test-comparison')
    plot_split(results, 'test_ood', 'FineWeb out-of-distribution test', args.out, 'fineweb-comparison')


if __name__ == '__main__':
    main()
