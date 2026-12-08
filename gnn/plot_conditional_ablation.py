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


def style_axis(ax, title, zero_line=True):
    ax.set_title(title, loc='left', fontweight='bold', pad=12)
    ax.set_axisbelow(True)
    ax.yaxis.grid(color=GRID, linewidth=0.8)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(axis='both', length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if zero_line:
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


def plot_training_curves(results, output):
    matched = [(label, color, runs) for label, color, runs in results if 'objective' in runs[0]['args']]
    counts = {run['val']['all']['n'] for _, _, runs in matched for run in runs}
    if len(counts) != 1:
        raise ValueError(f'The matched runs use different validation graph counts: {sorted(counts)}')

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2), sharex=True)
    fig.subplots_adjust(left=0.079, right=0.978, top=0.765, bottom=0.151, wspace=0.22, hspace=0.34)
    fig.text(0.079, 0.944, 'Learning curves for the DirGINE loss ablation', fontsize=19, fontweight='bold', va='top')
    fig.text(0.079, 0.868, f'{counts.pop():,} validation graphs · Two seeds per loss', fontsize=10, color='#516578')
    fig.legend(handles=[Patch(facecolor=color, label=label) for label, color, _ in matched],
               loc='upper left', bbox_to_anchor=(0.079, 0.842), borderaxespad=0, frameon=False, ncol=len(matched))

    panels = (
        ('val_p@10', 'Validation Precision@10 ↑'),
        ('val_spearman', 'Validation Spearman ↑'),
        ('val_r2', 'Validation R² on log knockout magnitudes ↑'),
        ('knockout_loss', 'Training knockout MSE ↓'),
    )
    for ax, (metric, title) in zip(axes.flat, panels):
        style_axis(ax, title, zero_line=False)
        for _, color, runs in matched:
            histories = [r['history'] for r in runs]
            for h in histories:
                ax.plot([r['epoch'] + 1 for r in h], [r[metric] for r in h], color=color, alpha=0.28, linewidth=1)
            common = list(zip(*histories))
            ax.plot([rows[0]['epoch'] + 1 for rows in common],
                    [sum(r[metric] for r in rows) / len(rows) for rows in common], color=color, linewidth=2)
            if metric.startswith('val_'):
                for h in histories:
                    best = max(h, key=lambda r: r['val_spearman'])
                    ax.scatter(best['epoch'] + 1, best[metric], s=28, facecolor='white', edgecolor=color, zorder=4)
        ax.margins(x=0.025)

    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    for ax in axes[1]:
        ax.set_xlabel('Training epoch')
        ax.set_xticks([1, 5, 10, 15, 20, 25, ARCHITECTURE['epochs']])
    fig.text(0.079, 0.062,
             'Bold lines average the two seeds. Faint lines show each seed. Circles mark the saved checkpoints.',
             fontsize=9, color='#516578')
    fig.text(0.079, 0.033, 'Training knockout MSE is the unweighted error term for both losses.',
             fontsize=9, color='#516578')
    fig.savefig(output / 'training-curves.png', dpi=240, facecolor='white')
    fig.savefig(output / 'training-curves.pdf', facecolor='white')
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
    plot_training_curves(results, args.out)


if __name__ == '__main__':
    main()
