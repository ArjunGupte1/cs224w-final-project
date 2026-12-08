#!/usr/bin/env python3
"""Summarize and plot joint-pruning faithfulness results from eval_faithfulness.py."""
import argparse
import json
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

METHODS = [
    ('true_abs_ko', 'True |knockout| (oracle)', '#222222', '--'),
    ('true_signed_ko', 'True signed knockout (+ first)', '#8a6bb1', ':'),
    ('dirgine', 'Directed GINE (ours)', TEAL, '-'),
    ('mlp', 'Node MLP (no edges)', NAVY, '-.'),
    ('influence', 'Influence (circuit-tracer)', ORANGE, '-'),
    ('abs_direct', '|Direct effect|', '#c79b3b', ':'),
    ('random', 'Random', GRAY, '--'),
]
KEEP_KS = ['0', '5', '10', '20', '50', '100', '200', '300', '500', '750', 'all']
KEEP_X = [0, 5, 10, 20, 50, 100, 200, 300, 500, 750, 1000]
DROP_KS = ['0', '5', '10', '20', '50', '100']
DROP_X = [0, 5, 10, 20, 50, 100]
FAMS = [('sva', 'SVA'), ('ioi', 'IOI'), ('facts', 'Facts'), ('antonyms', 'Antonyms'),
        ('multihop', 'Multi-hop'), ('fineweb', 'FineWeb (OOD)')]


def metrics_for(rows, mname):
    """Return dicts of per-k mean/median for retained ratio, exact faithfulness, answer accuracy, and drop disruption."""
    keep_ratio, keep_faith, keep_acc = {}, {}, {}
    for k in KEEP_KS:
        ratios = np.array([r['keep'][mname][k] / r['m_clean'] for r in rows])
        faith = 1.0 - np.abs(1.0 - ratios)
        acc = np.array([float(r['keep'][mname][k] > 0) for r in rows])
        keep_ratio[k] = (float(np.mean(ratios)), float(np.median(ratios)))
        keep_faith[k] = (float(np.mean(faith)), float(np.median(faith)))
        keep_acc[k] = float(np.mean(acc))
    drop_abs, drop_signed = {}, {}
    for k in DROP_KS:
        diff = np.array([(r['m_clean'] - r['drop'][mname][k]) / r['m_clean'] for r in rows])
        drop_abs[k] = (float(np.mean(np.abs(diff))), float(np.median(np.abs(diff))))
        drop_signed[k] = (float(np.mean(diff)), float(np.median(diff)))
    return keep_ratio, keep_faith, keep_acc, drop_abs, drop_signed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in args.results.read_text().splitlines() if l.strip()]
    test_rows = [r for r in rows if r['split'] == 'test']
    ood_rows = [r for r in rows if r['split'] == 'test_ood']
    avail = set(rows[0]['keep'].keys())
    methods = [m for m in METHODS if m[0] in avail]

    # Sanity stats
    max_act = max(r['act_max_err'] for r in rows)
    max_m = max(r['m_err'] for r in rows)
    ko1 = [r['ko1_err'] for r in rows if r.get('ko1_err', -1) >= 0]
    max_ko1 = max(ko1) if ko1 else float('nan')

    # Markdown summary
    lines = [
        '# Joint-Pruning Faithfulness Evaluation (Gemma-3-1B, FP32)',
        '',
        f'- Prompts evaluated: **{len(test_rows)}** in-distribution test + **{len(ood_rows)}** FineWeb OOD.',
        f'- Parity checks across all {len(rows)} prompts: max clean activation error `{max_act:.2e}`, '
        f'max clean margin diff `{max_m:.2e}`, max 1-node knockout diff vs dataset `{max_ko1:.2e}`.',
        '- **Exact faithfulness** = `1 - |m_clean - m_kept_k| / |m_clean|` (1.0 = exact match to full model; penalizes both drops and overshoots).',
        '- **Retained margin ratio** = `m_kept_k / m_clean`.',
        '- **Necessity disruption** = `|m_clean - m_drop_k| / |m_clean|` when ablating *only* the top-k nodes (higher = those k nodes mattered more).',
        '',
        '## In-distribution test set (mean exact faithfulness by k)',
        '',
        '| Method | k=0 | k=10 | k=20 | k=50 | k=100 | k=200 | k=500 |',
        '|---|---|---|---|---|---|---|---|',
    ]
    stat_test = {m[0]: metrics_for(test_rows, m[0]) for m in methods}
    for mkey, label, _, _ in methods:
        _, kf, _, _, _ = stat_test[mkey]
        vals = ' | '.join(f'{kf[k][0]:.3f}' for k in ('0', '10', '20', '50', '100', '200', '500'))
        lines.append(f'| {label} | {vals} |')

    lines += [
        '',
        '## In-distribution test set (mean retained margin ratio `m_kept / m_clean`)',
        '',
        '| Method | k=0 | k=10 | k=20 | k=50 | k=100 | k=200 | k=500 |',
        '|---|---|---|---|---|---|---|---|',
    ]
    for mkey, label, _, _ in methods:
        kr, _, _, _, _ = stat_test[mkey]
        vals = ' | '.join(f'{kr[k][0]:.3f}' for k in ('0', '10', '20', '50', '100', '200', '500'))
        lines.append(f'| {label} | {vals} |')

    lines += [
        '',
        '## In-distribution test set (necessity: mean `|m_clean - m_drop_k| / |m_clean|`)',
        '',
        '| Method | drop 5 | drop 10 | drop 20 | drop 50 | drop 100 |',
        '|---|---|---|---|---|---|',
    ]
    for mkey, label, _, _ in methods:
        _, _, _, da, _ = stat_test[mkey]
        vals = ' | '.join(f'{da[k][0]:.3f}' for k in ('5', '10', '20', '50', '100'))
        lines.append(f'| {label} | {vals} |')

    if ood_rows:
        stat_ood = {m[0]: metrics_for(ood_rows, m[0]) for m in methods}
        lines += [
            '',
            '## FineWeb OOD (mean exact faithfulness by k)',
            '',
            '| Method | k=0 | k=10 | k=20 | k=50 | k=100 | k=200 | k=500 |',
            '|---|---|---|---|---|---|---|---|',
        ]
        for mkey, label, _, _ in methods:
            _, kf, _, _, _ = stat_ood[mkey]
            vals = ' | '.join(f'{kf[k][0]:.3f}' for k in ('0', '10', '20', '50', '100', '200', '500'))
            lines.append(f'| {label} | {vals} |')

    (args.out / 'FAITHFULNESS.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    # Plot 1: main 3-panel figure on test set
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': GRAY,
                         'text.color': NAVY, 'axes.labelcolor': NAVY, 'xtick.color': NAVY,
                         'ytick.color': NAVY, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    x_pos = np.arange(len(KEEP_KS))
    xtick_idx = [0, 2, 3, 4, 5, 6, 8, 10]

    for mkey, label, color, ls in methods:
        if mkey == 'true_signed_ko':
            continue  # kept in FAITHFULNESS.md; overshoots to 3.24x and would squash the y-axis
        kr, kf, ka, da, _ = stat_test[mkey]
        lw = 2.0 if mkey in ('dirgine', 'influence', 'true_abs_ko') else 1.2
        axes[0].plot(x_pos, [kf[k][0] for k in KEEP_KS], color=color, ls=ls, lw=lw, marker='o', ms=3, label=label)
        axes[1].plot(x_pos, [kr[k][0] for k in KEEP_KS], color=color, ls=ls, lw=lw, marker='o', ms=3, label=label)
        axes[2].plot(DROP_X, [da[k][0] for k in DROP_KS], color=color, ls=ls, lw=lw, marker='o', ms=3, label=label)

    for ax in axes[:2]:
        ax.set_xticks(xtick_idx, [KEEP_KS[i] for i in xtick_idx], fontsize=7.5)
        ax.set_xlabel('Kept feature nodes $k$ (out of 1,000)')
        ax.axhline(1.0, color=GRAY, lw=0.7, ls=':')
        clean_axes(ax)
    axes[0].set_ylabel('Exact faithfulness  $1 - |m - m_{k}|/|m|$')
    axes[0].set_title('Sufficiency: exact gap recovery', loc='left', fontweight='bold', fontsize=9)
    axes[1].set_ylabel('Retained logit gap  $m_k / m$')
    axes[1].set_title('Sufficiency: retained margin ratio', loc='left', fontweight='bold', fontsize=9)
    axes[2].set_xlabel('Knocked-out top-$k$ nodes')
    axes[2].set_ylabel('Relative gap disruption  $|m - m_{-k}|/|m|$')
    axes[2].set_title('Necessity: knocking out top-$k$ together', loc='left', fontweight='bold', fontsize=9)
    clean_axes(axes[2])
    axes[0].legend(frameon=False, fontsize=6.8, loc='lower right')
    fig.suptitle(f'Joint circuit pruning in Gemma-3-1B (FP32, {len(test_rows)} test prompts)', x=0.01, ha='left',
                 fontweight='bold', fontsize=10, color=NAVY)
    fig.tight_layout()
    save(fig, args.out, 'faithfulness_curves')

    # Plot 2: per-family + FineWeb exact faithfulness
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.2), sharey=True)
    for ax, (fkey, fname) in zip(axes.flat, FAMS):
        frows = [r for r in rows if r['family'] == fkey]
        if not frows:
            ax.axis('off')
            continue
        for mkey, label, color, ls in methods:
            if mkey == 'true_signed_ko':
                continue
            _, kf, _, _, _ = metrics_for(frows, mkey)
            lw = 1.8 if mkey in ('dirgine', 'influence', 'true_abs_ko') else 1.1
            ax.plot(x_pos, [kf[k][0] for k in KEEP_KS], color=color, ls=ls, lw=lw, marker='o', ms=2.5, label=label)
        ax.set_xticks(xtick_idx, [KEEP_KS[i] for i in xtick_idx], fontsize=7)
        ax.set_title(f'{fname} (n={len(frows)})', loc='left', fontweight='bold', fontsize=9)
        ax.axhline(1.0, color=GRAY, lw=0.6, ls=':')
        clean_axes(ax)
    axes[0, 0].legend(frameon=False, fontsize=6.5, loc='lower right')
    axes[0, 0].set_ylabel('Exact faithfulness')
    axes[1, 0].set_ylabel('Exact faithfulness')
    for ax in axes[1]:
        ax.set_xlabel('Kept feature nodes $k$')
    fig.tight_layout()
    save(fig, args.out, 'faithfulness_by_family')


if __name__ == '__main__':
    main()
