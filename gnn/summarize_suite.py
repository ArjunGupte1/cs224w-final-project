#!/usr/bin/env python3
"""Collect run_suite.sh runs into tables (``suite.md``) and a train-family x test-family heatmap.

Reads ``<runs>/<name>__seed<k>.json`` (train.py results) and ``<runs>/baselines.json``. For every run name it
reports mean +- std over seeds of the test metrics, FineWeb Spearman and per-family Spearman. Significance: the
per-graph test Spearman (averaged over seeds) is compared with a paired Wilcoxon signed-rank test against
circuit-tracer influence, and, for graph models, against the node MLP trained with the same settings
(the run name with the model replaced by ``mlp``).
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

FAMS = ['sva', 'ioi', 'facts', 'antonyms', 'multihop']


def load(runs):
    out = defaultdict(list)
    for f in sorted(runs.glob('*__seed*.json')):
        out[re.sub(r'__seed\d+$', '', f.stem)].append(json.loads(f.read_text()))
    return out


def ms(v):
    v = [x for x in v if x == x]
    return f'{np.mean(v):.3f} +- {np.std(v):.3f}' if v else '-'


def per_graph_mean(rows, split_ids=None):
    acc = defaultdict(list)
    for r in rows:
        for pid, m in r.get('per_graph', {}).items():
            acc[pid].append(m['spearman'])
    return {p: float(np.mean(v)) for p, v in acc.items() if split_ids is None or p in split_ids}


def in_dist(pg):
    """Drop the out-of-distribution FineWeb prompts: train.py stores test and test_ood per-graph rows together."""
    return {p: v for p, v in pg.items() if not p.startswith('fineweb')}


def wilcoxon(a, b):
    """Paired test on shared prompt ids; returns (mean difference a - b, p-value) or None."""
    ids = sorted(set(a) & set(b))
    if len(ids) < 10:
        return None
    x, y = np.array([a[i] for i in ids]), np.array([b[i] for i in ids])
    try:
        from scipy.stats import wilcoxon as w
        p = float(w(x, y).pvalue)
    except Exception:
        p = float('nan')
    return float((x - y).mean()), p


def fmt_test(t):
    if t is None:
        return '-'
    d, p = t
    return f'{d:+.3f} (p={p:.0e})' if p == p else f'{d:+.3f}'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs', type=Path, required=True)
    args = ap.parse_args()
    runs = load(args.runs)
    bfile = args.runs / 'baselines.json'
    base = json.loads(bfile.read_text()) if bfile.exists() else None
    infl = in_dist({p: m['spearman'] for p, m in base.get('per_graph', {}).get('influence', {}).items()}) if base else {}
    lines = ['# Experiment suite', '',
             'Test metrics are means over test graphs, then mean +- std over seeds. "vs influence" and "vs MLP" are',
             'paired Wilcoxon tests on per-graph test Spearman (difference of means, p-value).', '']
    head = '| Run | seeds | params | Spearman | P@10 | P@50 | FineWeb Spearman | vs influence | vs MLP |'
    lines += [head, '|' + '---|' * (head.count('|') - 1)]
    if base:
        for name in ('influence', 'abs_direct', 'random'):
            t, o = base['baselines'][name]['test']['all'], base['baselines'][name]['test_ood']['all']
            lines.append(f"| {name} | - | - | {t['spearman']:.3f} | {t['p@10']:.3f} | {t['p@50']:.3f} | {o['spearman']:.3f} | - | - |")
    for name, rows in runs.items():
        g = lambda split, key: [r[split]['all'][key] for r in rows if 'all' in r.get(split, {})]
        mine = in_dist(per_graph_mean(rows))  # 'mlp' runs are the no-graph control
        vs_infl = wilcoxon(mine, infl) if infl else None
        mlp_name = re.sub(r'(?<=_)(dirgine_in|dirgine_out|gine_undirected|dirgine|gcn|sage|gatv2)(?=_|$)', 'mlp', name)
        vs_mlp = wilcoxon(mine, in_dist(per_graph_mean(runs[mlp_name]))) if mlp_name != name and mlp_name in runs else None
        lines.append(f"| {name} | {len(rows)} | {rows[0].get('n_params', '-')} | {ms(g('test', 'spearman'))} | "
                     f"{ms(g('test', 'p@10'))} | {ms(g('test', 'p@50'))} | {ms(g('test_ood', 'spearman'))} | "
                     f"{fmt_test(vs_infl)} | {fmt_test(vs_mlp)} |")

    lines += ['', '## Test Spearman by family (mean over seeds)', '',
              '| Run | ' + ' | '.join(FAMS) + ' |', '|---|' + '---|' * len(FAMS)]
    if base:
        t = base['baselines']['influence']['test']
        lines.append('| influence | ' + ' | '.join(f"{t[f]['spearman']:.3f}" if f in t else '-' for f in FAMS) + ' |')
    for name, rows in runs.items():
        cells = []
        for f in FAMS:
            v = [r['test'][f]['spearman'] for r in rows if f in r.get('test', {})]
            cells.append(f'{np.mean(v):.3f}' if v else '-')
        lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')

    # in-domain vs. out-of-family: arch_<model> (trained on every family) vs. lofo_<model>_<family> (that family
    # left out of training), both scored on the same test graphs of that family
    def fam_mean(rows, fam):
        v = [r['test'][fam]['spearman'] for r in rows if fam in r.get('test', {})]
        return float(np.mean(v)) if v else np.nan
    if any(name.startswith('lofo_') for name in runs):
        lines += ['', '## In-domain vs. out-of-family (test Spearman on each family)', '',
                  'In = trained on all five families (`arch_*`). Out = that family left out of training (`lofo_*`).',
                  'Influence needs no training, so its in and out scores are the same.', '',
                  '| Family | influence | GINE in | GINE out | GINE drop | MLP (no edges) in | MLP out | MLP drop |',
                  '|---|---|---|---|---|---|---|---|']
        t = base['baselines']['influence']['test'] if base else {}
        f3 = lambda x: '-' if x != x else f'{x:.3f}'
        for fam in FAMS:
            cells = [f3(t[fam]['spearman']) if fam in t else '-']
            for model in ('dirgine', 'mlp'):
                i, o = fam_mean(runs.get(f'arch_{model}', []), fam), fam_mean(runs.get(f'lofo_{model}_{fam}', []), fam)
                cells += [f3(i), f3(o), '-' if (i != i or o != o) else f'{o - i:+.3f}']
            lines.append(f'| {fam} | ' + ' | '.join(cells) + ' |')

    # train-family x test-family grid from the ``only_<model>_<family>`` runs
    for model in ('dirgine', 'mlp'):
        grid = np.full((len(FAMS), len(FAMS) + 1), np.nan)
        for i, tr in enumerate(FAMS):
            rows = runs.get(f'only_{model}_{tr}', [])
            for j, te in enumerate(FAMS):
                v = [r['test'][te]['spearman'] for r in rows if te in r.get('test', {})]
                grid[i, j] = np.mean(v) if v else np.nan
            v = [r['test_ood']['all']['spearman'] for r in rows if 'all' in r.get('test_ood', {})]
            grid[i, -1] = np.mean(v) if v else np.nan
        if np.isnan(grid).all():
            continue
        lines += ['', f'## Train on one family (rows) -> test Spearman per family (columns): {model}', '',
                  '| train \\ test | ' + ' | '.join(FAMS) + ' | fineweb |', '|---|' + '---|' * (len(FAMS) + 1)]
        for i, tr in enumerate(FAMS):
            lines.append(f'| {tr} | ' + ' | '.join('-' if np.isnan(x) else f'{x:.3f}' for x in grid[i]) + ' |')
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            im = ax.imshow(grid, cmap='viridis')
            ax.set_xticks(range(len(FAMS) + 1), FAMS + ['fineweb'], rotation=30, ha='right')
            ax.set_yticks(range(len(FAMS)), FAMS)
            ax.set_xlabel('test family'); ax.set_ylabel('train family')
            for (i, j), x in np.ndenumerate(grid):
                if not np.isnan(x):
                    ax.text(j, i, f'{x:.2f}', ha='center', va='center', color='w' if x < np.nanmean(grid) else 'k', fontsize=8)
            fig.colorbar(im, ax=ax, label='test Spearman')
            ax.set_title(f'Cross-family transfer ({model})')
            fig.tight_layout()
            fig.savefig(args.runs / f'transfer_{model}.png', dpi=200)
            plt.close(fig)
        except ImportError:
            pass

    (args.runs / 'suite.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
