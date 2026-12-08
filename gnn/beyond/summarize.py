#!/usr/bin/env python3
"""Table of every train_v2 run (and ensembles) in a runs dir: test Spearman / P@10 / P@50, FineWeb OOD Spearman,
latency, params, epoch kept, train-probe vs val Spearman at the kept epoch; paired Wilcoxon vs a reference run.

    python gnn/beyond/summarize.py --runs runs/ --ref r1_dirgine --out runs/summary.md
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, required=True)
    ap.add_argument('--ref', default='r1_dirgine')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    runs = {}
    for f in sorted(args.runs.glob('*.json')):
        r = json.loads(f.read_text())
        if 'test' in r and 'history' in r:
            runs[f.stem] = r
    ref = runs.get(args.ref)
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None
    rows = []
    for name, r in runs.items():
        h = r['history']
        k = max(h, key=lambda x: x['val_spearman'])
        t, o = r['test']['all'], r['test_ood']['all']
        p = ''
        if ref is not None and name != args.ref and wilcoxon is not None:
            ids = sorted(set(r['per_graph']) & set(ref['per_graph']))
            ids = [i for i in ids if not i.startswith('fineweb')]
            a = np.array([r['per_graph'][i]['spearman'] for i in ids])
            b = np.array([ref['per_graph'][i]['spearman'] for i in ids])
            p = f"{np.mean(a - b):+.4f} (p={wilcoxon(a, b).pvalue:.1e})"
        rows.append((t['spearman'], f"| {name} | {r['args']['model']} | {r['args'].get('feats', 'base')} | "
                     f"{r['n_params'] / 1e6:.2f}M | {k['epoch'] + 1}/{len(h)} | {k['train_spearman']:.3f} | "
                     f"{k['val_spearman']:.3f} | **{t['spearman']:.4f}** | {t['p@10']:.3f} | {t['p@50']:.3f} | "
                     f"{o['spearman']:.4f} | {r['latency']['ms_per_prompt_bs1']:.2f} / "
                     f"{r['latency']['ms_per_prompt_bs8']:.2f} | {p} |"))
    lines = ['| run | model | feats | params | kept/ran | train@kept | val | test Spearman | P@10 | P@50 | '
             f'FineWeb | ms/prompt (bs1 / bs8) | vs {args.ref} (paired, test) |',
             '|' + '---|' * 13]
    lines += [r for _, r in sorted(rows, reverse=True)]
    for f in sorted(args.runs.glob('ens*.json')):
        e = json.loads(f.read_text())
        t, o = e['test']['all'], e['test_ood']['all']
        lines.append(f"| {f.stem}: {'+'.join(e['members'])} | ensemble | | | | | {e['val']['all']['spearman']:.3f} | "
                     f"**{t['spearman']:.4f}** | {t['p@10']:.3f} | {t['p@50']:.3f} | {o['spearman']:.4f} | | |")
    args.out.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
