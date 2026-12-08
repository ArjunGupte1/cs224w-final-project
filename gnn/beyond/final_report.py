#!/usr/bin/env python3
"""Multi-seed comparison table for groups of runs (groups.json: label -> [run names]).

For each group: mean +- std over seeds of test Spearman, P@10, P@50, FineWeb Spearman, per-family test Spearman,
(latency: see bench_latency.py; the per-run numbers were measured while other runs shared the GPU). Paired tests: per test graph, Spearman averaged over the
group's seeds, Wilcoxon signed-rank against the reference group (in-distribution test graphs and FineWeb separately).

    python gnn/beyond/final_report.py --runs runs/ --groups groups.json --ref 'DirGINE 256x4' --out final.md
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

FAMS = ['sva', 'ioi', 'facts', 'antonyms', 'multihop']


def ms(v):
    return f'{np.mean(v):.4f} ± {np.std(v):.4f}' if len(v) > 1 else f'{v[0]:.4f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, required=True)
    ap.add_argument('--groups', type=Path, required=True)
    ap.add_argument('--ref', required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    groups = json.loads(args.groups.read_text())
    data = {}
    for lab, names in groups.items():
        rs = [json.loads((args.runs / f'{n}.json').read_text()) for n in names if (args.runs / f'{n}.json').exists()]
        if rs:
            data[lab] = rs

    def pg_mean(rs, ood):
        ids = sorted(set.intersection(*[set(r['per_graph']) for r in rs]))
        ids = [i for i in ids if i.startswith('fineweb') == ood]
        return {i: np.mean([r['per_graph'][i]['spearman'] for r in rs]) for i in ids}

    ref = data[args.ref]
    lines = ['| model | seeds | test Spearman | P@10 | P@50 | FineWeb Spearman | Δ test vs ref (Wilcoxon p) | '
             'Δ FineWeb vs ref (p) | params |', '|' + '---|' * 9]
    fam_lines = ['| model | ' + ' | '.join(FAMS) + ' |', '|' + '---|' * (len(FAMS) + 1)]
    for lab, rs in data.items():
        t = [r['test']['all'] for r in rs]
        o = [r['test_ood']['all']['spearman'] for r in rs]
        cells = []
        for ood in (False, True):
            a, b = pg_mean(rs, ood), pg_mean(ref, ood)
            ids = sorted(set(a) & set(b))
            x, y = np.array([a[i] for i in ids]), np.array([b[i] for i in ids])
            if lab == args.ref:
                cells.append('—')
            else:
                cells.append(f'{np.mean(x - y):+.4f} (p={wilcoxon(x, y).pvalue:.1e})')
        lines.append(f"| {lab} | {len(rs)} | **{ms([x['spearman'] for x in t])}** | {ms([x['p@10'] for x in t])} | "
                     f"{ms([x['p@50'] for x in t])} | {ms(o)} | {cells[0]} | {cells[1]} | {rs[0]['n_params'] / 1e6:.2f}M |")
        fam_lines.append(f'| {lab} | ' + ' | '.join(ms([r['test'][f]['spearman'] for r in rs]) for f in FAMS) + ' |')
    out = '\n'.join(lines) + '\n\nPer-family test Spearman (mean ± std over seeds):\n\n' + '\n'.join(fam_lines) + '\n'
    args.out.write_text(out)
    print(out)


if __name__ == '__main__':
    main()
