#!/usr/bin/env python3
"""Rank-average ensembles of saved per-node predictions (``*.preds.pt`` from train_v2.py).

Each member's scores are turned into within-graph percentile ranks and averaged; metrics are the reference
gnn/train.py ``graph_metrics`` on the same graphs. Greedy forward selection (with replacement) on validation
Spearman picks the members, so test / OOD numbers stay held out.

    python gnn/beyond/ensemble.py --data graphs.pt --runs runs/ --out ens.json [--pool a b c]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from train import graph_metrics, summarize  # noqa: E402


def r01(v):
    v = v.float()
    r = torch.empty_like(v)
    r[v.argsort()] = torch.linspace(0, 1, len(v))
    return r


def score(members, preds, labels, split):
    per = []
    for pid, (fam, delta, t) in labels[split].items():
        s = sum(r01(preds[m][split][pid]) for m in members) / len(members)
        per.append((fam, pid, graph_metrics(s, delta, t)))
    return summarize(per)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--runs', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--pool', nargs='*', default=None, help='run names (stems) to consider; default all')
    ap.add_argument('--max-members', type=int, default=8)
    ap.add_argument('--no-select', action='store_true', help='plain rank average of the whole pool')
    args = ap.parse_args()
    blob = torch.load(args.data, weights_only=False)
    fams, split = blob['families'], blob['split']
    labels = {s: {} for s in ('val', 'test', 'test_ood')}
    for g in blob['graphs']:
        s = split[g.pid]
        if s in labels:
            m = g.label_mask
            labels[s][g.pid] = (fams[int(g.family)], g.delta[m], g.target[m])
    files = sorted(args.runs.glob('*.preds.pt'))
    preds = {f.name[:-len('.preds.pt')]: torch.load(f) for f in files}
    if args.pool:
        preds = {k: v for k, v in preds.items() if k in args.pool}
    full = {k for k, v in preds.items() if all(set(labels[s_]) <= set(v[s_]) for s_ in labels)}
    if not args.pool:  # e.g. leave-one-family-out runs lack the held-out family's validation graphs
        preds = {k: v for k, v in preds.items() if k in full}
    missing = set(args.pool or []) - set(preds)
    assert not missing, f'no predictions for {sorted(missing)}'
    single = {k: score([k], preds, labels, 'val')['all']['spearman'] for k in preds}
    order = sorted(single, key=single.get, reverse=True)
    chosen, best, trace = [], -1, []
    if args.no_select:
        chosen = sorted(preds)
        trace = [{'members': chosen, 'val': score(chosen, preds, labels, 'val')['all']['spearman']}]
    while not args.no_select and len(chosen) < args.max_members:
        cand = None
        for k in order:
            v = score(chosen + [k], preds, labels, 'val')['all']['spearman']
            if v > best + 1e-5:
                best, cand = v, k
        if cand is None:
            break
        chosen.append(cand)
        trace.append({'members': list(chosen), 'val': best})
        print(trace[-1], flush=True)
    res = {s: score(chosen, preds, labels, s) for s in ('val', 'test', 'test_ood')}
    out = {'single_val': single, 'trace': trace, 'members': chosen, **res}
    args.out.write_text(json.dumps(out, indent=1))
    print('ENSEMBLE', chosen, 'test', {k: round(v, 4) for k, v in res['test']['all'].items()},
          'ood', round(res['test_ood']['all']['spearman'], 4))


if __name__ == '__main__':
    main()
