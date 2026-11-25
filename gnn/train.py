#!/usr/bin/env python3
"""Train a node scorer on attribution graphs with a weighted regression + ranking loss, and evaluate it.

    L = (1 - lam) * L_reg / L_reg(const) + lam * L_rank / L_rank(const)

* L_reg: mean squared error between the score s_v and the target t_v = log(1 + 100 |delta_v|) on feature nodes
  (delta = knockout effect / clean logit gap, so 100 |delta| is the effect in percent of the gap).
* L_rank: RankNet pairwise logistic loss on random pairs of feature nodes from the same graph,
  softplus(-(s_i - s_j)) for t_i > t_j, each pair weighted by |t_i - t_j| so near-ties among the many tiny
  effects count little.
* Both are divided by their value for a constant predictor (the variance of t on the training nodes; log 2), so
  each starts near 1 and ``lam`` is a fair mixing weight. lam = 0 is pure regression, lam = 1 pure ranking.

Evaluation, per test graph on its feature nodes, then averaged: Spearman(s, |delta|); P@k = overlap of the top-k
nodes by s and by |delta|; R^2 of s against t (meaningful only when lam < 1). ``--baselines`` instead scores the
attribution baselines (circuit-tracer influence, |direct effect|, random) with the same metrics.
Model selection: the epoch with the best validation Spearman.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from model import Scorer

KS = (10, 20, 50)


def ranks(v):
    r = torch.empty_like(v)
    r[v.argsort()] = torch.arange(len(v), dtype=v.dtype)
    return r


def graph_metrics(score, delta, target):
    """Metrics for one graph's feature nodes."""
    a = delta.abs()
    rs, ra = ranks(score.double()), ranks(a.double())
    rs, ra = rs - rs.mean(), ra - ra.mean()
    out = {'spearman': float((rs * ra).sum() / (rs.norm() * ra.norm()).clamp_min(1e-12))}
    for k in KS:
        out[f'p@{k}'] = len(set(score.topk(k).indices.tolist()) & set(a.topk(k).indices.tolist())) / k
    out['r2'] = float(1 - ((score - target) ** 2).sum() / ((target - target.mean()) ** 2).sum())
    return out


def summarize(per_graph):
    """Mean over graphs, overall and per family."""
    fams = sorted({f for f, _ in per_graph})
    res = {}
    for name, rows in [('all', [m for _, m in per_graph])] + [(f, [m for g, m in per_graph if g == f]) for f in fams]:
        res[name] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} | {'n': len(rows)}
    return res


@torch.no_grad()
def evaluate(model, graphs, families, norm, batch_size=8, score_fn=None):
    if not graphs:
        return {}
    per_graph = []
    for batch in DataLoader(graphs, batch_size=batch_size):
        if score_fn is None:
            s = model((batch.x - norm[0]) / norm[1], batch.edge_index, batch.edge_attr)
        else:
            s = score_fn(batch)
        for g in range(batch.num_graphs):
            sl = slice(int(batch.ptr[g]), int(batch.ptr[g + 1]))
            mk = batch.label_mask[sl]
            per_graph.append((families[int(batch.family[g])],
                              graph_metrics(s[sl][mk], batch.delta[sl][mk], batch.target[sl][mk])))
    return summarize(per_graph)


def rank_loss(s, t, batch, n_pairs, gen):
    """RankNet on n_pairs random same-graph pairs of feature nodes per graph, weighted by |t_i - t_j|."""
    nf = torch.zeros(batch.num_graphs, dtype=torch.long).index_add_(0, batch.batch, batch.label_mask.long())
    start = batch.ptr[:-1]  # feature nodes are the first nf nodes of every graph
    g = torch.arange(batch.num_graphs).repeat_interleave(n_pairs)
    i = start[g] + (torch.rand(len(g), generator=gen) * nf[g]).long()
    j = start[g] + (torch.rand(len(g), generator=gen) * nf[g]).long()
    diff = t[i] - t[j]
    w = diff.abs()
    return (F.softplus(-(s[i] - s[j]) * torch.sign(diff)) * w).sum() / w.sum().clamp_min(1e-12)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, required=True, help='output of build_dataset.py')
    ap.add_argument('--out', type=Path, required=True, help='results JSON')
    ap.add_argument('--model', choices=['dirgine', 'mlp'], default='dirgine')
    ap.add_argument('--lam', type=float, default=0.5, help='ranking-loss weight in [0, 1]')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dim', type=int, default=64)
    ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--patience', type=int, default=4)
    ap.add_argument('--pairs', type=int, default=4096, help='ranking pairs per graph per step')
    ap.add_argument('--max-train', type=int, default=0, help='subsample training graphs (0 = all)')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--baselines', action='store_true')
    ap.add_argument('--families', default='', help='comma list: train/validate/test on these families only')
    ap.add_argument('--clip-target', type=float, default=0, help='clip the training target t at this value (0 = off)')
    ap.add_argument('--cosine', action='store_true', help='cosine learning-rate decay over --epochs')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    blob = torch.load(args.data, weights_only=False)
    fams, split = blob['families'], blob['split']
    sets = {s: [g for g in blob['graphs'] if split[g.pid] == s] for s in ('train', 'val', 'test', 'test_ood')}
    if args.families:
        keep = set(args.families.split(','))
        sets = {k: [g for g in v if fams[g.family] in keep] for k, v in sets.items()}
    if args.max_train:
        rng = np.random.default_rng(args.seed)
        sets['train'] = [sets['train'][i] for i in sorted(rng.choice(len(sets['train']), args.max_train, replace=False))]
    print({k: len(v) for k, v in sets.items()}, flush=True)
    xs = torch.cat([g.x for g in sets['train']])
    norm = (xs.mean(0), xs.std(0).clamp_min(1e-6))
    clip = (lambda t: t.clamp(max=args.clip_target)) if args.clip_target else (lambda t: t)
    t_all = clip(torch.cat([g.target[g.label_mask] for g in sets['train']]))
    reg_const = float(t_all.var())

    if args.baselines:
        fns = {'influence': lambda b: b.influence, 'abs_direct': lambda b: b.direct.abs(),
               'random': lambda b: torch.rand(b.num_nodes, generator=torch.Generator().manual_seed(args.seed))}
        res = {name: {s: evaluate(None, sets[s], fams, norm, score_fn=fn) for s in ('val', 'test', 'test_ood')}
               for name, fn in fns.items()}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({'baselines': res}, indent=1))
        print(json.dumps({n: r['test']['all'] for n, r in res.items()}, indent=1))
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model = Scorer(len(blob['features']), sets['train'][0].edge_attr.shape[1], args.dim, args.layers, graph=args.model == 'dirgine')
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs) if args.cosine else None
    gen = torch.Generator().manual_seed(args.seed)
    history, best, best_state, bad = [], -1.0, None, 0
    for epoch in range(args.epochs):
        model.train()
        t0, tot = time.time(), {'reg': 0.0, 'rank': 0.0, 'loss': 0.0, 'n': 0}
        for batch in DataLoader(sets['train'], batch_size=args.batch_size, shuffle=True,
                                generator=torch.Generator().manual_seed(args.seed * 1000 + epoch)):
            s = model((batch.x - norm[0]) / norm[1], batch.edge_index, batch.edge_attr)
            mk = batch.label_mask
            tgt = clip(batch.target)
            reg = F.mse_loss(s[mk], tgt[mk]) / reg_const
            rk = rank_loss(s, tgt, batch, args.pairs, gen) / np.log(2)
            loss = (1 - args.lam) * reg + args.lam * rk
            opt.zero_grad()
            loss.backward()
            opt.step()
            for k, v in (('reg', reg), ('rank', rk), ('loss', loss)):
                tot[k] += float(v.detach())
            tot['n'] += 1
        if sched:
            sched.step()
        model.eval()
        val = evaluate(model, sets['val'], fams, norm)['all']
        row = {'epoch': epoch, 'sec': time.time() - t0, **{k: tot[k] / tot['n'] for k in ('reg', 'rank', 'loss')},
               **{f'val_{k}': v for k, v in val.items() if k != 'n'}}
        history.append(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
        if val['spearman'] > best:
            best, bad = val['spearman'], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            torch.save({'state_dict': best_state, 'norm': norm, 'args': vars(args), 'epoch': epoch}, args.out.with_suffix('.best.pt'))
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    result = {'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, 'history': history,
              'best_val_spearman': best, 'n_params': sum(p.numel() for p in model.parameters()),
              **{s: evaluate(model, sets[s], fams, norm) for s in ('val', 'test', 'test_ood')}}
    if args.model == 'dirgine':
        result['mix_a'] = [float(torch.sigmoid(l.mix)) for l in model.layers]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    torch.save({'state_dict': model.state_dict(), 'norm': norm, 'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}},
               args.out.with_suffix('.pt'))
    args.out.with_suffix('.best.pt').unlink(missing_ok=True)
    print('TEST', json.dumps({k: round(v, 4) for k, v in result['test']['all'].items()}), flush=True)


if __name__ == '__main__':
    main()
