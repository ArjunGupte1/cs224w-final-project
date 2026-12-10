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

Experiment options (see gnn/README.md and gnn/run_suite.sh):

* ``--model``: any of model.MODELS (Directed GINE, its in/out/undirected variants, GCN, SAGE, GATv2, MLP).
* ``--split``: ``random`` (the fixed 70/15/15 split), ``lofo:<family>`` (that family is removed from train and
  val; the test set is unchanged, so its rows are out-of-family and the rest in-family), ``only:<family>`` (train
  and val on that family only; test unchanged: one row of the train-family x test-family grid).
* ``--drop-features``: comma-separated FEATURES names, or the group ``attribution`` (direct effect and influence,
  raw and rank), removed from the node inputs. Tests whether message passing can recover what they encode.
* ``--max-train``: subsample training graphs (learning curves; equal-size training sets across families).
* ``--device``: auto | cpu | cuda | mps.

The results JSON stores per-graph test metrics (``per_graph``, keyed by prompt id) for paired significance tests.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from model import MODELS, Scorer

ATTRIBUTION_FEATURES = ['direct_symlog', 'direct_rank', 'log_influence', 'influence_rank']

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
    fams = sorted({f for f, _, _ in per_graph})
    res = {}
    for name, rows in [('all', [m for _, _, m in per_graph])] + [(f, [m for g, _, m in per_graph if g == f]) for f in fams]:
        res[name] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} | {'n': len(rows)}
    return res


@torch.no_grad()
def evaluate(model, graphs, families, norm, batch_size=8, score_fn=None, device='cpu', keep=None, per_graph_out=None):
    """Summary metrics; if ``per_graph_out`` is a dict, also fills {pid: {metric: value}}."""
    if not graphs:
        return {}
    per_graph = []
    for batch in DataLoader(graphs, batch_size=batch_size):
        batch = batch.to(device)
        if score_fn is None:
            x = (batch.x - norm[0]) / norm[1]
            s = model(x if keep is None else x[:, keep], batch.edge_index, batch.edge_attr)
        else:
            s = score_fn(batch)
        s = s.float().cpu()
        delta, target, mask, ptr = batch.delta.cpu(), batch.target.cpu(), batch.label_mask.cpu(), batch.ptr.cpu()
        for g in range(batch.num_graphs):
            sl = slice(int(ptr[g]), int(ptr[g + 1]))
            mk = mask[sl]
            met = graph_metrics(s[sl][mk], delta[sl][mk], target[sl][mk])
            per_graph.append((families[int(batch.family[g])], batch.pid[g], met))
    if per_graph_out is not None:
        per_graph_out.update({pid: {k: round(v, 5) for k, v in m.items()} for _, pid, m in per_graph})
    return summarize(per_graph)


def pick_device(name):
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def make_sets(blob, split_mode):
    """train / val / test / test_ood lists for the requested split mode (see module docstring)."""
    fams, split = blob['families'], blob['split']
    sets = {s: [g for g in blob['graphs'] if split[g.pid] == s] for s in ('train', 'val', 'test', 'test_ood')}
    if split_mode == 'random':
        return sets
    mode, _, fam = split_mode.partition(':')
    assert fam in fams, f'unknown family {fam!r}; choose from {fams}'
    if mode == 'lofo':
        keep = lambda g: fams[int(g.family)] != fam
    elif mode == 'only':
        keep = lambda g: fams[int(g.family)] == fam
    else:
        raise ValueError(split_mode)
    for s in ('train', 'val'):
        sets[s] = [g for g in sets[s] if keep(g)]
    return sets


def rank_loss(s, t, batch, n_pairs, gen):
    """RankNet on n_pairs random same-graph pairs of feature nodes per graph, weighted by |t_i - t_j|."""
    # pair indices are drawn on the CPU (``gen`` is a CPU generator) and moved to the scores' device
    nf = torch.zeros(batch.num_graphs, dtype=torch.long).index_add_(0, batch.batch.cpu(), batch.label_mask.long().cpu())
    start = batch.ptr[:-1].cpu()  # feature nodes are the first nf nodes of every graph
    g = torch.arange(batch.num_graphs).repeat_interleave(n_pairs)
    i = (start[g] + (torch.rand(len(g), generator=gen) * nf[g]).long()).to(s.device)
    j = (start[g] + (torch.rand(len(g), generator=gen) * nf[g]).long()).to(s.device)
    diff = t[i] - t[j]
    w = diff.abs()
    return (F.softplus(-(s[i] - s[j]) * torch.sign(diff)) * w).sum() / w.sum().clamp_min(1e-12)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, required=True, help='output of build_dataset.py')
    ap.add_argument('--out', type=Path, required=True, help='results JSON')
    ap.add_argument('--model', choices=MODELS, default='dirgine')
    ap.add_argument('--split', default='random', help='random | lofo:<family> | only:<family>')
    ap.add_argument('--drop-features', default='', help="comma-separated feature names, or 'attribution'")
    ap.add_argument('--dropout', type=float, default=0.0)
    ap.add_argument('--wd', type=float, default=0.0, help='AdamW weight decay')
    ap.add_argument('--cosine', action='store_true', help='cosine learning-rate decay over --epochs')
    ap.add_argument('--device', default='auto', help='auto | cpu | cuda | mps')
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
    ap.add_argument('--select', choices=['spearman', 'r2'], default='spearman',
                    help='validation metric for checkpoint selection and early stopping')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    blob = torch.load(args.data, weights_only=False)
    fams = blob['families']
    sets = make_sets(blob, args.split)
    drop = set()
    for name in filter(None, args.drop_features.split(',')):
        drop |= set(ATTRIBUTION_FEATURES) if name == 'attribution' else {name}
    unknown = drop - set(blob['features'])
    assert not unknown, f'unknown features {sorted(unknown)}'
    keep = [i for i, f in enumerate(blob['features']) if f not in drop]
    if args.max_train and args.max_train < len(sets['train']):
        rng = np.random.default_rng(args.seed)
        sets['train'] = [sets['train'][i] for i in sorted(rng.choice(len(sets['train']), args.max_train, replace=False))]
    print({k: len(v) for k, v in sets.items()}, flush=True)
    print('device', device, '| features kept', len(keep), 'of', len(blob['features']), flush=True)
    xs = torch.cat([g.x for g in sets['train']])
    norm = (xs.mean(0).to(device), xs.std(0).clamp_min(1e-6).to(device))
    t_all = torch.cat([g.target[g.label_mask] for g in sets['train']])
    reg_const = float(t_all.var())

    if args.baselines:
        fns = {'influence': lambda b: b.influence, 'abs_direct': lambda b: b.direct.abs(),
               'random': lambda b: torch.rand(b.num_nodes, generator=torch.Generator().manual_seed(args.seed))}
        res, per = {}, {}
        for name, fn in fns.items():
            per[name] = {}
            res[name] = {s: evaluate(None, sets[s], fams, norm, score_fn=fn,
                                     per_graph_out=per[name] if s in ('test', 'test_ood') else None)
                         for s in ('val', 'test', 'test_ood')}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({'baselines': res, 'per_graph': per}, indent=1))
        print(json.dumps({n: r['test']['all'] for n, r in res.items()}, indent=1))
        return

    model = Scorer(len(keep), sets['train'][0].edge_attr.shape[1], args.dim, args.layers, model=args.model,
                   dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs) if args.cosine else None
    ev = dict(device=device, keep=keep, batch_size=max(8, args.batch_size))
    gen = torch.Generator().manual_seed(args.seed)
    # fixed probe of training graphs, scored like val each epoch: train vs val Spearman separates under- from overfitting
    train_probe = sets['train'][::max(1, len(sets['train']) // 300)][:300]
    # --select r2 (added for RQ1's pure-regression runs) keeps the epoch with the best mean per-graph validation R^2;
    # the default (spearman) is the original behaviour, unchanged.
    history, best, best_state, bad = [], (-1.0 if args.select == 'spearman' else -float('inf')), None, 0
    for epoch in range(args.epochs):
        model.train()
        t0, tot = time.time(), {'reg': 0.0, 'rank': 0.0, 'loss': 0.0, 'n': 0}
        for batch in DataLoader(sets['train'], batch_size=args.batch_size, shuffle=True,
                                generator=torch.Generator().manual_seed(args.seed * 1000 + epoch)):
            batch = batch.to(device)
            s = model(((batch.x - norm[0]) / norm[1])[:, keep], batch.edge_index, batch.edge_attr)
            mk = batch.label_mask
            reg = F.mse_loss(s[mk], batch.target[mk]) / reg_const
            rk = rank_loss(s, batch.target, batch, args.pairs, gen) / np.log(2)
            loss = (1 - args.lam) * reg + args.lam * rk
            opt.zero_grad()
            loss.backward()
            opt.step()
            for k, v in (('reg', reg), ('rank', rk), ('loss', loss)):
                tot[k] += float(v.detach())
            tot['n'] += 1
        if sched is not None:
            sched.step()
        model.eval()
        val = evaluate(model, sets['val'], fams, norm, **ev)['all']
        trn = evaluate(model, train_probe, fams, norm, **ev)['all']
        row = {'epoch': epoch, 'sec': time.time() - t0, **{k: tot[k] / tot['n'] for k in ('reg', 'rank', 'loss')},
               **{f'train_{k}': trn[k] for k in ('spearman', 'p@10', 'p@50')},
               **{f'val_{k}': v for k, v in val.items() if k != 'n'}}
        history.append(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
        if val[args.select] > best:
            best, bad = val[args.select], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    per = {}
    result = {'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, 'history': history,
              'best_val_spearman': max(r['val_spearman'] for r in history) if args.select != 'spearman' else best,
              'best_val_selected': best, 'select': args.select, 'n_params': sum(p.numel() for p in model.parameters()),
              'n_graphs': {k: len(v) for k, v in sets.items()}, 'features': [blob['features'][i] for i in keep],
              **{s: evaluate(model, sets[s], fams, norm, per_graph_out=per if s in ('test', 'test_ood') else None, **ev)
                 for s in ('val', 'test', 'test_ood')}}
    result['per_graph'] = per
    if args.model == 'dirgine':
        result['mix_a'] = [float(torch.sigmoid(l.mix)) for l in model.layers]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    torch.save(model.state_dict(), args.out.with_suffix('.pt'))
    print('TEST', json.dumps({k: round(v, 4) for k, v in result['test']['all'].items()}), flush=True)


if __name__ == '__main__':
    main()
