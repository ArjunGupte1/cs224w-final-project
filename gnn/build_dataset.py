#!/usr/bin/env python3
"""Turn the per-prompt knockout files into PyTorch Geometric graphs for GNN training.

Input: the ``data/<id>.pt`` files of https://huggingface.co/datasets/mridulag/gemma3-1b-attribution-knockouts
(see docs/GEMMA3_COUNTERFACTUAL_DATASET.md for every field). Output: one ``torch.save``'d dict with a list of
``torch_geometric.data.Data`` objects and a fixed train/val/test split.

Graph per prompt (circuit-tracer node order: feature nodes, error nodes, token nodes, output node):

* edges: for every feature node and the output node, its ``--k`` strongest incoming attribution edges
  (source -> target, as stored); zero-weight slots are dropped.
* node features ``x`` (all nodes, see FEATURES): node type, layer, position, activation, the attribution
  baselines (direct effect on the logit gap, circuit-tracer influence) and degree / incoming-weight statistics.
  Everything is computed from the attribution graph alone, never from knockouts.
* edge features ``edge_attr``: signed weight (symlog) and its signed share of the target's total |input|.
* labels: ``delta`` = knockout effect / clean gap for feature nodes (0 elsewhere), ``label_mask`` marks the
  feature nodes, ``target`` = log(1 + 100 |delta|) is the regression / ranking target.

Split: by prompt, stratified by family, 70/15/15 with a fixed seed. FineWeb graphs are test-only.
"""
import argparse
import random
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import torch
from torch_geometric.data import Data

FEATURES = ['is_feature', 'is_error', 'is_token', 'is_output', 'layer', 'position', 'is_last_position',
            'log_activation', 'direct_symlog', 'direct_rank', 'log_influence', 'influence_rank',
            'log_in_degree', 'in_sum_symlog', 'in_abs_sum_symlog', 'log_out_degree', 'out_abs_sum_symlog']
FAMILIES = ['sva', 'ioi', 'facts', 'antonyms', 'multihop', 'fineweb']


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def rank01(v):
    """Within-graph percentile rank in [0, 1] (ties broken by order; fine for continuous scores)."""
    r = torch.empty_like(v)
    r[v.argsort()] = torch.linspace(0, 1, len(v))
    return r


def convert(d, k):
    nF, N, T, L = len(d['effect']), int(d['n_nodes']), int(d['n_pos']), int(d['n_layers'])
    n_err = L * T
    assert N == nF + n_err + T + 1, (N, nF, n_err, T)
    m = float(d['m'])
    # ---- edges: top-k incoming per labelled row (already sorted by |w| descending)
    rows = d['edge_rows'].long()
    src = d['edge_src'][:, :k].long()
    w = d['edge_w'][:, :k].float()
    dst = rows[:, None].expand_as(src)
    keep = w != 0
    src, dst, w = src[keep], dst[keep], w[keep]
    in_abs = torch.zeros(N)
    in_abs[rows] = d['in_abs_sum'].float()
    share = w / in_abs[dst].clamp_min(1e-12)
    edge_attr = torch.stack([symlog(w), share], 1)
    # ---- node features
    x = torch.zeros(N, len(FEATURES))
    col = {f: i for i, f in enumerate(FEATURES)}
    fe, er, tk, out = slice(0, nF), slice(nF, nF + n_err), slice(nF + n_err, nF + n_err + T), N - 1
    x[fe, col['is_feature']] = 1
    x[er, col['is_error']] = 1
    x[tk, col['is_token']] = 1
    x[out, col['is_output']] = 1
    layer = torch.zeros(N)
    pos = torch.zeros(N)
    layer[fe], pos[fe] = d['features'][:, 0].float(), d['features'][:, 1].float()
    layer[er] = torch.arange(L).repeat_interleave(T).float()
    pos[er] = torch.arange(T).repeat(L).float()
    pos[tk] = torch.arange(T).float()
    layer[out], pos[out] = L, T - 1
    x[:, col['layer']] = layer / L
    x[:, col['position']] = pos / max(T - 1, 1)
    x[:, col['is_last_position']] = (pos == T - 1).float()
    x[fe, col['log_activation']] = torch.log1p(d['acts'].float().clamp_min(0))
    direct_rel = d['logit_row'].float() / abs(m)  # every node's direct edge to the gap, relative to the gap
    x[:, col['direct_symlog']] = symlog(100 * direct_rel)
    x[out, col['direct_symlog']] = 0
    x[fe, col['direct_rank']] = rank01(d['direct'].float().abs())
    infl = d['influence'].float()
    x[fe, col['log_influence']] = torch.log10(infl.clamp_min(1e-8)) / 8 + 1
    x[fe, col['influence_rank']] = rank01(infl)
    in_deg = torch.zeros(N).index_add_(0, dst, torch.ones(len(dst)))
    out_deg = torch.zeros(N).index_add_(0, src, torch.ones(len(src)))
    out_abs = torch.zeros(N).index_add_(0, src, w.abs())
    in_sum = torch.zeros(N)
    in_sum[rows] = d['in_sum'].float()
    x[:, col['log_in_degree']] = torch.log1p(in_deg)
    x[:, col['in_sum_symlog']] = symlog(in_sum)
    x[:, col['in_abs_sum_symlog']] = symlog(in_abs)
    x[:, col['log_out_degree']] = torch.log1p(out_deg)
    x[:, col['out_abs_sum_symlog']] = symlog(out_abs)
    # ---- labels
    delta = torch.zeros(N)
    delta[fe] = d['delta'].float()
    mask = torch.zeros(N, dtype=torch.bool)
    mask[fe] = True
    r = d['record']
    return Data(x=x, edge_index=torch.stack([src, dst]), edge_attr=edge_attr, delta=delta,
                target=torch.log1p(100 * delta.abs()), label_mask=mask,
                influence=torch.cat([infl, torch.zeros(N - nF)]), direct=torch.cat([d['direct'].float(), torch.zeros(N - nF)]),
                margin=torch.tensor([m]), family=FAMILIES.index(r['family']), pid=r['id'], num_nodes=N)


def load_convert(f, k):
    return convert(torch.load(f, map_location='cpu', weights_only=False), k)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, required=True, help='directory of <id>.pt files')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--k', type=int, default=32, help='incoming edges kept per node (proposal: 32)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=1, help='parallel processes for the per-file conversion')
    args = ap.parse_args()
    files = sorted(args.data.glob('*.pt'))
    if args.workers > 1:
        torch.set_num_threads(1)
        # tensors come back from workers via shared memory; the default fd-passing strategy exhausts file
        # descriptors on thousands of graphs ("received 0 items of ancdata")
        torch.multiprocessing.set_sharing_strategy('file_system')
        with Pool(args.workers) as pool:  # imap keeps file order, so the output matches a serial build
            graphs = list(pool.imap(partial(load_convert, k=args.k), files, chunksize=16))
    else:
        graphs = []
        for i, f in enumerate(files):
            graphs.append(load_convert(f, args.k))
            if i % 500 == 0:
                print(i, len(files), flush=True)
    rng = random.Random(args.seed)
    split = {}
    for fam in FAMILIES:
        ids = sorted(g.pid for g in graphs if FAMILIES[g.family] == fam)
        rng.shuffle(ids)
        if fam == 'fineweb':
            split.update({p: 'test_ood' for p in ids})
            continue
        n_tr, n_va = int(.7 * len(ids)), int(.15 * len(ids))
        split.update({p: 'train' for p in ids[:n_tr]})
        split.update({p: 'val' for p in ids[n_tr:n_tr + n_va]})
        split.update({p: 'test' for p in ids[n_tr + n_va:]})
    torch.save({'graphs': graphs, 'split': split, 'features': FEATURES, 'families': FAMILIES, 'k': args.k}, args.out)
    counts = {}
    for p, s in split.items():
        counts[s] = counts.get(s, 0) + 1
    print('saved', len(graphs), 'graphs to', args.out, counts,
          'mean edges', sum(g.edge_index.shape[1] for g in graphs) / len(graphs))


if __name__ == '__main__':
    main()
