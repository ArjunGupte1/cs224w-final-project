#!/usr/bin/env python3
"""Build graphs exactly like gnn/build_dataset.py (same x, edge_attr, labels, split) plus extra fields.

Extra fields (used only when train_dirgat.py is run with ``--feats v2``; ``--feats base`` reproduces the original inputs):

* ``x2`` (node, see X2_FEATURES): a signed linear "total effect" estimate propagated through the stored top-64
  attribution edges (T_v = direct_v + sum_{v->w} w_vw / a_w * T_w, a DAG sweep over layers), its rank and sign;
  within-graph z-scores / ranks of activation and direct effect, rank of activation within its layer, peer counts
  at the same (layer, position), full top-64 out-edge statistics. All from the attribution graph, never knockouts.
* ``ea2`` (edge, see EA2_FEATURES): sign, log|w|, w / pre-activation of the target, w / |out| of the source,
  slot rank among the target's inputs, layer delta, position delta.
* ``fid``: transcoder feature identity (layer * 16384 + feature + 1; 0 for non-feature nodes).
* ``aux``: signed target sign(delta) * log(1 + 100 |delta|) for an auxiliary head.
"""
import argparse
import random
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from build_dataset import FAMILIES, FEATURES, convert, rank01, symlog  # noqa: E402

X2_FEATURES = ['lin_te_symlog', 'lin_te_absrank', 'lin_te_sign', 'lin_te_direct_ratio',
               'act_z', 'act_rank', 'act_layer_rank', 'direct_abs_z', 'peers_same_site', 'peers_same_layer',
               'out64_log_degree', 'out64_abs_symlog', 'out64_max_symlog', 'in_frac_error', 'in_frac_token',
               'in_top1_share']
EA2_FEATURES = ['sign', 'log_abs_w', 'w_over_target_pre', 'w_over_source_out', 'slot', 'layer_delta', 'pos_delta']


def zscore(v):
    return (v - v.mean()) / v.std().clamp_min(1e-6)


def linear_total_effect(d, nF, N, m, n_iter=40):
    """Signed linearised effect of every node on the margin through the stored (top-64) edges, relative to |m|.

    For a feature w with pre-activation a_w, the share of w that a source u supplies is w_uw / a_w, so the effect
    of u flowing through w is (w_uw / a_w) * T_w. Error / token nodes are sources only. Iterated to a fixed point
    (the graph is a DAG over layers, so <= n_layers + 1 sweeps suffice)."""
    rows = d['edge_rows'].long()
    src = d['edge_src'].long()
    w = d['edge_w'].float()
    dst = rows[:, None].expand_as(src)
    keep = (w != 0) & (dst < nF)  # feature targets only; the margin row is the direct term
    src, dst, w = src[keep], dst[keep], w[keep]
    pre = torch.zeros(N)
    pre[:nF] = d['acts'].float()
    ratio = w / pre[dst].clamp_min(1e-6)
    direct = d['logit_row'].float() / abs(m)
    direct[N - 1] = 0
    T = direct.clone()
    for _ in range(n_iter):
        T_new = direct.clone().index_add_(0, src, ratio * T[dst])
        if torch.allclose(T_new, T, rtol=1e-5, atol=1e-7):
            T = T_new
            break
        T = T_new
    return T


def convert_v2(d, k):
    g = convert(d, k)
    nF, N, T_, L = len(d['effect']), int(d['n_nodes']), int(d['n_pos']), int(d['n_layers'])
    m = float(d['m'])
    fe = slice(0, nF)
    x2 = torch.zeros(N, len(X2_FEATURES))
    c = {f: i for i, f in enumerate(X2_FEATURES)}
    te = linear_total_effect(d, nF, N, m)
    direct_rel = d['logit_row'].float() / abs(m)
    x2[:, c['lin_te_symlog']] = symlog(100 * te)
    x2[fe, c['lin_te_absrank']] = rank01(te[fe].abs())
    x2[:, c['lin_te_sign']] = torch.sign(te)
    x2[fe, c['lin_te_direct_ratio']] = symlog((te[fe] - direct_rel[fe]) / (direct_rel[fe].abs() + 1e-3))
    acts = d['acts'].float().clamp_min(0)
    la = torch.log1p(acts)
    x2[fe, c['act_z']] = zscore(la)
    x2[fe, c['act_rank']] = rank01(acts)
    layer = d['features'][:, 0].long()
    pos = d['features'][:, 1].long()
    for l in layer.unique():
        idx = (layer == l).nonzero().squeeze(1)
        if len(idx) > 1:
            x2[idx, c['act_layer_rank']] = rank01(acts[idx])
        x2[idx, c['peers_same_layer']] = torch.log1p(torch.tensor(float(len(idx))))
    site = layer * 10000 + pos
    _, inv, cnt = site.unique(return_inverse=True, return_counts=True)
    x2[fe, c['peers_same_site']] = torch.log1p(cnt[inv].float())
    x2[fe, c['direct_abs_z']] = zscore(torch.log1p(100 * d['direct'].float().abs() / abs(m)))
    # full stored top-64 edges
    rows = d['edge_rows'].long()
    src64 = d['edge_src'].long()
    w64 = d['edge_w'].float()
    dst64 = rows[:, None].expand_as(src64)
    kp = w64 != 0
    s64, d64, ww = src64[kp], dst64[kp], w64[kp]
    out_deg = torch.zeros(N).index_add_(0, s64, torch.ones(len(s64)))
    out_abs = torch.zeros(N).index_add_(0, s64, ww.abs())
    out_max = torch.zeros(N).scatter_reduce_(0, s64, ww.abs(), reduce='amax')
    x2[:, c['out64_log_degree']] = torch.log1p(out_deg)
    x2[:, c['out64_abs_symlog']] = symlog(out_abs)
    x2[:, c['out64_max_symlog']] = symlog(out_max)
    n_err = L * T_
    is_err = (s64 >= nF) & (s64 < nF + n_err)
    is_tok = (s64 >= nF + n_err) & (s64 < N - 1)
    in_abs64 = torch.zeros(N).index_add_(0, d64, ww.abs()).clamp_min(1e-12)
    x2[:, c['in_frac_error']] = torch.zeros(N).index_add_(0, d64, ww.abs() * is_err) / in_abs64
    x2[:, c['in_frac_token']] = torch.zeros(N).index_add_(0, d64, ww.abs() * is_tok) / in_abs64
    in_abs = torch.zeros(N)
    in_abs[rows] = d['in_abs_sum'].float()
    x2[rows, c['in_top1_share']] = w64[:, 0].abs() / in_abs[rows].clamp_min(1e-12)
    # edge extras for the k edges that build_dataset kept (same order: row-major over (row, slot), zeros dropped)
    w = w64[:, :k]
    slot = torch.arange(k).float()[None].expand_as(w)
    keep = w != 0
    src, dst, w, slot = src64[:, :k][keep], dst64[:, :k][keep], w[keep], slot[keep]
    assert torch.equal(torch.stack([src, dst]), g.edge_index)
    lay_all = torch.zeros(N)
    pos_all = torch.zeros(N)
    lay_all[fe], pos_all[fe] = layer.float(), pos.float()
    er = slice(nF, nF + n_err)
    tk = slice(nF + n_err, nF + n_err + T_)
    lay_all[er] = torch.arange(L).repeat_interleave(T_).float()
    pos_all[er] = torch.arange(T_).repeat(L).float()
    lay_all[tk] = -1
    pos_all[tk] = torch.arange(T_).float()
    lay_all[N - 1], pos_all[N - 1] = L, T_ - 1
    pre = torch.ones(N)
    pre[fe] = acts.clamp_min(1e-6)
    pre[N - 1] = abs(m)
    ea2 = torch.stack([torch.sign(w), torch.log10(w.abs().clamp_min(1e-8)) / 4,
                       symlog(w / pre[dst]), w / out_abs[src].clamp_min(1e-12), slot / k,
                       (lay_all[dst] - lay_all[src]) / L, (pos_all[dst] - pos_all[src]) / max(T_ - 1, 1)], 1)
    g.x2 = x2
    g.ea2 = ea2
    g.aux = torch.sign(g.delta) * g.target
    # transcoder feature identity (layer * 16384 + feature id + 1) for feature nodes, 0 for error / token / output nodes
    fid = torch.zeros(N, dtype=torch.long)
    fid[fe] = layer * 16384 + d['features'][:, 2].long() + 1
    g.fid = fid
    return g


def load_convert(f, k):
    return convert_v2(torch.load(f, map_location='cpu', weights_only=False), k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--k', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    files = sorted(args.data.glob('*.pt'))
    torch.set_num_threads(1)
    torch.multiprocessing.set_sharing_strategy('file_system')
    with Pool(args.workers) as pool:
        graphs = list(pool.imap(partial(load_convert, k=args.k), files, chunksize=16))
    # identical split logic to build_dataset.py (depends only on pids, families and seed)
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
    torch.save({'graphs': graphs, 'split': split, 'features': FEATURES, 'x2_features': X2_FEATURES,
                'ea2_features': EA2_FEATURES, 'families': FAMILIES, 'k': args.k}, args.out)
    counts = {}
    for p, s in split.items():
        counts[s] = counts.get(s, 0) + 1
    print('saved', len(graphs), 'graphs to', args.out, counts,
          'mean edges', sum(g.edge_index.shape[1] for g in graphs) / len(graphs))


if __name__ == '__main__':
    main()
