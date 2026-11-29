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
* optional conditional labels: the mean signed effect of adding the target knockout to each incoming
  feature knockout, normalized by the clean reference margin and transformed like the individual target.
  These values weight the regression error on the individual target.

Split: by prompt, stratified by family, 70/15/15 with a fixed seed. FineWeb graphs are test-only.
"""
import argparse
import random
import sys
from pathlib import Path

import torch
from torch_geometric.data import Data

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ag_pruning.conditional_labels import read_provenance, validated_effects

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


def convert(d, k, conditional=None, provenance=None, *, allow_legacy=False):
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
    feature_edges = (src < nF) & (dst < nF)
    pair_src, pair_dst = src[feature_edges], dst[feature_edges]
    conditional_target = torch.zeros(N)
    conditional_mask = torch.zeros(N, dtype=torch.bool)
    if conditional is not None:
        effects = validated_effects(conditional, d, k, pair_src, pair_dst, provenance,
                                    allow_legacy=allow_legacy).double()
        if pair_dst.numel():
            reference = float(d['m_ref'])
            if not 0 < reference < float('inf'):
                raise ValueError(f"{r['id']}: invalid clean reference margin")
            counts = torch.bincount(pair_dst, minlength=N)
            totals = effects.new_zeros(N).index_add_(0, pair_dst, effects)
            conditional_target = torch.log1p(100 * (totals / counts.clamp_min(1) / reference).abs()).float()
            conditional_mask = counts > 0
    return Data(x=x, edge_index=torch.stack([src, dst]), edge_attr=edge_attr, delta=delta,
                target=torch.log1p(100 * delta.abs()), label_mask=mask,
                conditional_target=conditional_target, conditional_mask=conditional_mask,
                conditional_complete=conditional is not None or not pair_dst.numel(),
                influence=torch.cat([infl, torch.zeros(N - nF)]), direct=torch.cat([d['direct'].float(), torch.zeros(N - nF)]),
                margin=torch.tensor([m]), family=FAMILIES.index(r['family']), pid=r['id'], num_nodes=N)


def stratified_split(ids_by_family, seed):
    rng = random.Random(seed)
    split = {}
    for fam in FAMILIES:
        ids = sorted(ids_by_family.get(fam, ()))
        rng.shuffle(ids)
        if fam == 'fineweb':
            split.update({p: 'test_ood' for p in ids})
            continue
        n_tr, n_va = int(.7 * len(ids)), int(.15 * len(ids))
        split.update({p: 'train' for p in ids[:n_tr]})
        split.update({p: 'val' for p in ids[n_tr:n_tr + n_va]})
        split.update({p: 'test' for p in ids[n_tr + n_va:]})
    return split


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, required=True, help='directory of <id>.pt files')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--k', type=int, default=32, help='incoming edges kept per node (proposal: 32)')
    ap.add_argument('--conditional-dir', type=Path, help='optional per-prompt conditional labels for the same --k')
    ap.add_argument('--allow-legacy-conditional-labels', action='store_true',
                    help='rebuild from a trusted pre-provenance label archive')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    provenance = None
    if args.conditional_dir is not None:
        try:
            provenance = read_provenance(args.conditional_dir, args.k, allow_legacy=args.allow_legacy_conditional_labels)
        except ValueError as exc:
            ap.error(str(exc))
        if provenance is None:
            print('Using legacy conditional labels. Checkpoints and graph inputs cannot be verified.', file=sys.stderr)
    graphs = []
    files = sorted(args.data.glob('*.pt'))
    for i, f in enumerate(files):
        label_file = args.conditional_dir / f.name if args.conditional_dir else None
        conditional = (torch.load(label_file, map_location='cpu', weights_only=True)
                       if label_file and label_file.is_file() else None)
        graphs.append(convert(torch.load(f, map_location='cpu', weights_only=False), args.k, conditional, provenance,
                              allow_legacy=args.allow_legacy_conditional_labels))
        if i % 500 == 0:
            print(i, len(files), flush=True)
    ids_by_family = {fam: [] for fam in FAMILIES}
    for graph in graphs:
        ids_by_family[FAMILIES[graph.family]].append(graph.pid)
    split = stratified_split(ids_by_family, args.seed)
    packed = {'graphs': graphs, 'split': split, 'features': FEATURES, 'families': FAMILIES, 'k': args.k}
    if args.conditional_dir is not None:
        packed['conditional_provenance'] = provenance
    torch.save(packed, args.out)
    counts = {}
    for p, s in split.items():
        counts[s] = counts.get(s, 0) + 1
    print('saved', len(graphs), 'graphs to', args.out, counts,
          'mean edges', sum(g.edge_index.shape[1] for g in graphs) / len(graphs))


if __name__ == '__main__':
    main()
