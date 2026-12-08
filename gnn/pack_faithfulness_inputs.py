#!/usr/bin/env python3
"""Precompute per-prompt node rankings for joint-pruning faithfulness evaluation.

Reads processed PyG graphs (graphs_k16.pt), raw per-prompt .pt files, and saved scorer checkpoints,
and writes a compact JSON (plus torch tensor bundle) containing each test prompt's token IDs, answer/foil IDs,
clean margin, candidate features (layer, pos, fid, act), and node rankings for every method.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from visualize_circuit import load_model, score_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--graphs', type=Path, required=True)
    ap.add_argument('--raw', type=Path, required=True)
    ap.add_argument('--dirgine', type=Path, required=True)
    ap.add_argument('--mlp', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--fineweb-n', type=int, default=200, help='number of FineWeb OOD prompts to include')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    blob = torch.load(args.graphs, weights_only=False)
    fams, split = blob['families'], blob['split']
    test = [g for g in blob['graphs'] if split[g.pid] == 'test']
    ood = [g for g in blob['graphs'] if split[g.pid] == 'test_ood']
    rng = np.random.default_rng(args.seed)
    if args.fineweb_n and len(ood) > args.fineweb_n:
        idx = sorted(rng.choice(len(ood), args.fineweb_n, replace=False))
        ood = [ood[i] for i in idx]
    selected = test + ood
    print(f'scoring {len(test)} test + {len(ood)} fineweb = {len(selected)} prompts', flush=True)

    m_gnn, n_gnn = load_model(args.dirgine, blob, 0, 4)
    m_mlp, n_mlp = load_model(args.mlp, blob, 0, 4)
    s_gnn = score_all(m_gnn, n_gnn, selected)
    s_mlp = score_all(m_mlp, n_mlp, selected)

    items = []
    for g in selected:
        d = torch.load(args.raw / f'{g.pid}.pt', map_location='cpu', weights_only=False)
        nF = len(d['effect'])
        eff = d['effect'].numpy()
        infl = d['influence'].numpy()
        direct = d['direct'].numpy()
        gnn_s = s_gnn[g.pid]
        mlp_s = s_mlp[g.pid]
        assert len(gnn_s) == nF and len(mlp_s) == nF

        order_fn = lambda v: np.argsort(-v, kind='stable').astype(np.int16)
        rand_s = rng.random(nF)
        orders = {
            'random': order_fn(rand_s),
            'abs_direct': order_fn(np.abs(direct)),
            'influence': order_fn(infl),
            'mlp': order_fn(mlp_s),
            'dirgine': order_fn(gnn_s),
            'true_abs_ko': order_fn(np.abs(eff)),
            'true_signed_ko': order_fn(eff),
        }
        top1_idx = int(orders['true_abs_ko'][0])
        items.append({
            'id': g.pid,
            'family': fams[g.family],
            'split': split[g.pid],
            'tokens': d['tokens'].to(torch.int32),
            'answer_id': int(d['answer_id']),
            'foil_id': int(d['foil_id']),
            'm_dataset': float(d['m']),
            'm_ko_top1': float(d['m_ko'][top1_idx]),
            'features': d['features'].to(torch.int32),  # (nF, 3): layer, pos, fid
            'acts': d['acts'].float(),                  # (nF,)
            'orders': {k: torch.from_numpy(v) for k, v in orders.items()},
        })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'items': items, 'meta': {
        'dirgine': str(args.dirgine), 'mlp': str(args.mlp),
        'n_test': len(test), 'n_ood': len(ood),
        'methods': list(items[0]['orders'].keys()),
    }}, args.out)
    print(f'wrote {len(items)} items ({args.out.stat().st_size / 1e6:.1f} MB) to {args.out}', flush=True)


if __name__ == '__main__':
    main()
