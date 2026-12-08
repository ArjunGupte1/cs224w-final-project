#!/usr/bin/env python3
"""Scoring latency per prompt (all ~1,000 feature nodes in one forward pass) on GPU and CPU, against prompt length.

Each model spec is ``label=model:dim:layers:feats[:checkpoint.pt]``. A checkpoint is loaded when given; timing does
not depend on the weights, so architectures without a trained checkpoint (e.g. DirGINE 32x4) use random weights.
Per graph we time, with the device synchronised: host->device copy of the graph, input normalisation and the
forward pass (batch size 1). CPU timing uses ``--cpu-threads`` threads on a subsample of graphs.

    python gnn/beyond/bench_latency.py --data k16.pt --out latency.json \
        --model 'DirGINE 32x4=dirgine:32:4:base' --model 'DirGATv2 256x4=dirgat:256:4:base:runs/r1_dirgat.pt'
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models_v2 import ScorerV2  # noqa: E402


def prep(g, feats):
    x = g.x if feats == 'base' else torch.cat([g.x, g.x2], 1)
    ea = g.edge_attr if feats == 'base' else torch.cat([g.edge_attr, g.ea2], 1)
    return x.contiguous(), g.edge_index.contiguous(), ea.contiguous()


@torch.no_grad()
def time_one(model, x, ei, ea, norm, dev, fid=None):
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    xd, eid, ead = x.to(dev, non_blocking=True), ei.to(dev, non_blocking=True), ea.to(dev, non_blocking=True)
    b = torch.zeros(xd.shape[0], dtype=torch.long, device=dev)
    ids = fid.to(dev, non_blocking=True) if fid is not None else None
    s = model((xd - norm[0]) / norm[1], eid, ead, b, 1, ids=ids)
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    else:
        s.sum().item()
    return (time.perf_counter() - t0) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--model', action='append', required=True)
    ap.add_argument('--n-gpu', type=int, default=1214, help='graphs timed on GPU (test + FineWeb = 1214)')
    ap.add_argument('--n-cpu', type=int, default=150)
    ap.add_argument('--cpu-threads', type=int, default=4)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    blob = torch.load(args.data, weights_only=False, mmap=True)
    split = blob['split']
    graphs = [g for g in blob['graphs'] if split[g.pid] in ('test', 'test_ood')]
    train = [g for g in blob['graphs'] if split[g.pid] == 'train']
    tok_col = blob['features'].index('is_token')
    info = [{'pid': g.pid, 'n_tokens': int(g.x[:, tok_col].sum()), 'n_nodes': int(g.num_nodes),
             'n_feature_nodes': int(g.label_mask.sum()), 'n_edges': int(g.edge_index.shape[1])} for g in graphs]
    rng = np.random.default_rng(0)
    cpu_idx = sorted(rng.choice(len(graphs), min(args.n_cpu, len(graphs)), replace=False).tolist())
    gpu_idx = list(range(min(args.n_gpu, len(graphs))))
    results = {'graphs': info, 'cpu_idx': cpu_idx, 'gpu_idx': gpu_idx, 'models': {},
               'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else None,
               'cpu_threads': args.cpu_threads}
    for spec in args.model:
        label, rest = spec.split('=', 1)
        parts = rest.split(':')
        model_name, dim, layers, feats = parts[0], int(parts[1]), int(parts[2]), parts[3]
        ckpt = parts[4] if len(parts) > 4 else None
        data = [prep(g, feats) for g in graphs]
        xs = torch.cat([prep(g, feats)[0] for g in train[::10]])
        norm_cpu = (xs.mean(0), xs.std(0).clamp_min(1e-6))
        n_ids, id_dim, extra = 0, 32, 0
        sd = torch.load(ckpt, map_location='cpu') if ckpt else None
        if sd is not None and 'id_emb.weight' in sd:
            n_ids, id_dim = sd['id_emb.weight'].shape[0] - 1, sd['id_emb.weight'].shape[1]
        if sd is not None:  # e.g. target-encoding columns: pad with zeros (timing only)
            extra = sd['encode.0.weight'].shape[1] - data[0][0].shape[1] - (id_dim if n_ids else 0)
        if extra:
            data = [(torch.cat([x, torch.zeros(len(x), extra)], 1), ei, ea) for x, ei, ea in data]
            xs = torch.cat([xs, torch.zeros(len(xs), extra)], 1)
            norm_cpu = (xs.mean(0), xs.std(0).clamp_min(1e-6))
        fids = [(g.fid.clamp_max(n_ids) if hasattr(g, 'fid') else torch.zeros(g.num_nodes, dtype=torch.long))
                if n_ids else None for g in graphs]  # real lookups; index mapping is irrelevant for timing
        dropout = 0.1 if sd is not None and any('update.3.' in k for k in sd) else 0.0  # dropout shifts indices
        model = ScorerV2(data[0][0].shape[1], data[0][2].shape[1], dim, layers, model_name, dropout=dropout,
                         n_ids=n_ids, id_dim=id_dim)
        if sd is not None:
            model.load_state_dict(sd)
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        row = {'id_emb': n_ids, 'model': model_name, 'dim': dim, 'layers': layers, 'feats': feats, 'checkpoint': ckpt,
               'n_params': n_params}
        if torch.cuda.is_available():
            dev = torch.device('cuda')
            m = model.to(dev)
            norm = (norm_cpu[0].to(dev), norm_cpu[1].to(dev))
            for i in gpu_idx[:20]:
                time_one(m, *data[i], norm, dev, fids[i])
            row['gpu_ms'] = [time_one(m, *data[i], norm, dev, fids[i]) for i in gpu_idx]
            model = model.cpu()
        torch.set_num_threads(args.cpu_threads)
        dev = torch.device('cpu')
        for i in cpu_idx[:3]:
            time_one(model, *data[i], norm_cpu, dev, fids[i])
        row['cpu_ms'] = [time_one(model, *data[i], norm_cpu, dev, fids[i]) for i in cpu_idx]
        results['models'][label] = row
        args.out.write_text(json.dumps(results))
        print(label, n_params, 'gpu median %.2f ms' % np.median(row.get('gpu_ms', [np.nan])),
              'cpu median %.1f ms' % np.median(row['cpu_ms']), flush=True)
    args.out.write_text(json.dumps(results))


if __name__ == '__main__':
    main()
