#!/usr/bin/env python3
"""RQ1: score every feature node of every graph with trained gnn/train.py checkpoints and save a flat bundle.

The bundle (one compressed .npz) holds, for all feature nodes (label_mask) of all splits, in graph order:
graph-level arrays ``pid``, ``family``, ``split``, ``offset`` (node offsets, len = n_graphs + 1) and node-level
arrays ``delta``, ``target`` (= log1p(100 |delta|)), ``influence``, ``direct`` and ``pred__<run>`` per checkpoint.
Input normalisation is exactly train.py's (mean / std of all training-node inputs). It is also written to
``--norm-out`` so the checkpoints can be reused (RQ2) without the training set.

    python gnn/rq1/export_preds.py --data graphs_k16.pt --runs runs/ --out bundle.npz --norm-out norm.pt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import Scorer  # noqa: E402
from train import make_sets  # noqa: E402

SPLITS = ('train', 'val', 'test', 'test_ood')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--runs', type=Path, required=True, help='dir of <run>.json + <run>.pt from train.py')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--norm-out', type=Path, required=True)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    blob = torch.load(args.data, weights_only=False)
    sets = make_sets(blob, 'random')
    xs = torch.cat([g.x for g in sets['train']])
    norm = (xs.mean(0), xs.std(0).clamp_min(1e-6))
    torch.save({'mean': norm[0], 'std': norm[1], 'features': blob['features'],
                'note': 'x_in = (x - mean) / std over all nodes of the 3,326 training graphs (gnn/train.py)'},
               args.norm_out)
    dev = torch.device(args.device)
    nm = (norm[0].to(dev), norm[1].to(dev))
    models = {}
    for js in sorted(args.runs.glob('*.json')):
        if js.name == 'baselines.json':
            continue
        j = json.loads(js.read_text())
        a = j['args']
        # input columns the run was trained on (train.py --drop-features keeps them in FEATURES order)
        keep = [blob['features'].index(f) for f in j.get('features', blob['features'])]
        m = Scorer(len(keep), sets['train'][0].edge_attr.shape[1], a['dim'], a['layers'],
                   model=a['model'], dropout=a.get('dropout', 0.0))
        m.load_state_dict(torch.load(js.with_suffix('.pt'), map_location='cpu'))
        models[js.stem] = (m.to(dev).eval(), torch.tensor(keep, device=dev))
    print('models', list(models), flush=True)
    cols = {k: [] for k in ('delta', 'target', 'influence', 'direct')}
    preds = {k: [] for k in models}
    pid, fam, spl, sizes = [], [], [], []
    with torch.no_grad():
        for s in SPLITS:
            for batch in DataLoader(sets[s], batch_size=32):
                batch = batch.to(dev)
                x = (batch.x - nm[0]) / nm[1]
                outs = {k: m(x[:, kp], batch.edge_index, batch.edge_attr).float().cpu()
                        for k, (m, kp) in models.items()}
                mk, ptr = batch.label_mask.cpu(), batch.ptr.cpu()
                for g in range(batch.num_graphs):
                    sl = slice(int(ptr[g]), int(ptr[g + 1]))
                    gm = mk[sl]
                    for k in cols:
                        cols[k].append(getattr(batch, k).cpu()[sl][gm].float().numpy())
                    for k in preds:
                        preds[k].append(outs[k][sl][gm].numpy())
                    pid.append(batch.pid[g]); fam.append(blob['families'][int(batch.family[g])]); spl.append(s)
                    sizes.append(int(gm.sum()))
            print(s, len(sets[s]), flush=True)
    out = {k: np.concatenate(v).astype(np.float32) for k, v in cols.items()}
    out.update({f'pred__{k}': np.concatenate(v).astype(np.float32) for k, v in preds.items()})
    out.update(pid=np.array(pid), family=np.array(fam), split=np.array(spl),
               offset=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64))
    np.savez_compressed(args.out, **out)
    print('saved', args.out, {k: v.shape for k, v in out.items()})


if __name__ == '__main__':
    main()
