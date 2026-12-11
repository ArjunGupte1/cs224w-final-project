#!/usr/bin/env python3
"""Build unified v3 attribution graphs combining:
  1. Original 17 structural + attribution node features (gnn/build_dataset.py)
  2. Arjun's 16 v2 node features + 7 v2 edge features (gnn/dirgat/features.py)
  3. Exact Gemma Scope 2 JumpReLU threshold-margin node features [log_threshold, log_margin, log_act_over_thr]
     + parent->child cliff-flip edge features [edge_over_margin_symlog, edge_flips_child]
  4. Optional full output-sink edges (fullsink) into node N - 1.
"""
import os
import random
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from build_dataset import FAMILIES, FEATURES, symlog
from features import EA2_FEATURES, X2_FEATURES, convert_v2

THR_TABLE = torch.load(os.environ.get("ATTRGNN_THR_PT", "data/jumprelu_thresholds.pt"), map_location="cpu", weights_only=False)["threshold"].float()
THR_NODE_FEATURES = ["log_threshold", "log_margin", "log_act_over_thr"]
THR_EDGE_FEATURES = ["edge_over_margin_symlog", "edge_flips_child"]


def convert_one(f_path: Path, k: int = 16):
    d = torch.load(f_path, map_location="cpu", weights_only=False)
    g = convert_v2(d, k)
    N = int(g.num_nodes)
    nF = len(d["effect"])
    l = d["features"][:, 0].long()
    f = d["features"][:, 2].long()
    acts = d["acts"].float()
    thrs = THR_TABLE[l, f]
    margin = (acts - thrs).clamp_min(1e-6)

    x_thr = torch.zeros(N, 3, dtype=torch.float32)
    x_thr[:nF, 0] = torch.log1p(thrs.clamp_min(0))
    x_thr[:nF, 1] = torch.log1p(margin)
    x_thr[:nF, 2] = torch.log(acts.clamp_min(1e-6) / thrs.clamp_min(1e-6))

    w_mat = d["edge_w"][:, :k].float()
    raw_w = w_mat[w_mat != 0]
    dst = g.edge_index[1].long()
    dst_is_feat = dst < nF
    e_thr = torch.zeros(len(dst), 2, dtype=torch.float32)
    df = dst[dst_is_feat]
    dm = margin[df].clamp_min(1e-3)
    rw = raw_w[dst_is_feat]
    e_thr[dst_is_feat, 0] = symlog(rw / dm)
    e_thr[dst_is_feat, 1] = ((acts[df] - rw) <= thrs[df]).float()

    # Append threshold features cleanly into x2 and ea2 so train_dirgat.py --feats v2 picks them up seamlessly!
    g.x2 = torch.cat([g.x2.float(), x_thr], dim=1)
    g.ea2 = torch.cat([g.ea2.float(), e_thr], dim=1)
    return g


def main():
    t0 = time.time()
    files = sorted(Path(os.environ.get("ATTRGNN_DATA_DIR", "data/hf/data")).glob("*.pt"))
    torch.set_num_threads(4)
    graphs = []
    for idx, fp in enumerate(files):
        graphs.append(convert_one(fp, k=16))
        if (idx + 1) % 1000 == 0:
            print(f"converted {idx+1}/{len(files)} ({time.time()-t0:.1f}s)", flush=True)

    rng = random.Random(0)
    split = {}
    for fam in FAMILIES:
        ids = sorted(g.pid for g in graphs if FAMILIES[g.family] == fam)
        rng.shuffle(ids)
        if fam == "fineweb":
            split.update({p: "test_ood" for p in ids})
            continue
        n_tr, n_va = int(0.7 * len(ids)), int(0.15 * len(ids))
        split.update({p: "train" for p in ids[:n_tr]})
        split.update({p: "val" for p in ids[n_tr : n_tr + n_va]})
        split.update({p: "test" for p in ids[n_tr + n_va :]})

    # Pack compact tensors + gzip so transfer to VM takes ~15 seconds!
    xs, x2s, eis, eas, ea2s, deltas, targets, auxs, fids = [], [], [], [], [], [], [], [], []
    n_nodes, n_edges, n_feats, fams, pids = [], [], [], [], []
    for g in graphs:
        nF = int(g.label_mask.sum())
        xs.append(g.x.float())
        x2s.append(g.x2.float())
        eis.append(g.edge_index.int())
        eas.append(g.edge_attr.float())
        ea2s.append(g.ea2.float())
        deltas.append(g.delta[:nF].float())
        targets.append(g.target.float())
        auxs.append(g.aux.float())
        fids.append(g.fid.int())
        n_nodes.append(int(g.num_nodes))
        n_edges.append(int(g.edge_index.shape[1]))
        n_feats.append(nF)
        fams.append(int(g.family))
        pids.append(g.pid)

    import gzip
    out_gz = Path("/tmp/k16_v3_thr.pt.gz")
    payload = {
        "x": torch.cat(xs, 0),
        "x2": torch.cat(x2s, 0),     # cols 0..15 = v2, cols 16..18 = thr
        "ei": torch.cat(eis, 1),
        "ea": torch.cat(eas, 0),
        "ea2": torch.cat(ea2s, 0),   # cols 0..6 = ea2, cols 7..8 = thr_edge
        "delta": torch.cat(deltas, 0),
        "target": torch.cat(targets, 0),
        "aux": torch.cat(auxs, 0),
        "fid": torch.cat(fids, 0),
        "n_nodes": torch.tensor(n_nodes, dtype=torch.long),
        "n_edges": torch.tensor(n_edges, dtype=torch.long),
        "n_feats": torch.tensor(n_feats, dtype=torch.long),
        "family": torch.tensor(fams, dtype=torch.long),
        "pids": pids,
        "split": split,
        "features": FEATURES,
        "x2_features": X2_FEATURES + THR_NODE_FEATURES,
        "ea2_features": EA2_FEATURES + THR_EDGE_FEATURES,
        "families": FAMILIES,
    }
    with gzip.open(out_gz, "wb", compresslevel=1) as gf:
        torch.save(payload, gf)
    print(f"BUILT {out_gz} ({out_gz.stat().st_size / 1024**2:.1f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
