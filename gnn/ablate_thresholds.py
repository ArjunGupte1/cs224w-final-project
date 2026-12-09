#!/usr/bin/env python3
"""GPU-resident controlled A/B evaluation of:
  1. JumpReLU threshold-margin node features & parent->child cliff-flip edge features
  2. Output-sink truncation fix (keeping ALL nonzero feature->output edges into node N-1 instead of top-16)
  3. Truly graph-blind intrinsic Node MLP vs. DirGINE (zero precomputed influence/direct/degree features!)

Preloads all split tensors directly onto CUDA so 80 epochs take ~15 seconds per run instead of 15 minutes!
"""
import argparse
import gzip
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def mlp_block(dim, dropout=0.0):
    drop = [nn.Dropout(dropout)] if dropout > 0 else []
    return nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), *drop, nn.Linear(dim, dim))


class DirGINELayer(nn.Module):
    def __init__(self, dim, edge_dim, dropout=0.0):
        super().__init__()
        self.edge_in = nn.Linear(edge_dim, dim)
        self.edge_out = nn.Linear(edge_dim, dim)
        self.update = mlp_block(dim, dropout)
        self.norm = nn.LayerNorm(dim)
        self.eps = nn.Parameter(torch.zeros(1))
        self.mix = nn.Parameter(torch.zeros(1))

    def forward(self, h, edge_index, edge_attr):
        src, dst = edge_index
        agg = (1 + self.eps) * h
        msg_in = torch.relu(h[src] + self.edge_in(edge_attr))
        agg_in = torch.zeros_like(h).index_add_(0, dst, msg_in)
        msg_out = torch.relu(h[dst] + self.edge_out(edge_attr))
        agg_out = torch.zeros_like(h).index_add_(0, src, msg_out)
        a = torch.sigmoid(self.mix)
        agg = agg + a * agg_in + (1 - a) * agg_out
        return self.norm(h + self.update(agg))


class NoGraphLayer(nn.Module):
    def __init__(self, dim, dropout=0.0):
        super().__init__()
        self.update = mlp_block(dim, dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, edge_index=None, edge_attr=None):
        return self.norm(h + self.update(h))


class Scorer(nn.Module):
    def __init__(self, in_dim, edge_dim, dim=256, layers=4, model="dirgine", dropout=0.0):
        super().__init__()
        self.model = model
        self.encode = nn.Sequential(nn.Linear(in_dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.layers = nn.ModuleList(
            DirGINELayer(dim, edge_dim, dropout) if model == "dirgine" else NoGraphLayer(dim, dropout)
            for _ in range(layers)
        )
        self.head = nn.Linear(dim, 1)

    def forward(self, x, edge_index, edge_attr):
        h = self.encode(x)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        return self.head(h).squeeze(-1)


def load_packed(path: Path):
    if str(path).endswith(".gz"):
        with gzip.open(path, "rb") as f:
            buf = io.BytesIO(f.read())
        return torch.load(buf, map_location="cpu", weights_only=False)
    return torch.load(path, map_location="cpu", weights_only=False)


def build_gpu_splits(packed, lr_blob, device, full_sink: bool):
    x_all = packed["x"]
    ei_all = packed["edge_index"]
    ea_all = packed["edge_attr"]
    d_all = packed["delta"]
    t_all = packed["target"]
    np_ = packed["node_ptr"]
    ep_ = packed["edge_ptr"]
    fp_ = packed["feat_ptr"]
    fams = packed["family"]
    pids = packed["pids"]
    split = packed["split"]
    lr_all = lr_blob["logit_rows"]
    lr_ptr = lr_blob["ptr"]

    by_split = {"train": [], "val": [], "test": [], "test_ood": []}
    for i, pid in enumerate(pids):
        n0, n1 = int(np_[i]), int(np_[i + 1])
        e0, e1 = int(ep_[i]), int(ep_[i + 1])
        f0, f1 = int(fp_[i]), int(fp_[i + 1])
        N = n1 - n0
        nF = f1 - f0
        ei = ei_all[:, e0:e1].long()
        ea = ea_all[e0:e1]

        if full_sink:
            # Replace truncated incoming edges into output node (N - 1) with ALL nonzero logit_row edges!
            not_out = ei[1] != (N - 1)
            ei_keep = ei[:, not_out]
            ea_keep = ea[not_out]
            lr_g = lr_all[int(lr_ptr[i]) : int(lr_ptr[i + 1])]  # length N (or N-1)
            lr_src = torch.where(lr_g[: N - 1] != 0)[0].long()
            lr_w = lr_g[lr_src]
            in_abs_out = lr_w.abs().sum().clamp_min(1e-12)
            lr_dst = torch.full_like(lr_src, N - 1)
            lr_ea = torch.zeros(len(lr_src), 4, dtype=torch.float32)
            lr_ea[:, 0] = symlog(lr_w)
            lr_ea[:, 1] = lr_w / in_abs_out
            ei = torch.cat([ei_keep, torch.stack([lr_src, lr_dst], 0)], dim=1)
            ea = torch.cat([ea_keep, lr_ea], dim=0)

        by_split[split[pid]].append({
            "x": x_all[n0:n1],
            "ei": ei,
            "ea": ea,
            "delta": d_all[f0:f1],
            "target": t_all[f0:f1],
            "N": N,
            "nF": nF,
            "fam": int(fams[i]),
            "pid": pid,
        })

    # Pack each split onto GPU once!
    gpu_sets = {}
    for sname, glist in by_split.items():
        xs, eis, eas, deltas, targets = [], [], [], [], []
        n_ptr, e_ptr = [0], [0]
        nFs, fams_s, pids_s = [], [], []
        off = 0
        for g in glist:
            xs.append(g["x"])
            eis.append(g["ei"] + off)  # global within split; for batching we subtract & re-offset or pre-chunk!
            eas.append(g["ea"])
            deltas.append(g["delta"])
            targets.append(g["target"])
            off += g["N"]
            n_ptr.append(off)
            e_ptr.append(e_ptr[-1] + g["ei"].shape[1])
            nFs.append(g["nF"])
            fams_s.append(g["fam"])
            pids_s.append(g["pid"])
        # Store local ei on GPU for ultra-fast batch assembly on GPU!
        local_eis = torch.cat([g["ei"] for g in glist], dim=1).to(device)
        x_cat = torch.cat(xs, 0).to(device)
        ea_cat = torch.cat(eas, 0).to(device)
        mask_cat = torch.zeros(off, dtype=torch.bool, device=device)
        targ_cat = torch.zeros(off, dtype=torch.float32, device=device)
        for idx, g in enumerate(glist):
            s0 = n_ptr[idx]
            mask_cat[s0 : s0 + g["nF"]] = True
            targ_cat[s0 : s0 + g["nF"]] = g["target"].to(device)
        gpu_sets[sname] = {
            "x": x_cat,
            "local_ei": local_eis,
            "ea": ea_cat,
            "mask": mask_cat,
            "target_full": targ_cat,
            "n_ptr": torch.tensor(n_ptr, dtype=torch.long, device=device),
            "e_ptr": torch.tensor(e_ptr, dtype=torch.long, device=device),
            "nF": torch.tensor(nFs, dtype=torch.long, device=device),
            "N": torch.tensor([g["N"] for g in glist], dtype=torch.long, device=device),
            "E": torch.tensor([g["ei"].shape[1] for g in glist], dtype=torch.long, device=device),
            "deltas_cpu": [g["delta"] for g in glist],
            "targets_cpu": [g["target"] for g in glist],
            "fams": fams_s,
            "pids": pids_s,
            "num_graphs": len(glist),
        }
    return gpu_sets


def make_gpu_batch(sp, g_idx_tensor, node_cols, edge_cols):
    # g_idx_tensor: 1D long tensor on GPU of graph indices in this batch
    B = len(g_idx_tensor)
    Ns = sp["N"][g_idx_tensor]
    Es = sp["E"][g_idx_tensor]
    nFs = sp["nF"][g_idx_tensor]
    n_starts = sp["n_ptr"][g_idx_tensor]
    e_starts = sp["e_ptr"][g_idx_tensor]

    b_n_ptr = torch.zeros(B + 1, dtype=torch.long, device=Ns.device)
    b_n_ptr[1:] = Ns.cumsum(0)
    total_N = int(b_n_ptr[-1])

    # Vectorized gather of node indices on GPU!
    g_of_node = torch.repeat_interleave(torch.arange(B, device=Ns.device), Ns)
    local_node = torch.arange(total_N, device=Ns.device) - b_n_ptr[:-1][g_of_node]
    global_node_idx = n_starts[g_of_node] + local_node

    b_e_ptr = torch.zeros(B + 1, dtype=torch.long, device=Es.device)
    b_e_ptr[1:] = Es.cumsum(0)
    total_E = int(b_e_ptr[-1])
    g_of_edge = torch.repeat_interleave(torch.arange(B, device=Es.device), Es)
    local_edge = torch.arange(total_E, device=Es.device) - b_e_ptr[:-1][g_of_edge]
    global_edge_idx = e_starts[g_of_edge] + local_edge

    x = sp["x"][global_node_idx][:, node_cols]
    ei = sp["local_ei"][:, global_edge_idx] + b_n_ptr[:-1][g_of_edge].unsqueeze(0)
    ea = sp["ea"][global_edge_idx][:, edge_cols]
    mask = sp["mask"][global_node_idx]
    target_full = sp["target_full"][global_node_idx]
    return x, ei, ea, mask, target_full, b_n_ptr, nFs


def ranks(v):
    r = torch.empty_like(v)
    r[v.argsort()] = torch.arange(len(v), dtype=v.dtype)
    return r


def graph_metrics(score, delta, target):
    a = delta.abs()
    rs, ra = ranks(score.double()), ranks(a.double())
    rs, ra = rs - rs.mean(), ra - ra.mean()
    out = {"spearman": float((rs * ra).sum() / (rs.norm() * ra.norm()).clamp_min(1e-12))}
    for k in (10, 20, 50):
        out[f"p@{k}"] = len(set(score.topk(k).indices.tolist()) & set(a.topk(k).indices.tolist())) / k
    out["r2"] = float(1 - ((score - target) ** 2).sum() / ((target - target.mean()) ** 2).sum())
    return out


def summarize(per_graph):
    fams = sorted({f for f, _, _ in per_graph})
    res = {}
    for name, rows in [("all", [m for _, _, m in per_graph])] + [(f, [m for g, _, m in per_graph if g == f]) for f in fams]:
        res[name] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} | {"n": len(rows)}
    return res


@torch.no_grad()
def evaluate(model, sp, families, norm_x, node_cols, edge_cols, device, batch_size=32, per_out=None):
    per_graph = []
    M = sp["num_graphs"]
    all_idx = torch.arange(M, device=device)
    for i in range(0, M, batch_size):
        g_idx = all_idx[i : i + batch_size]
        x, ei, ea, _, _, b_n_ptr, nFs = make_gpu_batch(sp, g_idx, node_cols, edge_cols)
        s = model((x - norm_x[0]) / norm_x[1], ei, ea).float().cpu()
        ptr_cpu = b_n_ptr.cpu()
        nF_cpu = nFs.cpu()
        for bi, gi in enumerate(g_idx.tolist()):
            s0 = int(ptr_cpu[bi])
            sc = s[s0 : s0 + int(nF_cpu[bi])]
            met = graph_metrics(sc, sp["deltas_cpu"][gi], sp["targets_cpu"][gi])
            per_graph.append((families[sp["fams"][gi]], sp["pids"][gi], met))
    if per_out is not None:
        per_out.update({pid: {k: round(v, 5) for k, v in m.items()} for _, pid, m in per_graph})
    return summarize(per_graph)


def rank_loss_gpu(s, t_full, b_n_ptr, nFs, n_pairs, gen_gpu):
    B = len(nFs)
    g = torch.arange(B, device=s.device).repeat_interleave(n_pairs)
    start = b_n_ptr[:-1]
    r1 = torch.rand(len(g), device=s.device, generator=gen_gpu)
    r2 = torch.rand(len(g), device=s.device, generator=gen_gpu)
    i = start[g] + (r1 * nFs[g]).long()
    j = start[g] + (r2 * nFs[g]).long()
    diff = t_full[i] - t_full[j]
    w = diff.abs()
    return (F.softplus(-(s[i] - s[j]) * torch.sign(diff)) * w).sum() / w.sum().clamp_min(1e-12)


def run_one(gpu_sets, families, feat_names, edge_names, cfg, device, out_dir: Path):
    name = cfg["name"]
    out_json = out_dir / f"{name}.json"
    if out_json.exists():
        print(f"[skip] {name} already exists", flush=True)
        return json.loads(out_json.read_text())

    seed = cfg["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)

    node_cols = torch.tensor(cfg["node_cols"], dtype=torch.long, device=device)
    edge_cols = torch.tensor(cfg["edge_cols"], dtype=torch.long, device=device)

    tr = gpu_sets["train"]
    xs = tr["x"][:, node_cols]
    norm_x = (xs.mean(0), xs.std(0).clamp_min(1e-6))
    t_all = tr["target_full"][tr["mask"]]
    reg_const = float(t_all.var())

    model = Scorer(len(cfg["node_cols"]), len(cfg["edge_cols"]), dim=cfg["dim"], layers=cfg["layers"], model=cfg["model"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 0.0))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    gen_gpu = torch.Generator(device=device).manual_seed(seed)
    bs = cfg["bs"]
    lam = cfg["lam"]

    best_val, best_state, bad = -1.0, None, 0
    history = []
    t_run = time.time()
    M = tr["num_graphs"]
    for epoch in range(cfg["epochs"]):
        model.train()
        t0 = time.time()
        perm = torch.randperm(M, generator=torch.Generator().manual_seed(seed * 1000 + epoch)).to(device)
        tot_loss, n_steps = 0.0, 0
        for s_i in range(0, M, bs):
            g_idx = perm[s_i : s_i + bs]
            x, ei, ea, mk, t_full, b_n_ptr, nFs = make_gpu_batch(tr, g_idx, node_cols, edge_cols)
            s = model((x - norm_x[0]) / norm_x[1], ei, ea)
            reg = F.mse_loss(s[mk], t_full[mk]) / reg_const
            rk = rank_loss_gpu(s, t_full, b_n_ptr, nFs, 4096, gen_gpu) / np.log(2)
            loss = (1 - lam) * reg + lam * rk
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_loss += float(loss.detach())
            n_steps += 1
        sched.step()
        model.eval()
        val = evaluate(model, gpu_sets["val"], families, norm_x, node_cols, edge_cols, device)["all"]
        history.append({"epoch": epoch, "loss": round(tot_loss / n_steps, 5), "val_spearman": round(val["spearman"], 5), "val_p@10": round(val["p@10"], 5), "sec": round(time.time() - t0, 2)})
        if val["spearman"] > best_val:
            best_val, bad = val["spearman"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break

    model.load_state_dict(best_state)
    model.eval()
    per_test, per_ood = {}, {}
    res = {
        "cfg": {k: v for k, v in cfg.items() if k not in ("node_cols", "edge_cols")},
        "node_features": [feat_names[i] for i in cfg["node_cols"]],
        "edge_features": [edge_names[i] for i in cfg["edge_cols"]],
        "best_val_spearman": best_val,
        "epochs_ran": len(history),
        "wall_sec": round(time.time() - t_run, 1),
        "history": history,
        "val": evaluate(model, gpu_sets["val"], families, norm_x, node_cols, edge_cols, device),
        "test": evaluate(model, gpu_sets["test"], families, norm_x, node_cols, edge_cols, device, per_out=per_test),
        "test_ood": evaluate(model, gpu_sets["test_ood"], families, norm_x, node_cols, edge_cols, device, per_out=per_ood),
        "per_graph_test": per_test,
        "per_graph_ood": per_ood,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))
    torch.save({"state_dict": best_state, "norm_x": [x.cpu() for x in norm_x], "cfg": cfg}, out_dir / f"{name}.pt")
    t_all_m = res["test"]["all"]
    o_all_m = res["test_ood"]["all"]
    print(f"[DONE] {name:34s} | test rho={t_all_m['spearman']:.4f} P@10={t_all_m['p@10']:.4f} P@50={t_all_m['p@50']:.4f} | FineWeb={o_all_m['spearman']:.4f} ({res['wall_sec']}s, {len(history)} ep)", flush=True)
    return res


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--logit-rows", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    packed = load_packed(args.data)
    lr_blob = torch.load(args.logit_rows, map_location="cpu", weights_only=False)
    feat_names = packed["features"]
    edge_names = packed["edge_features"]
    families = packed["families"]

    gpu_sets_orig = build_gpu_splits(packed, lr_blob, device, full_sink=False)
    gpu_sets_sink = build_gpu_splits(packed, lr_blob, device, full_sink=True)
    print(f"Preloaded both original & full-sink graph sets onto {device} in {time.time()-t0:.1f}s!", flush=True)

    base17 = list(range(17))
    thr20 = list(range(20))
    intrinsic8 = list(range(8))                # ZERO precomputed graph features!
    intrinsic11_thr = list(range(8)) + [17, 18, 19]

    arms = [
        # (arm_name, node_cols, edge_cols, full_sink)
        ("base17_e2", base17, [0, 1], False),
        ("thr20_e2", thr20, [0, 1], False),
        ("thr20_e4", thr20, [0, 1, 2, 3], False),
        ("thr20_e4_fullsink", thr20, [0, 1, 2, 3], True),
        ("intrinsic8_fullsink", intrinsic8, [0, 1], True),
        ("intrinsic11thr_fullsink", intrinsic11_thr, [0, 1, 2, 3], True),
    ]

    jobs = []
    for arm_name, ncols, ecols, fsink in arms:
        for seed in (0, 1):
            for m in ("mlp", "dirgine"):
                jobs.append({
                    "name": f"{arm_name}_{m}_d256_s{seed}",
                    "arm": arm_name, "full_sink": fsink,
                    "model": m, "dim": 256, "layers": 4,
                    "epochs": 80, "patience": 12, "lr": 1e-3, "bs": 8, "lam": 0.9, "seed": seed,
                    "node_cols": ncols, "edge_cols": ecols,
                })
    for arm_name, ncols, ecols, fsink in [
        ("base17_e2", base17, [0, 1], False),
        ("thr20_e4_fullsink", thr20, [0, 1, 2, 3], True),
    ]:
        for seed in (0, 1):
            for m in ("mlp", "dirgine"):
                jobs.append({
                    "name": f"{arm_name}_{m}_d512_s{seed}",
                    "arm": arm_name, "full_sink": fsink,
                    "model": m, "dim": 512, "layers": 4,
                    "epochs": 80, "patience": 12, "lr": 1e-3, "bs": 8, "lam": 0.9, "seed": seed,
                    "node_cols": ncols, "edge_cols": ecols,
                })

    my_jobs = [j for idx, j in enumerate(jobs) if idx % args.num_shards == args.shard]
    print(f"Shard {args.shard}/{args.num_shards}: running {len(my_jobs)}/{len(jobs)} jobs", flush=True)
    for j in my_jobs:
        gsets = gpu_sets_sink if j["full_sink"] else gpu_sets_orig
        run_one(gsets, families, feat_names, edge_names, j, device, args.out_dir)


if __name__ == "__main__":
    main()
