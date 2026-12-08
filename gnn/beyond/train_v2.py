#!/usr/bin/env python3
"""GPU-resident trainer for the beyond-DirGINE experiments. Evaluation is identical to gnn/train.py: per test graph,
on its feature nodes, Spearman(score, |delta|) and P@k (gnn/train.py ``graph_metrics``), averaged over graphs;
model selection on validation Spearman; same split (from the build file).

Loss = w_reg * MSE/var + w_ranknet * RankNet/log2 (gnn/train.py, |dt|-weighted random pairs)
     + w_listnet * ListNet(softmax(t / tau)) + w_pearson * (1 - Pearson(s, rank(t)))   [per graph]
     + w_aux * MSE(signed target)/var.
Defaults (w_reg 0.1, w_ranknet 0.9) = the reference lam = 0.9 objective.

Also writes per-node val / test / OOD scores (``<out>.preds.pt``) for ensembling, and GPU latency (ms/prompt).
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import graph_metrics, summarize  # noqa: E402  (exact reference metrics)
from models_v2 import MODELS, ScorerV2  # noqa: E402


def node_x(g, feats):
    x = g.x if feats == 'base' else torch.cat([g.x, g.x2], 1)
    if getattr(g, 'te', None) is not None:
        x = torch.cat([x, g.te], 1)
    return x


def rank01(v):
    r = torch.empty_like(v)
    r[v.argsort()] = torch.linspace(0, 1, len(v))
    return r


def id_target_encoding(raw, prior_n=3.0):
    """Per transcoder-feature statistics from the TRAINING graphs only, attached as ``g.te`` (3 columns):
    shrunk mean within-graph percentile rank of |delta|, shrunk mean target, log(1 + count). For a training graph
    its own contribution is left out (leave-one-graph-out), so the feature never sees its own label."""
    V = 26 * 16384 + 1
    S_r, S_t, C = torch.zeros(V), torch.zeros(V), torch.zeros(V)
    per = []
    for g in raw['train']:
        m = g.label_mask
        ids, r, t = g.fid[m], rank01(g.delta[m].abs()), g.target[m]
        S_r.index_add_(0, ids, r)
        S_t.index_add_(0, ids, t)
        C.index_add_(0, ids, torch.ones(len(ids)))
        per.append((ids, r, t))
    t_prior = float(torch.cat([p[2] for p in per]).mean())
    for split, graphs in raw.items():
        for k, g in enumerate(graphs):
            m = g.label_mask
            ids = g.fid[m]
            sr, st, c = S_r[ids].clone(), S_t[ids].clone(), C[ids].clone()
            if split == 'train':  # leave this graph out
                own_ids, r, t = per[k]
                gr, gt, gc = torch.zeros(V), torch.zeros(V), torch.zeros(V)
                gr.index_add_(0, own_ids, r)
                gt.index_add_(0, own_ids, t)
                gc.index_add_(0, own_ids, torch.ones(len(own_ids)))
                sr, st, c = sr - gr[ids], st - gt[ids], c - gc[ids]
            te = torch.zeros(g.num_nodes, 3)
            te[m, 0] = (sr + 0.5 * prior_n) / (c + prior_n)
            te[m, 1] = (st + t_prior * prior_n) / (c + prior_n)
            te[m, 2] = torch.log1p(c)
            g.te = te


class GPUGraphs:
    """All graphs of one set as GPU tensors; batches are built by concatenation with node offsets."""

    def __init__(self, graphs, feats, device, fams):
        self.items = []
        for g in graphs:
            x = node_x(g, feats)
            ea = g.edge_attr if feats == 'base' else torch.cat([g.edge_attr, g.ea2], 1)
            self.items.append(dict(x=x.to(device), ei=g.edge_index.to(device), ea=ea.to(device),
                                   t=g.target.to(device), aux=getattr(g, 'aux', g.target).to(device),
                                   fid=(g.fid if hasattr(g, 'fid') else torch.zeros(g.num_nodes, dtype=torch.long)).to(device),
                                   delta=g.delta, nf=int(g.label_mask.sum()), n=int(g.num_nodes),
                                   fam=fams[int(g.family)], pid=g.pid))
        self.device = device
        self.id_map = None  # raw feature identity -> embedding index (0 = unknown), set by main() if --id-emb

    def __len__(self):
        return len(self.items)

    def batch(self, idx):
        its = [self.items[i] for i in idx]
        ns = torch.tensor([it['n'] for it in its])
        off = torch.cat([torch.zeros(1, dtype=torch.long), ns.cumsum(0)])
        x = torch.cat([it['x'] for it in its])
        ei = torch.cat([it['ei'] + int(off[j]) for j, it in enumerate(its)], 1)
        ea = torch.cat([it['ea'] for it in its])
        b = torch.repeat_interleave(torch.arange(len(its)), ns).to(self.device)
        ids = None
        if self.id_map is not None:
            ids = self.id_map[torch.cat([it['fid'] for it in its]).to(self.device)]
        return dict(x=x, ei=ei, ea=ea, batch=b, ptr=off, nf=[it['nf'] for it in its], items=its, ids=ids,
                    t=torch.cat([it['t'] for it in its]), aux=torch.cat([it['aux'] for it in its]))


def feat_index(B):
    """Indices of feature nodes (the first nf of every graph) in the batch, plus their graph id."""
    idx = torch.cat([torch.arange(int(B['ptr'][j]), int(B['ptr'][j]) + nf) for j, nf in enumerate(B['nf'])])
    gid = torch.cat([torch.full((nf,), j) for j, nf in enumerate(B['nf'])])
    return idx.to(B['x'].device), gid.to(B['x'].device)


def ranknet(s, t, B, n_pairs, gen):
    """Same as gnn/train.py rank_loss."""
    nf = torch.tensor(B['nf'], device=s.device)
    start = B['ptr'][:-1].to(s.device)
    g = torch.arange(len(nf), device=s.device).repeat_interleave(n_pairs)
    i = start[g] + (torch.rand(len(g), generator=gen, device=s.device) * nf[g]).long()
    j = start[g] + (torch.rand(len(g), generator=gen, device=s.device) * nf[g]).long()
    diff = t[i] - t[j]
    w = diff.abs()
    return (F.softplus(-(s[i] - s[j]) * torch.sign(diff)) * w).sum() / w.sum().clamp_min(1e-12)


def dense(v, gid, n_graphs, nmax):
    out = v.new_full((n_graphs, nmax), float('nan'))
    pos = torch.arange(len(gid), device=v.device)
    first = torch.zeros(n_graphs, dtype=torch.long, device=v.device).index_reduce_(0, gid, pos, 'amin', include_self=False)
    out[gid, pos - first[gid]] = v
    return out


def listwise_losses(s, t, gid, n_graphs, tau):
    nmax = int(torch.bincount(gid).max())
    S, T = dense(s, gid, n_graphs, nmax), dense(t, gid, n_graphs, nmax)
    mask = ~torch.isnan(T)
    Sm = S.masked_fill(~mask, -1e9)
    Tm = T.masked_fill(~mask, -1e9)
    listnet = -(torch.softmax(Tm / tau, 1) * torch.log_softmax(Sm, 1)).masked_fill(~mask, 0).sum(1).mean()
    # Pearson(s, rank(t)) per graph
    R = torch.argsort(torch.argsort(Tm, 1), 1).float()
    n = mask.sum(1, keepdim=True).float()
    R = (R - (nmax - n)).masked_fill(~mask, 0)  # padded entries sorted first, shift so ranks are 0..n-1
    S0 = S.masked_fill(~mask, 0)
    sm, rm = S0.sum(1, keepdim=True) / n, R.sum(1, keepdim=True) / n
    sc, rc = (S0 - sm).masked_fill(~mask, 0), (R - rm).masked_fill(~mask, 0)
    pear = (sc * rc).sum(1) / (sc.norm(dim=1) * rc.norm(dim=1)).clamp_min(1e-8)
    return listnet, (1 - pear).mean()


def run_model(model, B, args, train=False):
    x = (B['x'] - args.norm[0]) / args.norm[1]
    ei, ea = B['ei'], B['ea']
    if train and args.feat_drop > 0:
        x = F.dropout(x, args.feat_drop)
    if train and args.dropedge > 0:
        keep = torch.rand(ei.shape[1], device=ei.device) >= args.dropedge
        ei, ea = ei[:, keep], ea[keep]
    ids = B['ids']
    if ids is not None and train and args.id_drop > 0:
        ids = ids.masked_fill(torch.rand(ids.shape, device=ids.device) < args.id_drop, 0)
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=args.amp):
        s, aux = model(x, ei, ea, B['batch'], len(B['nf']), return_aux=True, ids=ids)
    return s.float(), (aux.float() if aux is not None else None)


@torch.no_grad()
def fast_evaluate(model, data, args, bs=16):
    """Per-epoch selection metric on the GPU: per-graph Spearman (Pearson of ranks), P@10, P@50 over feature
    nodes. Equal to graph_metrics up to tie-breaking; the final numbers use the exact reference evaluate()."""
    model.eval()
    out = {'spearman': [], 'p@10': [], 'p@50': []}
    for st in range(0, len(data), bs):
        B = data.batch(range(st, min(st + bs, len(data))))
        s, _ = run_model(model, B, args)
        fi, gid = feat_index(B)
        nG = len(B['nf'])
        nmax = max(B['nf'])
        a = torch.cat([it['delta'][:it['nf']] for it in B['items']]).to(s.device).abs()
        S = dense(s[fi].double(), gid, nG, nmax)
        A = dense(a.double(), gid, nG, nmax)
        mask = ~torch.isnan(A)
        n = mask.sum(1, keepdim=True).double()
        Sm, Am = S.masked_fill(~mask, -1e30), A.masked_fill(~mask, -1e30)
        rs = torch.argsort(torch.argsort(Sm, 1), 1).double() - (nmax - n)
        ra = torch.argsort(torch.argsort(Am, 1), 1).double() - (nmax - n)
        rs = (rs - (n - 1) / 2).masked_fill(~mask, 0)
        ra = (ra - (n - 1) / 2).masked_fill(~mask, 0)
        out['spearman'] += ((rs * ra).sum(1) / (rs.norm(dim=1) * ra.norm(dim=1)).clamp_min(1e-12)).tolist()
        for k in (10, 50):
            ts = torch.zeros_like(mask).scatter_(1, Sm.topk(k, 1).indices, True)
            ta = torch.zeros_like(mask).scatter_(1, Am.topk(k, 1).indices, True)
            out[f'p@{k}'] += ((ts & ta).sum(1).double() / k).tolist()
    return {'all': {k: float(np.mean(v)) for k, v in out.items()}}


@torch.no_grad()
def evaluate(model, data, args, bs=8, preds_out=None):
    model.eval()
    per = []
    for st in range(0, len(data), bs):
        B = data.batch(range(st, min(st + bs, len(data))))
        s, _ = run_model(model, B, args)
        s = s.cpu()
        for j, it in enumerate(B['items']):
            a = int(B['ptr'][j])
            sc = s[a:a + it['nf']]
            per.append((it['fam'], it['pid'], graph_metrics(sc, it['delta'][:it['nf']], it['t'][:it['nf']].cpu())))
            if preds_out is not None:
                preds_out[it['pid']] = sc.half()
    return summarize(per), {pid: m for _, pid, m in per}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def latency(model, data, args, n=200):
    model.eval()
    res = {}
    for bs in (1, 8):
        idx = list(range(min(n, len(data))))
        batches = [data.batch(idx[i:i + bs]) for i in range(0, len(idx), bs)]
        for B in batches[:5]:
            run_model(model, B, args)
        sync()
        t0 = time.perf_counter()
        for B in batches:
            run_model(model, B, args)
        sync()
        res[f'ms_per_prompt_bs{bs}'] = (time.perf_counter() - t0) * 1000 / len(idx)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--model', choices=MODELS, default='dirgine')
    ap.add_argument('--split', default='random', help='random | lofo:<family>')
    ap.add_argument('--feats', choices=['base', 'v2'], default='base')
    ap.add_argument('--dim', type=int, default=256)
    ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--jk', action='store_true')
    ap.add_argument('--dropout', type=float, default=0.0)
    ap.add_argument('--feat-drop', type=float, default=0.0)
    ap.add_argument('--dropedge', type=float, default=0.0)
    ap.add_argument('--wd', type=float, default=0.0)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--warmup', type=int, default=0, help='warmup steps')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--patience', type=int, default=12)
    ap.add_argument('--pairs', type=int, default=4096)
    ap.add_argument('--w-reg', type=float, default=0.1)
    ap.add_argument('--w-ranknet', type=float, default=0.9)
    ap.add_argument('--w-listnet', type=float, default=0.0)
    ap.add_argument('--w-pearson', type=float, default=0.0)
    ap.add_argument('--w-aux', type=float, default=0.0)
    ap.add_argument('--tau', type=float, default=0.5, help='ListNet target temperature (targets are log1p(100|d|))')
    ap.add_argument('--ema', type=float, default=0.0)
    ap.add_argument('--clip', type=float, default=0.0)
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--id-emb', type=int, default=0, help='feature-identity embedding dim (0 = off)')
    ap.add_argument('--id-te', action='store_true', help='add train-only feature-identity statistics as inputs')
    ap.add_argument('--id-min-count', type=int, default=2, help='ids with fewer training nodes map to unknown')
    ap.add_argument('--id-drop', type=float, default=0.1, help='train-time prob. of replacing an id by unknown')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-minutes', type=float, default=120)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    blob = torch.load(args.data, weights_only=False, mmap=True)  # file-backed: several runs share RAM
    fams, split = blob['families'], blob['split']
    raw = {s: [g for g in blob['graphs'] if split[g.pid] == s] for s in ('train', 'val', 'test', 'test_ood')}
    if args.split.startswith('lofo:'):  # as gnn/train.py: drop the family from train + val; test unchanged
        held = fams.index(args.split.split(':', 1)[1])
        for s_ in ('train', 'val'):
            raw[s_] = [g for g in raw[s_] if int(g.family) != held]
    if args.id_te:
        id_target_encoding(raw)
        print('attached feature-identity target encoding', flush=True)
    xs = torch.cat([node_x(g, args.feats) for g in raw['train']])
    args.norm = (xs.mean(0).to(dev), xs.std(0).clamp_min(1e-6).to(dev))
    t_all = torch.cat([g.target[g.label_mask] for g in raw['train']])
    reg_const = float(t_all.var())
    aux_const = float(torch.cat([g.aux[g.label_mask] for g in raw['train']]).var()) if hasattr(raw['train'][0], 'aux') else 1.0
    sets = {s: GPUGraphs(v, args.feats, dev, fams) for s, v in raw.items()}
    n_ids = 0
    if args.id_emb:
        counts = torch.bincount(torch.cat([g.fid[g.label_mask] for g in raw['train']]), minlength=26 * 16384 + 1)
        keep = counts >= args.id_min_count
        keep[0] = False
        id_map = torch.zeros(len(counts), dtype=torch.long)
        n_ids = int(keep.sum())
        id_map[keep] = torch.arange(1, n_ids + 1)
        id_map = id_map.to(dev)
        for v in sets.values():
            v.id_map = id_map
        print('feature-identity vocabulary', n_ids, flush=True)
    del blob, raw, xs
    import gc
    gc.collect()
    probe = GPUGraphs([], args.feats, dev, fams)
    probe.id_map = sets['train'].id_map
    probe.items = sets['train'].items[::max(1, len(sets['train']) // 300)][:300]
    print({k: len(v) for k, v in sets.items()}, flush=True)
    in_dim, edge_dim = sets['train'].items[0]['x'].shape[1], sets['train'].items[0]['ea'].shape[1]
    model = ScorerV2(in_dim, edge_dim, args.dim, args.layers, args.model, args.dropout, args.heads, args.jk,
                     aux=args.w_aux > 0, n_ids=n_ids, id_dim=args.id_emb or 32).to(dev)
    ema = copy.deepcopy(model) if args.ema > 0 else None
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = (len(sets['train']) + args.batch_size - 1) // args.batch_size
    total = steps_per_epoch * args.epochs

    def lr_at(step):  # linear warmup, then cosine over the full budget (per step; reference: per epoch)
        if args.warmup and step < args.warmup:
            return (step + 1) / args.warmup
        return 0.5 * (1 + np.cos(np.pi * min(step, total) / total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    history, best, best_state, bad, t_start = [], -1.0, None, 0, time.time()
    for epoch in range(args.epochs):
        model.train()
        t0, tot = time.time(), {}
        perm = torch.randperm(len(sets['train']), generator=torch.Generator().manual_seed(args.seed * 1000 + epoch))
        for st in range(0, len(perm), args.batch_size):
            B = sets['train'].batch(perm[st:st + args.batch_size].tolist())
            s, aux = run_model(model, B, args, train=True)
            fi, gid = feat_index(B)
            t = B['t']
            parts = {}
            if args.w_reg:
                parts['reg'] = F.mse_loss(s[fi], t[fi]) / reg_const
            if args.w_ranknet:
                parts['ranknet'] = ranknet(s, t, B, args.pairs, gen) / np.log(2)
            if args.w_listnet or args.w_pearson:
                ln, pe = listwise_losses(s[fi], t[fi], gid, len(B['nf']), args.tau)
                parts['listnet'], parts['pearson'] = ln, pe
            if args.w_aux:
                parts['aux'] = F.mse_loss(aux[fi], B['aux'][fi]) / aux_const
            loss = sum(getattr(args, 'w_' + k) * v for k, v in parts.items())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            sched.step()
            if ema is not None:
                with torch.no_grad():
                    for pe_, pm in zip(ema.parameters(), model.parameters()):
                        pe_.lerp_(pm, 1 - args.ema)
            for k, v in list(parts.items()) + [('loss', loss)]:
                tot[k] = tot.get(k, 0.0) + float(v.detach())
        nb = steps_per_epoch
        evm = ema if ema is not None else model
        val = fast_evaluate(evm, sets['val'], args)
        trn = fast_evaluate(evm, probe, args)
        row = {'epoch': epoch, 'sec': time.time() - t0, **{k: v / nb for k, v in tot.items()},
               **{f'train_{k}': trn['all'][k] for k in ('spearman', 'p@10', 'p@50')},
               **{f'val_{k}': v for k, v in val['all'].items() if k != 'n'}}
        history.append(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
        if val['all']['spearman'] > best:
            best, bad = val['all']['spearman'], 0
            best_state = {k: v.detach().clone() for k, v in evm.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
        if (time.time() - t_start) / 60 > args.max_minutes:
            print('time budget reached', flush=True)
            break
    model.load_state_dict(best_state)
    preds = {'val': {}, 'test': {}, 'test_ood': {}}
    res, per = {}, {}
    for s in ('val', 'test', 'test_ood'):
        res[s], pg = evaluate(model, sets[s], args, preds_out=preds[s])
        if s != 'val':
            per.update(pg)
    lat = latency(model, sets['test'], args)
    a = vars(args).copy()
    a.pop('norm')
    result = {'args': {k: str(v) if isinstance(v, Path) else v for k, v in a.items()}, 'history': history,
              'best_val_spearman': best, 'n_params': sum(p.numel() for p in model.parameters()),
              'latency': lat, **res, 'per_graph': per}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    torch.save(model.state_dict(), args.out.with_suffix('.pt'))
    torch.save(preds, args.out.with_suffix('.preds.pt'))
    print('TEST', json.dumps({k: round(v, 4) for k, v in res['test']['all'].items()}),
          'OOD', round(res['test_ood']['all']['spearman'], 4), 'LAT', {k: round(v, 3) for k, v in lat.items()},
          flush=True)


if __name__ == '__main__':
    main()
