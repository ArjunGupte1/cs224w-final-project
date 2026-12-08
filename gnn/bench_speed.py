#!/usr/bin/env python3
"""Controlled latency benchmark: one-by-one knockouts vs batched knockouts vs GNN inference on the same GPU.

Times every stage on a stratified sample of test prompts (5 per family, 25 total) in strict FP32:
  1. One-by-one knockouts (batch=1, 1,000 sequential forward passes of Gemma-3-1B per prompt)
  2. Batched knockouts (batch=128 and batch=250, 4-8 forward passes per prompt)
  3. Directed GINE inference (width 32x4 and 512x4) and Node MLP inference (32x4 and 512x4)
     at batch=1 graph and batch=25 graphs (amortized), on GPU (and CPU).
Also reads the H100 attribution-graph time (attr_sec) and batched knockout time (ko_sec) recorded in the
dataset so end-to-end (attribution + scoring) comparisons are apples-to-apples.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import Scorer


def sync(dev):
    if dev.type == 'cuda':
        torch.cuda.synchronize()


def load_decoders(repo_id, subfolder, n_layers, dev):
    local = Path(snapshot_download(repo_id, allow_patterns=[f'{subfolder}/layer_*.safetensors']))
    W_dec = []
    for l in range(n_layers):
        sd = load_file(str(local / subfolder / f'layer_{l}.safetensors'), device='cpu')
        k = 'W_dec' if 'W_dec' in sd else 'w_dec'
        W_dec.append(sd[k].contiguous().float().to(dev))
    return W_dec


@torch.no_grad()
def time_knockouts(hf, W_dec, tokens, feats, acts, batch_size, n_eval=None):
    """Run n_eval single-feature zero-ablation knockouts with given batch_size; return wall seconds for full nF."""
    dev = next(hf.parameters()).device
    tokens_d = tokens.long().to(dev)
    nF = feats.shape[0]
    m = nF if n_eval is None else min(n_eval, nF)
    layer = feats[:m, 0].long().to(dev)
    pos = feats[:m, 1].long().to(dev)
    fid = feats[:m, 2].long().to(dev)
    acts_d = acts[:m].float().to(dev)

    # Precompute -act * W_dec[l, fid] (same as build_graphs_v2.py)
    D = torch.empty(m, W_dec[0].shape[1], device=dev, dtype=torch.float32)
    for l in layer.unique().tolist():
        s = (layer == l).nonzero(as_tuple=True)[0]
        D[s] = -acts_d[s, None] * W_dec[l][fid[s]]

    sync(dev)
    t0 = time.perf_counter()
    for s in range(0, m, batch_size):
        e = min(s + batch_size, m)
        B = e - s
        ly, ps, dl = layer[s:e], pos[s:e], D[s:e]
        handles = []
        for l in ly.unique().tolist():
            b = (ly == l).nonzero(as_tuple=True)[0]
            p_b, d_b = ps[b], dl[b]

            def hook(mod, inp, out, b=b, p_b=p_b, d_b=d_b):
                out = out.clone()
                out[b, p_b] = out[b, p_b] + d_b
                return out

            handles.append(hf.model.layers[l].post_feedforward_layernorm.register_forward_hook(hook))
        try:
            h = hf.model(input_ids=tokens_d.unsqueeze(0).expand(B, -1)).last_hidden_state[:, -1]
            _ = hf.lm_head(h)
        finally:
            for hd in handles:
                hd.remove()
    sync(dev)
    dt = time.perf_counter() - t0
    return dt * (nF / m)


@torch.no_grad()
def time_scorer(items, dim, graph, dev, repeats=20):
    m = Scorer(items[0]['x'].shape[1], items[0]['edge_attr'].shape[1], dim=dim, layers=4, graph=graph).to(dev).eval()
    gs = [(it['x'].to(dev), it['edge_index'].to(dev), it['edge_attr'].to(dev)) for it in items]
    # Warmup
    for x, ei, ea in gs[:3]:
        _ = m(x, ei, ea)
    sync(dev)
    # Single-graph (batch=1) latency per prompt
    per_prompt = []
    for x, ei, ea in gs:
        sync(dev)
        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = m(x, ei, ea)
        sync(dev)
        per_prompt.append((time.perf_counter() - t0) / repeats)

    # Batched (all 25 graphs packed into one disjoint graph)
    xs, eis, eas = [], [], []
    off = 0
    for x, ei, ea in gs:
        xs.append(x)
        eis.append(ei + off)
        eas.append(ea)
        off += x.shape[0]
    bx, bei, bea = torch.cat(xs, 0), torch.cat(eis, 1), torch.cat(eas, 0)
    _ = m(bx, bei, bea)
    sync(dev)
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = m(bx, bei, bea)
    sync(dev)
    batched_per_prompt = (time.perf_counter() - t0) / repeats / len(gs)
    return per_prompt, batched_per_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--model', default='unsloth/gemma-3-1b-pt')
    ap.add_argument('--transcoders-repo', default='mwhanna/gemma-scope-2-1b-pt')
    ap.add_argument('--transcoders-sub', default='transcoder_all/width_16k_l0_small_affine')
    ap.add_argument('--seq-n', type=int, default=200, help='sequential bs=1 knockouts per prompt (scaled to nF)')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(args.device)
    blob = torch.load(args.bundle, map_location='cpu', weights_only=False)
    items = blob['items']

    # 1. GNN / MLP timing on GPU and CPU
    gnn_stats = {}
    for dname, ddev in [('gpu', dev), ('cpu', torch.device('cpu'))]:
        if dname == 'gpu' and dev.type != 'cuda':
            continue
        if dname == 'cpu':
            torch.set_num_threads(4)
        for name, dim, is_g in [('dirgine_d32', 32, True), ('dirgine_d512', 512, True),
                                ('mlp_d32', 32, False), ('mlp_d512', 512, False)]:
            pp, bp = time_scorer(items, dim, is_g, ddev, repeats=15 if dname == 'gpu' else 3)
            gnn_stats[f'{name}_{dname}'] = {
                'per_prompt_ms': [round(1e3 * v, 4) for v in pp],
                'mean_ms': float(1e3 * np.mean(pp)),
                'median_ms': float(1e3 * np.median(pp)),
                'batched25_mean_ms': float(1e3 * bp),
            }
            print(f'{name}_{dname:3s} | mean={1e3*np.mean(pp):.3f} ms/prompt | batched={1e3*bp:.3f} ms/prompt', flush=True)

    # 2. LLM knockout timing (bs=1 sequential, bs=128, bs=250) on GPU
    hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(dev).eval()
    W_dec = load_decoders(args.transcoders_repo, args.transcoders_sub, hf.config.num_hidden_layers, dev)
    dev_name = torch.cuda.get_device_name() if dev.type == 'cuda' else 'cpu'
    print(f'LLM loaded on {dev_name}', flush=True)

    # Warmup LLM
    _ = time_knockouts(hf, W_dec, items[0]['tokens'], items[0]['features'], items[0]['acts'], 1, n_eval=5)
    _ = time_knockouts(hf, W_dec, items[0]['tokens'], items[0]['features'], items[0]['acts'], 250, n_eval=250)

    ko_rows = []
    for i, it in enumerate(items):
        t_seq = time_knockouts(hf, W_dec, it['tokens'], it['features'], it['acts'], 1, n_eval=args.seq_n)
        t_b128 = time_knockouts(hf, W_dec, it['tokens'], it['features'], it['acts'], 128)
        t_b250 = time_knockouts(hf, W_dec, it['tokens'], it['features'], it['acts'], 250)
        row = {
            'id': it['id'], 'family': it['family'], 'n_tokens': int(it['tokens'].numel()),
            'nF': int(it['features'].shape[0]), 'n_edges': int(it['edge_index'].shape[1]),
            'ko_seq_s': float(t_seq), 'ko_b128_s': float(t_b128), 'ko_b250_s': float(t_b250),
            'h100_attr_s': float(it['h100_attr_s']), 'h100_ko_b250_s': float(it['h100_ko_b250_s']),
        }
        ko_rows.append(row)
        print(f'[{i+1}/{len(items)}] {it["id"]:14s} T={row["n_tokens"]:2d} | seq(bs=1)={t_seq:.2f}s | '
              f'bs128={t_b128:.2f}s | bs250={t_b250:.2f}s', flush=True)

    res = {
        'gpu': dev_name, 'seq_n_measured': args.seq_n, 'n_prompts': len(items),
        'gnn': gnn_stats, 'knockouts': ko_rows,
        'h100_test_summary': blob['h100_test_summary'],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print('SPEED_BENCH_DONE', flush=True)


if __name__ == '__main__':
    main()
