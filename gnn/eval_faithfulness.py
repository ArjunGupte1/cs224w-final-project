#!/usr/bin/env python3
"""Joint-pruning faithfulness evaluation in Gemma-3-1B (FP32, Gemma Scope 2 transcoders).

For every test prompt packed by pack_faithfulness_inputs.py, evaluates:
  * Sufficiency (keep top-k, zero-ablate the other nF - k candidate features together)
      k in {0, 5, 10, 20, 50, 100, 200, 300, 500, 750}
  * Necessity   (zero-ablate ONLY the top-k features together, keep the other nF - k)
      k in {5, 10, 20, 50, 100}

Intervention semantics match circuit-tracer's ``feature_intervention(..., freeze_attention=False,
constrained_layers=None)``: at each layer, transcoder JumpReLU activations are recomputed from the
current (already perturbed) MLP input, and removed features' ``act_curr * W_dec`` contributions are
subtracted from the MLP output. Everything runs in strict FP32 (TF32 disabled).
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

KEEP_KS = (0, 5, 10, 20, 50, 100, 200, 300, 500, 750)
DROP_KS = (5, 10, 20, 50, 100)


def load_transcoders(repo_id, subfolder, n_layers, dev):
    local = Path(snapshot_download(repo_id, allow_patterns=[f'{subfolder}/layer_*.safetensors']))
    W_enc, W_dec, b_enc, thr = [], [], [], []
    for l in range(n_layers):
        sd = load_file(str(local / subfolder / f'layer_{l}.safetensors'), device='cpu')
        if 'W_enc' in sd:
            W_enc.append(sd['W_enc'].contiguous().float().to(dev))
            W_dec.append(sd['W_dec'].contiguous().float().to(dev))
            b_enc.append(sd['b_enc'].contiguous().float().to(dev))
            thr.append(sd['activation_function.threshold'].contiguous().float().to(dev))
        else:
            W_enc.append(sd['w_enc'].T.contiguous().float().to(dev))
            W_dec.append(sd['w_dec'].contiguous().float().to(dev))
            b_enc.append(sd['b_enc'].contiguous().float().to(dev))
            thr.append(sd['threshold'].contiguous().float().to(dev))
    return W_enc, W_dec, b_enc, thr


@torch.no_grad()
def run_joint_masks(hf, tc, tokens, feats, remove_masks, a, f, batch_size):
    """Run all boolean remove_masks (M, nF) on one prompt. Returns m_ref, m_out (M,), lp_ref, lp_out (M,), clean_acts (nF,)."""
    dev = next(hf.parameters()).device
    W_enc, W_dec, b_enc, thr = tc
    tokens_d = tokens.long().to(dev)
    nF = feats.shape[0]
    layers_col = feats[:, 0].numpy()
    pos_col = feats[:, 1].numpy()
    fid_col = feats[:, 2].numpy()

    # Pre-group candidate indices by layer and by unique position within each layer
    by_layer = {}
    for l in sorted(set(layers_col.tolist())):
        cand_idx = np.where(layers_col == l)[0]
        pos_l = torch.tensor(pos_col[cand_idx], dtype=torch.long, device=dev)
        fid_l = torch.tensor(fid_col[cand_idx], dtype=torch.long, device=dev)
        cand_t = torch.tensor(cand_idx, dtype=torch.long, device=dev)
        pos_groups = []
        for p in sorted(set(pos_col[cand_idx].tolist())):
            sub = np.where(pos_col[cand_idx] == p)[0]
            sub_t = torch.tensor(sub, dtype=torch.long, device=dev)
            pos_groups.append((p, sub_t, W_dec[l][fid_l[sub_t]]))
        by_layer[l] = (cand_t, pos_l, W_enc[l][fid_l], b_enc[l][fid_l], thr[l][fid_l], pos_groups)

    M = remove_masks.shape[0]
    m_out = np.empty(M, dtype=np.float64)
    lp_out = np.empty(M, dtype=np.float64)
    m_refs, lp_refs = [], []
    clean_acts = torch.zeros(nF, dtype=torch.float32, device=dev)
    nofoil = f is None or f < 0

    for s in range(0, M, batch_size):
        e = min(s + batch_size, M)
        B = e - s
        rm_batch = remove_masks[s:e].to(dev, dtype=torch.float32)  # (B, nF)
        state = {}
        handles = []

        for l, (cand_t, pos_l, we_l, be_l, th_l, pos_groups) in by_layer.items():
            rm_l = rm_batch[:, cand_t]  # (B, m_l)
            record_clean = (s == 0)

            def pre_hook(mod, inp, out, l=l, cand_t=cand_t, pos_l=pos_l, we_l=we_l, be_l=be_l,
                         th_l=th_l, pos_groups=pos_groups, rm_l=rm_l, record_clean=record_clean):
                # out: (B+1, T, d_model)
                x_sel = out[:, pos_l, :]                           # (B+1, m_l, d_model)
                pre = (x_sel * we_l).sum(-1) + be_l                # (B+1, m_l)
                acts = pre * (pre > th_l)                          # (B+1, m_l)
                if record_clean:
                    clean_acts[cand_t] = acts[0]
                rem_acts = acts[1:] * rm_l                         # (B, m_l)
                delta = torch.zeros_like(out)
                for p, sub_t, wd_lp in pos_groups:
                    delta[1:, p, :] = -(rem_acts[:, sub_t] @ wd_lp)
                state[l] = delta

            def post_hook(mod, inp, out, l=l):
                return out + state.pop(l)

            handles.append(hf.model.layers[l].pre_feedforward_layernorm.register_forward_hook(pre_hook))
            handles.append(hf.model.layers[l].post_feedforward_layernorm.register_forward_hook(post_hook))

        try:
            inp_ids = tokens_d.unsqueeze(0).expand(B + 1, -1)
            h = hf.model(input_ids=inp_ids).last_hidden_state[:, -1]
            logits = hf.lm_head(h)
        finally:
            for hd in handles:
                hd.remove()

        md = (logits[:, a] - (logits.mean(-1) if nofoil else logits[:, f])).double().cpu().numpy()
        lp = torch.log_softmax(logits, -1)[:, a].double().cpu().numpy()
        m_refs.append(md[0])
        lp_refs.append(lp[0])
        m_out[s:e] = md[1:]
        lp_out[s:e] = lp[1:]

    return float(np.mean(m_refs)), m_out, float(np.mean(lp_refs)), lp_out, clean_acts.cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--model', default='unsloth/gemma-3-1b-pt')
    ap.add_argument('--transcoders-repo', default='mwhanna/gemma-scope-2-1b-pt')
    ap.add_argument('--transcoders-sub', default='transcoder_all/width_16k_l0_small_affine')
    ap.add_argument('--batch', type=int, default=100)
    ap.add_argument('--limit', type=int, default=0, help='optional limit for smoke testing')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    # Strict FP32: disable TF32 so float32 matmuls do not round to 10-bit mantissa
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    dev = torch.device(args.device)
    t0 = time.time()
    hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(dev).eval()
    assert all(p.dtype == torch.float32 for p in hf.parameters()), 'model must be float32'
    assert getattr(hf.config, 'final_logit_softcapping', None) is None
    tc = load_transcoders(args.transcoders_repo, args.transcoders_sub, hf.config.num_hidden_layers, dev)
    dev_name = torch.cuda.get_device_name() if dev.type == 'cuda' else 'cpu'
    print(f'loaded on {dev_name} in {time.time() - t0:.1f}s | all float32', flush=True)

    blob = torch.load(args.inputs, map_location='cpu', weights_only=False)
    items = blob['items']
    if args.limit:
        items = items[:args.limit]
    methods = blob['meta']['methods']
    keep_ks_non0 = [k for k in KEEP_KS if k > 0]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r['id']] = r
        print(f'resuming: {len(done)} already completed', flush=True)

    fh = open(args.out, 'a')
    t_start = time.time()
    n_run = 0
    for idx, it in enumerate(items):
        if it['id'] in done:
            continue
        nF = it['features'].shape[0]
        # Build all masks for this prompt:
        #   0: shared k=0 (remove all nF)
        #   1 .. len(methods)*len(keep_ks_non0): sufficiency (keep top-k)
        #   rest: necessity (drop top-k)
        masks = []
        tags = []
        masks.append(torch.ones(nF, dtype=torch.bool))
        tags.append(('shared', 'keep', 0))
        # Built-in 1-node knockout parity check against dataset m_ko_top1
        rm_top1 = torch.zeros(nF, dtype=torch.bool)
        rm_top1[int(it['orders']['true_abs_ko'][0])] = True
        masks.append(rm_top1)
        tags.append(('shared', 'check_top1', 1))
        for mname in methods:
            ord_idx = it['orders'][mname].long()
            for k in keep_ks_non0:
                kk = min(k, nF)
                rm = torch.ones(nF, dtype=torch.bool)
                rm[ord_idx[:kk]] = False
                masks.append(rm)
                tags.append((mname, 'keep', k))
            for k in DROP_KS:
                kk = min(k, nF)
                rm = torch.zeros(nF, dtype=torch.bool)
                rm[ord_idx[:kk]] = True
                masks.append(rm)
                tags.append((mname, 'drop', k))
        rm_tensor = torch.stack(masks, dim=0)  # (M, nF)

        m_ref, m_vals, lp_ref, lp_vals, clean_acts = run_joint_masks(
            hf, tc, it['tokens'], it['features'], rm_tensor, it['answer_id'], it['foil_id'], args.batch
        )
        act_err = float((clean_acts - it['acts']).abs().max().item())
        m_err = abs(m_ref - it['m_dataset'])
        ko1_err = abs(float(m_vals[1]) - it['m_ko_top1']) if 'm_ko_top1' in it else -1.0

        keep_res = {mname: {'0': float(m_vals[0]), 'all': m_ref} for mname in methods}
        drop_res = {mname: {'0': m_ref} for mname in methods}
        keep_lp = {mname: {'0': float(lp_vals[0]), 'all': lp_ref} for mname in methods}
        for i, (mname, kind, k) in enumerate(tags):
            if mname == 'shared':
                continue
            if kind == 'keep':
                keep_res[mname][str(k)] = float(m_vals[i])
                keep_lp[mname][str(k)] = float(lp_vals[i])
            else:
                drop_res[mname][str(k)] = float(m_vals[i])

        rec = {
            'id': it['id'], 'family': it['family'], 'split': it['split'], 'nF': nF,
            'm_clean': m_ref, 'm_dataset': it['m_dataset'], 'm_err': m_err,
            'ko1_err': ko1_err, 'act_max_err': act_err, 'logp_clean': lp_ref,
            'keep': keep_res, 'drop': drop_res, 'keep_logp': keep_lp,
        }
        fh.write(json.dumps(rec) + '\n')
        fh.flush()
        n_run += 1
        if n_run <= 3 or n_run % 50 == 0 or idx == len(items) - 1:
            g50 = keep_res['dirgine']['50'] / m_ref
            i50 = keep_res['influence']['50'] / m_ref
            o50 = keep_res['true_abs_ko']['50'] / m_ref
            print(f'[{idx + 1}/{len(items)}] {it["id"]} m={m_ref:.2f} act_err={act_err:.1e} m_err={m_err:.1e} ko1_err={ko1_err:.1e} | '
                  f'keep50 ratio: infl={i50:.2f} gnn={g50:.2f} oracle={o50:.2f} | '
                  f'{(time.time() - t_start) / n_run:.2f}s/prompt', flush=True)
    fh.close()
    print(f'FAITHFULNESS_DONE {n_run} new prompts in {time.time() - t_start:.1f}s', flush=True)


if __name__ == '__main__':
    main()
