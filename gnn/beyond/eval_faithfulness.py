#!/usr/bin/env python3
"""Circuit faithfulness of top-k feature selections under joint zero-ablation in real FP32 Gemma-3-1B.

For each prompt, a selector ranks the saved candidate feature nodes (up to 1,000 per graph). We keep the top k and
zero-ablate every other candidate *jointly* in one forward pass: at each MLP write, the live decoder contribution
``a_v * W_dec[v]`` of every removed node is subtracted (the transcoder activation is recomputed from the edited
residual stream, so downstream computation is not frozen; attention is not frozen). This is the ``JointFeatureMask``
of ``origin/conditional-knockout-loss-ablation:scripts/gemma3/evaluate_joint_pruning.py``, unchanged except that all
budgets and selectors of a prompt share batches. Every batch carries a clean (un-ablated) row, and the clean margin
must match the saved margin ``m`` to 2e-4 logits.

    # GPU: measure margins (resumable; --limit / --check for smoke tests)
    python gnn/beyond/eval_faithfulness.py measure --preds preds/ --ens-dir artifacts/beyond-dirgine \
        --data hf/data --out faith/ [--limit 5] [--check]
    # CPU: metrics, significance tests, tables and plots
    python gnn/beyond/eval_faithfulness.py analyze --margins faith/margins.jsonl --out artifacts/beyond-dirgine/faithfulness

Selectors (all rank the same saved candidates):

* ``all_removed``  keep nothing (floor)            * ``random``  3 random draws of k candidates, averaged per prompt
* ``direct``       |direct effect on the margin|   * ``influence``  circuit-tracer influence
* ``knockout_oracle``  measured single-feature |delta| (ceiling for individual-knockout ranking)
* model groups: within-graph percentile ranks of each member's saved scores, averaged (``ensemble.py``):
  ``dirgine``, ``dirgat_noid``, ``mlp_id``, ``dirgat_id`` (3 seeds each, ``groups.json``),
  ``blend_id_noid`` and ``greedy_all`` (members from ``ens_*.json``), and ``*_s0`` (seed 0 alone).
"""
import argparse
import hashlib
import json
import math
import sys
import time
from itertools import chain
from pathlib import Path

try:  # analysis needs only numpy / scipy / matplotlib
    import torch
except ImportError:
    torch = None

KS = (10, 25, 50, 100, 200)
N_RANDOM = 3
GROUPS = {
    'dirgine': ['f_dirgine_base_s0', 'f_dirgine_base_s1', 'f_dirgine_base_s2'],
    'dirgat_noid': ['r5_dgat_v2_reg', 'f_dgat_v2_reg_s1', 'f_dgat_v2_reg_s2'],
    'mlp_id': ['r7_mlp_v2_id_drop40', 'f_mlp_v2_id_s1', 'f_mlp_v2_id_s2'],
    'dirgat_id': ['r7_dgat_v2_id64_pr', 'f_dgat_v2_id64_pr_s1', 'f_dgat_v2_id64_pr_s2'],
}
ENSEMBLES = {'blend_id_noid': 'ens_blend_id_noid.json', 'greedy_all': 'ens_greedy_all.json'}
MODEL_ID = 'unsloth/gemma-3-1b-pt'
TRANSCODERS = 'mwhanna/gemma-scope-2-1b-pt/transcoder_all/width_16k_l0_small_affine'


# --------------------------------------------------------------------------------------------- selection
def r01(v):
    """Within-graph percentile rank in [0, 1], as in gnn/beyond/ensemble.py."""
    v = v.float()
    r = torch.empty_like(v)
    r[v.argsort()] = torch.linspace(0, 1, len(v))
    return r


def load_members(preds_dir, ens_dir):
    members = {name: list(runs) for name, runs in GROUPS.items()}
    for name, file in ENSEMBLES.items():
        members[name] = json.loads((ens_dir / file).read_text())['members']  # greedy is with replacement
    for name, runs in GROUPS.items():
        members[f'{name}_s0'] = [runs[0]]
    runs = sorted({r for rs in members.values() for r in rs})
    preds = {r: torch.load(preds_dir / f'{r}.preds.pt', map_location='cpu') for r in runs}
    return members, preds


def rankings(raw, pid, split, members, preds):
    """Full descending ranking (candidate indices) per deterministic selector, and N_RANDOM random permutations."""
    n = len(raw['features'])
    scores = {'direct': raw['direct'].float().abs(), 'influence': raw['influence'].float(),
              'knockout_oracle': raw['delta'].float().abs()}
    for name, runs in members.items():
        per = [preds[r][split][pid] for r in runs]
        if any(len(p) != n for p in per):
            raise ValueError(f'{pid}: saved predictions do not match the {n} candidates')
        scores[name] = sum(r01(p) for p in per) / len(per)
    order = {name: s.argsort(descending=True, stable=True) for name, s in scores.items()}
    seed = int(hashlib.sha256(pid.encode()).hexdigest()[:8], 16)
    rand = [torch.randperm(n, generator=torch.Generator().manual_seed(seed + d)) for d in range(N_RANDOM)]
    return order, rand


# --------------------------------------------------------------------------------------------- measurement
class JointFeatureMask:
    """Zero live decoder contributions at each MLP write, retaining original downstream computation."""

    def __init__(self, hf, transcoders, max_rows=48):
        self.hf = hf
        self.transcoders = transcoders
        self.max_rows = max_rows
        if (transcoders.feature_input_hook, transcoders.feature_output_hook) != ('mlp.hook_in', 'hook_mlp_out'):
            raise ValueError('Expected Gemma-3 per-layer transcoders at the MLP input/output')

    def _batch(self, raw, keeps):
        """Margins for [clean] + one row per keep set (tuple of kept candidate indices)."""
        with torch.no_grad():
            return self._batch_inner(raw, keeps)

    def _batch_inner(self, raw, keeps):
        device = next(self.hf.parameters()).device
        features = raw['features'].long()
        layer, pos, feature = features.unbind(dim=1)
        tokens = raw['tokens'].to(device).reshape(-1)
        count = len(keeps) + 1
        remove = torch.ones((count, len(features)), dtype=torch.bool)
        remove[0] = False
        for i, keep in enumerate(keeps, 1):
            remove[i, list(keep)] = False
        handles = []
        try:
            for layer_id in layer.unique().tolist():
                nodes = (layer == layer_id).nonzero(as_tuple=True)[0]
                rows, local_nodes = remove[:, nodes].nonzero(as_tuple=True)
                if not len(rows):
                    continue
                sites = rows * len(tokens) + pos[nodes[local_nodes]]
                sites, inverse = sites.unique(return_inverse=True)
                batch_row, position = (sites // len(tokens)).to(device), (sites % len(tokens)).to(device)
                feature_ids = feature[nodes].to(device)
                node_index, inverse = local_nodes.to(device), inverse.to(device)
                decoders = self.transcoders._get_decoder_vectors(layer_id, feature_ids)
                if decoders.dtype != torch.float32 or decoders.ndim != 2:
                    raise ValueError('Expected FP32 per-layer decoder vectors')
                pending = {}

                def read(_block, _args, out, l=layer_id, b=batch_row, p=position, inv=inverse,
                         fi=feature_ids, ni=node_index, decoder=decoders, state=pending):
                    live = self.transcoders.encode_layer(out[b, p], l)[inv, fi[ni]]
                    patch = out.new_zeros((len(b), out.shape[-1]))
                    patch.index_add_(0, inv, -live[:, None] * decoder[ni])
                    state['patch'] = patch

                def write(_block, _args, out, b=batch_row, p=position, state=pending):
                    out = out.clone()
                    out[b, p] += state.pop('patch')
                    return out

                block = self.hf.model.layers[layer_id]
                handles.append(block.pre_feedforward_layernorm.register_forward_hook(read))
                handles.append(block.post_feedforward_layernorm.register_forward_hook(write))
            hidden = self.hf.model(input_ids=tokens[None].expand(count, -1),
                                   use_cache=False).last_hidden_state[:, -1]
            logits = self.hf.lm_head(hidden)
        finally:
            for handle in handles:
                handle.remove()
        if not logits.isfinite().all():
            raise ValueError('Joint intervention produced non-finite logits')
        return readout(logits, raw).tolist()

    def margins(self, raw, keeps):
        """Clean margins (one per batch) and the margin of each unique keep set."""
        unique = list(dict.fromkeys(tuple(sorted(k)) for k in keeps))
        cleans, out = [], {}
        step = self.max_rows - 1
        for st in range(0, len(unique), step):
            chunk = unique[st:st + step]
            m = self._batch(raw, chunk)
            cleans.append(m[0])
            out.update(zip(chunk, m[1:]))
        return cleans, out


def readout(logits, raw):
    foil = raw['foil_id']
    competitor = logits.mean(-1) if foil is None or foil < 0 else logits[..., foil]
    return logits[..., raw['answer_id']] - competitor


def independent_margin(model, raw, keep):
    """Reference: circuit-tracer's own feature_intervention, zeroing every candidate not in ``keep``."""
    prompt = raw['record']['prompt']
    if not torch.equal(model.ensure_tokenized(prompt).flatten().cpu(), raw['tokens'].flatten()):
        raise ValueError('Reference tokenizer differs from the saved graph tokens')
    keep = set(keep)
    interventions = [(*loc, 0.) for i, loc in enumerate(raw['features'].tolist()) if i not in keep]
    logits, _ = model.feature_intervention(prompt, interventions, freeze_attention=False, return_activations=False)
    margin = float(readout(logits.reshape(-1, logits.shape[-1])[-1], raw))
    if not math.isfinite(margin):
        raise ValueError('Circuit Tracer produced a non-finite margin')
    return margin


def measure(args):
    from circuit_tracer import ReplacementModel
    from huggingface_hub import snapshot_download

    members, preds = load_members(args.preds, args.ens_dir)
    ref = preds[GROUPS['dirgine'][0]]
    pids = [(pid, s) for s in ('test', 'test_ood') for pid in sorted(ref[s])]
    if args.per_family:
        seen, keep = {}, []
        for pid, s in pids:
            fam = pid.rsplit('_', 1)[0]
            if seen.get(fam, 0) < args.per_family:
                keep.append((pid, s))
                seen[fam] = seen.get(fam, 0) + 1
        pids = keep
    if args.limit:
        pids = pids[:args.limit]
    pids = pids[args.shard_index::args.shard_count]

    model_path = snapshot_download(MODEL_ID, allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.jinja'])
    device = torch.device(args.device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = ReplacementModel.from_pretrained(model_path, TRANSCODERS, dtype=torch.float32, backend='nnsight',
                                             device=device)
    hf = model._module.eval()
    transcoders = getattr(model.transcoders, '_module', model.transcoders).eval()
    for module in (hf, transcoders):
        for tensor in chain(module.parameters(), module.buffers()):
            if tensor.is_floating_point() and tensor.dtype != torch.float32:
                raise ValueError('Joint knockout evaluation requires FP32 weights and buffers')
    if getattr(hf.config, 'final_logit_softcapping', None) is not None:
        raise ValueError('Joint knockout evaluation expects Gemma-3 logits without final soft capping')
    runner = JointFeatureMask(hf, transcoders, args.max_rows)

    args.out.mkdir(parents=True, exist_ok=True)
    meta = {'model': MODEL_ID, 'transcoders': TRANSCODERS, 'ks': list(KS), 'n_random': N_RANDOM,
            'members': members, 'method': 'live-joint-mlp-write-fp32 (evaluate_joint_pruning.JointFeatureMask)',
            'hardware': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
            'torch': str(torch.__version__), 'prompt_count': len(pids),
            'evaluator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.out / 'manifest.json').write_text(json.dumps(meta, indent=2) + '\n')
    out_file = args.out / 'margins.jsonl'
    done = set()
    if out_file.exists():
        done = {json.loads(line)['pid'] for line in out_file.read_text().splitlines() if line.strip()}
    checked = set()
    t0 = time.monotonic()
    with out_file.open('a') as output:
        for i, (pid, split) in enumerate(pids, 1):
            if pid in done:
                continue
            start = time.monotonic()
            raw = torch.load(args.data / f'{pid}.pt', map_location='cpu', weights_only=False)
            if raw['record']['id'] != pid:
                raise ValueError(f'{pid}: record id mismatch')
            n = len(raw['features'])
            order, rand = rankings(raw, pid, split, members, preds)
            sel = {name: {k: tuple(o[:k].tolist()) for k in KS} for name, o in order.items()}
            rsel = [{k: tuple(r[:k].tolist()) for k in KS} for r in rand]
            keeps = [()] + [v for d in sel.values() for v in d.values()] + [v for d in rsel for v in d.values()]
            cleans, by_keep = runner.margins(raw, keeps)
            spread = max(cleans) - min(cleans)
            clean = cleans[0]
            if abs(clean - float(raw['m'])) > 2e-4 or clean <= 0:
                raise ValueError(f'{pid}: clean margin {clean:.6f} does not match saved margin {float(raw["m"]):.6f}')
            margins = {name: {str(k): by_keep[tuple(sorted(v))] for k, v in d.items()} for name, d in sel.items()}
            margins['random'] = {str(k): [by_keep[tuple(sorted(d[k]))] for d in rsel] for k in KS}
            margins['all_removed'] = by_keep[()]
            family = raw['record']['family']
            check = None
            if args.check and family not in checked:
                check = {}
                for name, keep in (('dirgat_id@10', sel['dirgat_id'][10]), ('influence@50', sel['influence'][50]),
                                   ('all_removed', ())):
                    joint = by_keep[tuple(sorted(keep))]
                    reference = independent_margin(model, raw, keep)
                    check[name] = {'joint': joint, 'circuit_tracer': reference, 'abs_diff': abs(joint - reference)}
                    print(f'{pid} check {name}: joint {joint:.6f} circuit-tracer {reference:.6f} '
                          f'diff {abs(joint - reference):.3g}', flush=True)
                checked.add(family)
            output.write(json.dumps({'pid': pid, 'family': family, 'split': split, 'candidates': n,
                                     'tokens': int(raw['tokens'].numel()), 'saved_margin': float(raw['m']),
                                     'clean_margin': clean, 'clean_spread': spread, 'margins': margins,
                                     'check': check, 'seconds': time.monotonic() - start}) + '\n')
            output.flush()
            if i % 50 == 0:
                el = time.monotonic() - t0
                print(f'{i}/{len(pids)} prompts, {el / 60:.1f} min elapsed', flush=True)
    print(f'{len(pids)} prompts measured', flush=True)


# --------------------------------------------------------------------------------------------- analysis
MAIN = ['all_removed', 'random', 'direct', 'influence', 'dirgine', 'dirgat_noid', 'mlp_id', 'dirgat_id',
        'blend_id_noid', 'greedy_all', 'knockout_oracle']
SINGLE = ['dirgine_s0', 'dirgat_noid_s0', 'mlp_id_s0', 'dirgat_id_s0']
OURS = ['dirgat_noid', 'mlp_id', 'dirgat_id', 'blend_id_noid', 'greedy_all']
LABEL = {'all_removed': 'all removed (floor)', 'random': 'random', 'direct': '|direct effect|',
         'influence': 'circuit-tracer influence', 'dirgine': 'DirGINE 256x4 (3-seed)',
         'dirgat_noid': 'DirGATv2 + v2 + reg (3-seed)', 'mlp_id': 'Node MLP + feature-ID (3-seed)',
         'dirgat_id': 'DirGATv2 + feature-ID + Pearson (3-seed)', 'blend_id_noid': 'blend ID + non-ID',
         'greedy_all': 'greedy ensemble (all runs)', 'knockout_oracle': 'single-knockout oracle',
         'dirgine_s0': 'DirGINE seed 0', 'dirgat_noid_s0': 'DirGATv2 + reg seed 0',
         'mlp_id_s0': 'Node MLP + ID seed 0', 'dirgat_id_s0': 'DirGATv2 + ID seed 0'}
FAMS = ['sva', 'ioi', 'facts', 'antonyms', 'multihop']
SPLITS = {'test': 'Task test (714)', 'test_ood': 'FineWeb OOD (500)'}


def per_prompt(rows, sel, k):
    """Arrays (|m_clean - m_kept|, m_kept / m_clean, m_kept > 0) per prompt; random averages its draws."""
    import numpy as np
    err, ratio, keep = [], [], []
    for r in rows:
        mc = r['clean_margin']
        if sel == 'all_removed':
            mk = [r['margins']['all_removed']]
        elif sel == 'random':
            mk = r['margins']['random'][str(k)]
        else:
            mk = [r['margins'][sel][str(k)]]
        mk = np.asarray(mk)
        err.append(np.abs(mc - mk).mean())
        ratio.append((mk / mc).mean())
        keep.append((mk > 0).mean())
    return np.asarray(err), np.asarray(ratio), np.asarray(keep)


def boot_ci(x, reps=2000, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (reps, len(x)))
    m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def compare(a, b):
    """Paired test of per-prompt a vs b: mean diff, bootstrap 95% CI, Wilcoxon two-sided p."""
    import numpy as np
    from scipy.stats import wilcoxon
    d = a - b
    lo, hi = boot_ci(d)
    p = float(wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
    return {'diff': float(d.mean()), 'ci95': [lo, hi], 'wilcoxon_p': p}


def analyze(args):
    import numpy as np
    rows = [json.loads(line) for line in args.margins.read_text().splitlines() if line.strip()]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    sels = MAIN + SINGLE
    res = {'n_prompts': {}, 'metrics': {}, 'per_family': {}, 'tests': {}, 'checks': [], 'clean_spread_max': 0.0}
    res['clean_spread_max'] = max(r['clean_spread'] for r in rows)
    res['clean_vs_saved_max'] = max(abs(r['clean_margin'] - r['saved_margin']) for r in rows)
    res['checks'] = [{'pid': r['pid'], **r['check']} for r in rows if r.get('check')]
    res['candidates_lt_200'] = sum(r['candidates'] < 200 for r in rows)
    for split in SPLITS:
        srows = [r for r in rows if r['split'] == split]
        res['n_prompts'][split] = len(srows)
        res['metrics'][split], res['tests'][split] = {}, {}
        for k in KS:
            pk = {s: per_prompt(srows, s, k) for s in sels}
            mk = res['metrics'][split][k] = {}
            for s, (e, ra, kp) in pk.items():
                mk[s] = {'mae': float(e.mean()), 'mae_ci95': boot_ci(e), 'ratio_mean': float(ra.mean()),
                         'ratio_median': float(np.median(ra)), 'ratio_ci95': boot_ci(ra),
                         'preserved': float(kp.mean()), 'preserved_ci95': boot_ci(kp)}
            tk = res['tests'][split][k] = {}
            for s in OURS + SINGLE + ['knockout_oracle', 'influence', 'direct']:
                tk[s] = {}
                for base in ('dirgine', 'influence'):
                    if s == base:
                        continue
                    tk[s][base] = {'mae': compare(pk[s][0], pk[base][0]),
                                   'ratio': compare(pk[s][1], pk[base][1]),
                                   'preserved': compare(pk[s][2], pk[base][2])}
        if split == 'test':
            for fam in FAMS:
                frows = [r for r in srows if r['family'] == fam]
                res['per_family'][fam] = {'n': len(frows)}
                for k in KS:
                    res['per_family'][fam][k] = {}
                    for s in sels:
                        e, ra, kp = per_prompt(frows, s, k)
                        res['per_family'][fam][k][s] = {'mae': float(e.mean()), 'ratio_mean': float(ra.mean()),
                                                        'ratio_median': float(np.median(ra)),
                                                        'preserved': float(kp.mean())}
    (out / 'results.json').write_text(json.dumps(res, indent=1) + '\n')
    write_markdown(res, out / 'results.md')
    plots(res, out)
    print((out / 'results.md').read_text())


def fmt_p(p):
    return f'{p:.1e}' if p < 1e-3 else f'{p:.3f}'


def write_markdown(res, path):
    L = ['# Circuit faithfulness under joint pruning (Gemma-3-1B, FP32)', '',
         f"Prompts: {res['n_prompts']}. Clean margin vs saved margin: max |diff| "
         f"{res['clean_vs_saved_max']:.2e} logits; clean-row spread across batches: max {res['clean_spread_max']:.2e}.",
         'MAE = mean |m_clean - m_kept| (logits, lower is better). Ratio = m_kept / m_clean. '
         'Preserved = share of prompts with m_kept > 0. [ ] = 95% bootstrap CI over prompts.',
         'FineWeb has no foil (margin = answer logit - mean logit), so its margin never flips sign and "preserved" is '
         'trivially 100% there; use MAE and ratio for FineWeb.', '']
    if res['checks']:
        L += ['## circuit-tracer cross-check', '', '| prompt | mask | joint | circuit-tracer | abs diff |',
              '|---|---|---|---|---|']
        for c in res['checks']:
            for name, v in c.items():
                if name == 'pid':
                    continue
                L.append(f"| {c['pid']} | {name} | {v['joint']:.5f} | {v['circuit_tracer']:.5f} | {v['abs_diff']:.2e} |")
        L.append('')
    for split, title in SPLITS.items():
        L += [f'## {title}', '']
        for k in KS:
            m = res['metrics'][split][str(k)] if str(k) in res['metrics'][split] else res['metrics'][split][k]
            L += [f'### k = {k}', '', '| selector | MAE | ratio mean | ratio median | preserved |', '|---|---|---|---|---|']
            for s in MAIN + SINGLE:
                v = m[s]
                L.append(f"| {LABEL[s]} | {v['mae']:.3f} [{v['mae_ci95'][0]:.3f}, {v['mae_ci95'][1]:.3f}] | "
                         f"{v['ratio_mean']:.3f} | {v['ratio_median']:.3f} | {100 * v['preserved']:.1f}% |")
            L.append('')
        L += [f'### Paired tests vs DirGINE and influence ({title})', '',
              'Δ = selector − baseline (MAE: negative is better; preserved: positive is better). p = Wilcoxon signed-rank.',
              '', '| k | selector | ΔMAE vs DirGINE | p | Δpreserved vs DirGINE | ΔMAE vs influence | p | Δpreserved vs influence |',
              '|---|---|---|---|---|---|---|---|']
        for k in KS:
            t = res['tests'][split][str(k)] if str(k) in res['tests'][split] else res['tests'][split][k]
            for s in OURS + ['knockout_oracle']:
                a, b = t[s]['dirgine'], t[s]['influence']
                L.append(f"| {k} | {LABEL[s]} | {a['mae']['diff']:+.3f} [{a['mae']['ci95'][0]:+.3f}, "
                         f"{a['mae']['ci95'][1]:+.3f}] | {fmt_p(a['mae']['wilcoxon_p'])} | "
                         f"{100 * a['preserved']['diff']:+.1f} pp | {b['mae']['diff']:+.3f} [{b['mae']['ci95'][0]:+.3f}, "
                         f"{b['mae']['ci95'][1]:+.3f}] | {fmt_p(b['mae']['wilcoxon_p'])} | {100 * b['preserved']['diff']:+.1f} pp |")
        L.append('')
    L += ['## Per family (task test), MAE / preserved', '']
    for k in (10, 50):
        L += [f'### k = {k}', '', '| selector | ' + ' | '.join(f"{f} (n={res['per_family'][f]['n']})" for f in FAMS) + ' |',
              '|---|' + '---|' * len(FAMS)]
        for s in MAIN:
            cells = []
            for f in FAMS:
                pf = res['per_family'][f]
                v = (pf[str(k)] if str(k) in pf else pf[k])[s]
                cells.append(f"{v['mae']:.2f} / {100 * v['preserved']:.0f}%")
            L.append(f'| {LABEL[s]} | ' + ' | '.join(cells) + ' |')
        L.append('')
    path.write_text('\n'.join(L) + '\n')


def plots(res, out):
    import matplotlib
    import numpy as np
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'all_removed': '#b2bec3', 'random': '#636e72', 'direct': '#fdcb6e', 'influence': '#e17055',
              'dirgine': '#257de0', 'dirgat_noid': '#00b894', 'mlp_id': '#9b59b6', 'dirgat_id': '#e84393',
              'blend_id_noid': '#00cec9', 'greedy_all': '#d63031', 'knockout_oracle': '#1a1a1a'}
    curve_sels = [s for s in MAIN if s != 'all_removed']

    def get(d, k):
        return d[str(k)] if str(k) in d else d[k]

    def style(ax):
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.grid(color='#e7e7e7', linewidth=0.8)
        ax.set_axisbelow(True)

    # curves
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for i, (split, title) in enumerate(SPLITS.items()):
        third = ('preserved', 'answer preserved (m_kept > 0) ↑') if split == 'test' else \
            ('ratio_median', 'median m_kept / m_clean ↑')  # FineWeb margin (answer - mean logit) never flips
        for j, (key, ylab) in enumerate([('mae', 'margin MAE (logits) ↓'), ('ratio_mean', 'mean m_kept / m_clean ↑'),
                                         third]):
            ax = axes[i, j]
            for s in curve_sels:
                y = [get(res['metrics'][split], k)[s][key] for k in KS]
                ls = '--' if s in ('knockout_oracle', 'random') else '-'
                ax.plot(KS, y, ls, marker='o', ms=4, color=colors[s], label=LABEL[s], lw=2 if s in OURS else 1.4)
            floor = get(res['metrics'][split], KS[0])['all_removed'][key]
            ax.axhline(floor, color=colors['all_removed'], ls=':', lw=1.2, label=LABEL['all_removed'])
            if key.startswith('ratio'):
                ax.axhline(1, color='#999', lw=0.8)
            ax.set_xscale('log')
            ax.set_xticks(KS)
            ax.set_xticklabels(KS)
            ax.set_xlabel('kept feature nodes k')
            ax.set_ylabel(ylab)
            ax.set_title(title, fontsize=11)
            style(ax)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, frameon=False, fontsize=9)
    fig.suptitle('Joint-pruning faithfulness in Gemma-3-1B (keep top-k candidates, zero-ablate the rest)', fontsize=13)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(out / 'faithfulness_curves.png', dpi=180)
    plt.close(fig)

    # k = 10 bars
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.5))
    for i, (split, title) in enumerate(SPLITS.items()):
        m = get(res['metrics'][split], 10)
        second = ('preserved', 'preserved_ci95', 'answer preserved (m_kept > 0) ↑') if split == 'test' else \
            ('ratio_mean', 'ratio_ci95', 'mean m_kept / m_clean ↑')
        for j, (key, ci, ylab) in enumerate([('mae', 'mae_ci95', 'margin MAE (logits) ↓'), second]):
            ax = axes[i, j]
            vals = np.array([m[s][key] for s in MAIN])
            err = np.array([[m[s][key] - m[s][ci][0], m[s][ci][1] - m[s][key]] for s in MAIN]).T
            ax.bar(range(len(MAIN)), vals, yerr=err, color=[colors[s] for s in MAIN], capsize=3, width=.72)
            ax.set_xticks(range(len(MAIN)))
            ax.set_xticklabels([LABEL[s].replace(' (3-seed)', '') for s in MAIN], rotation=35, ha='right', fontsize=8)
            if key != 'mae':
                lo = min(m[s][ci][0] for s in MAIN)
                ax.set_ylim(max(0, lo - 0.05), 1.0 if key == 'preserved' else None)
            ax.set_ylabel(ylab)
            ax.set_title(f'{title}, k = 10', fontsize=11)
            style(ax)
            ax.grid(axis='x', visible=False)
    fig.tight_layout()
    fig.savefig(out / 'faithfulness_k10.png', dpi=180)
    plt.close(fig)

    # per family
    fam_sels = ['random', 'influence', 'dirgine', 'dirgat_noid', 'dirgat_id', 'greedy_all', 'knockout_oracle']
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.5))
    w = .8 / len(fam_sels)
    for i, k in enumerate((10, 50)):
        for j, (key, ylab) in enumerate([('mae', 'margin MAE (logits) ↓'), ('preserved', 'answer preserved ↑')]):
            ax = axes[i, j]
            for t, s in enumerate(fam_sels):
                y = [get(res['per_family'][f], k)[s][key] for f in FAMS]
                ax.bar(np.arange(len(FAMS)) + (t - len(fam_sels) / 2 + .5) * w, y, w, color=colors[s],
                       label=LABEL[s])
            ax.set_xticks(range(len(FAMS)))
            ax.set_xticklabels(FAMS)
            ax.set_ylabel(ylab)
            ax.set_title(f'Task test per family, k = {k}', fontsize=11)
            style(ax)
            ax.grid(axis='x', visible=False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / 'faithfulness_per_family.png', dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    m = sub.add_parser('measure')
    m.add_argument('--preds', type=Path, required=True, help='directory of <run>.preds.pt')
    m.add_argument('--ens-dir', type=Path, required=True, help='directory holding ens_*.json')
    m.add_argument('--data', type=Path, required=True, help='directory of HF data/<id>.pt files')
    m.add_argument('--out', type=Path, required=True)
    m.add_argument('--device', default='cuda')
    m.add_argument('--limit', type=int, default=0)
    m.add_argument('--per-family', type=int, default=0)
    m.add_argument('--shard', default='0/1')
    m.add_argument('--max-rows', type=int, default=48, help='batch rows per forward, including the clean row')
    m.add_argument('--check', action='store_true', help='cross-check 3 masks on the first prompt of each family')
    a = sub.add_parser('analyze')
    a.add_argument('--margins', type=Path, required=True)
    a.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.command == 'measure':
        args.shard_index, args.shard_count = map(int, args.shard.split('/'))
        measure(args)
    else:
        analyze(args)


if __name__ == '__main__':
    main()
