#!/usr/bin/env python3
"""RQ1 Step 2: validate the graph dataset built by gnn/build_dataset.py against the raw per-prompt files.

Reads the raw ``data/<id>.pt`` files (mridulag/gemma3-1b-attribution-knockouts) and the built ``graphs_k16.pt``
and writes a JSON report: split sizes (overall / per family), label-mask eligibility (feature nodes only),
missing / non-finite values, target and delta consistency, ties in |delta|, duplicate prompts across splits, and
target-leakage checks (no node-input column is a function of the knockout label).

    python gnn/rq1/validate_dataset.py --raw /root/hf/data --graphs /root/graphs_k16.pt --out validation.json
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch


def spearman(a, b):
    ra, rb = a.argsort().argsort().astype(float), b.argsort().argsort().astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra * rb).sum() / max(np.sqrt((ra ** 2).sum() * (rb ** 2).sum()), 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', type=Path, required=True)
    ap.add_argument('--graphs', type=Path, required=True)
    ap.add_argument('--records', type=Path, default=None, help='records.jsonl (optional)')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    blob = torch.load(args.graphs, weights_only=False)
    graphs, split, fams, feats = blob['graphs'], blob['split'], blob['families'], blob['features']
    rep = {'k': blob['k'], 'n_graphs': len(graphs), 'features': feats, 'n_features': len(feats)}
    rep['split_counts'] = dict(Counter(split.values()))
    per_fam = defaultdict(Counter)
    for g in graphs:
        per_fam[fams[g.family]][split[g.pid]] += 1
    rep['split_counts_by_family'] = {f: dict(c) for f, c in per_fam.items()}
    rep['pids_unique'] = len({g.pid for g in graphs}) == len(graphs)

    issues = defaultdict(list)
    stats = defaultdict(list)
    prompts = defaultdict(set)      # prompt text -> splits
    cf_prompts = defaultdict(set)
    leak_corr = defaultdict(list)   # per-feature Spearman with target on a sample of train graphs
    split_pids = defaultdict(list)
    for gi, g in enumerate(graphs):
        s = split[g.pid]
        split_pids[s].append(g.pid)
        d = torch.load(args.raw / f'{g.pid}.pt', map_location='cpu', weights_only=False)
        nF = len(d['effect'])
        mk = g.label_mask
        # eligibility: label mask == the first nF nodes == is_feature column; no error/token/output node labelled
        isf = g.x[:, feats.index('is_feature')] > 0.5
        if int(mk.sum()) != nF or not bool(mk[:nF].all()) or bool(mk[nF:].any()):
            issues['label_mask_not_feature_nodes'].append(g.pid)
        if not torch.equal(isf, mk):
            issues['mask_vs_is_feature_mismatch'].append(g.pid)
        for col in ('is_error', 'is_token', 'is_output'):
            if bool((g.x[mk, feats.index(col)] > 0.5).any()):
                issues[f'labelled_{col}'].append(g.pid)
        # missing / non-finite
        for key in ('delta', 'effect', 'influence', 'direct', 'acts'):
            v = d[key].float()
            if v.numel() != nF:
                issues[f'{key}_wrong_length'].append(g.pid)
            if not torch.isfinite(v).all():
                issues[f'{key}_nonfinite'].append(g.pid)
        for key in ('x', 'edge_attr', 'delta', 'target'):
            if not torch.isfinite(getattr(g, key)).all():
                issues[f'graph_{key}_nonfinite'].append(g.pid)
        # label consistency: built delta == raw delta, delta == effect / m, target == log1p(100 |delta|)
        dl = g.delta[mk]
        if not torch.equal(dl, d['delta'].float()):
            issues['delta_mismatch_raw'].append(g.pid)
        m = float(d['m'])
        rel = (d['effect'].double() / m - d['delta'].double()).abs().max().item()
        stats['max_abs_delta_minus_effect_over_m'].append(rel)
        if not torch.allclose(g.target[mk], torch.log1p(100 * dl.abs())):
            issues['target_not_log1p_100_absdelta'].append(g.pid)
        if bool((g.delta[~mk] != 0).any()) or bool((g.target[~mk] != 0).any()):
            issues['nonzero_label_on_ineligible_node'].append(g.pid)
        if m <= 0:
            issues['nonpositive_clean_margin'].append(g.pid)
        a = dl.abs().numpy()
        stats['n_feature_nodes'].append(nF)
        stats['frac_zero_delta'].append(float((a == 0).mean()))
        stats['frac_tied_absdelta'].append(1 - len(np.unique(a)) / len(a))
        srt = np.sort(a)[::-1]
        for k in (5, 10, 20, 50, 100, 200, 500):
            if k < len(srt):
                stats[f'tie_at_top{k}_boundary'].append(bool(srt[k - 1] == srt[k]))
        stats['max_abs_delta'].append(float(a.max()))
        # duplicates
        r = d['record']
        prompts[r.get('prompt')].add(s)
        if r.get('counterfactual_prompt') or r.get('cf_prompt'):
            cf_prompts[r.get('counterfactual_prompt') or r.get('cf_prompt')].add(s)
        # leakage probe on train graphs (every 10th)
        if s == 'train' and gi % 10 == 0:
            t = g.target[mk].numpy()
            for j, f in enumerate(feats):
                col = g.x[mk, j].numpy()
                if np.unique(col).size > 1:
                    leak_corr[f].append(spearman(col, t))
        if gi % 500 == 0:
            print(gi, len(graphs), flush=True)

    rep['record_keys'] = sorted(r.keys())
    rep['issues'] = {k: {'count': len(v), 'examples': v[:10]} for k, v in issues.items()}
    rep['n_issue_types'] = len(issues)
    n = np.array(stats['n_feature_nodes'])
    rep['feature_nodes_per_graph'] = {'min': int(n.min()), 'max': int(n.max()), 'mean': float(n.mean()),
                                      'n_graphs_lt_500': int((n < 500).sum()), 'n_graphs_lt_1000': int((n < 1000).sum())}
    rep['max_abs_delta_minus_effect_over_m'] = float(max(stats['max_abs_delta_minus_effect_over_m']))
    rep['frac_zero_delta_mean'] = float(np.mean(stats['frac_zero_delta']))
    rep['frac_tied_absdelta_mean'] = float(np.mean(stats['frac_tied_absdelta']))
    rep['frac_graphs_with_tie_at_topk_boundary'] = {k: float(np.mean(stats[f'tie_at_top{k}_boundary']))
                                                    for k in (5, 10, 20, 50, 100, 200, 500)}
    rep['max_abs_delta'] = {'median': float(np.median(stats['max_abs_delta'])), 'max': float(np.max(stats['max_abs_delta']))}
    dup = {p: sorted(ss) for p, ss in prompts.items() if len(ss) > 1}
    rep['prompts'] = {'n_graphs': len(graphs), 'n_unique_prompt_texts': len(prompts),
                      'n_prompt_texts_in_multiple_splits': len(dup), 'examples': list(dup.items())[:10],
                      'n_cf_prompt_texts': len(cf_prompts)}
    rep['counterfactual_prompts_in_multiple_splits'] = sum(1 for ss in cf_prompts.values() if len(ss) > 1)
    rep['leakage_probe'] = {
        'note': 'Spearman(node-input column, target) on feature nodes of every 10th train graph. Inputs are built '
                'from the attribution graph only (gnn/build_dataset.convert never reads delta/effect/m_ko/dlogprob); '
                'a |rho| near 1 would indicate leakage.',
        'mean_spearman': {f: float(np.mean(v)) for f, v in leak_corr.items()},
        'max_abs_mean_spearman': float(max(abs(np.mean(v)) for v in leak_corr.values()))}
    rep['split_pids'] = {s: sorted(v) for s, v in split_pids.items()}
    args.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != 'split_pids'}, indent=1)[:6000])


if __name__ == '__main__':
    main()
