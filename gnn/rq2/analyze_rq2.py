#!/usr/bin/env python3
"""RQ2 analysis: do standard GNNs (message passing) beat the node MLP, with and without precomputed graph summaries?

    uv run --with numpy,scipy,pandas,scikit-learn,matplotlib python gnn/rq2/analyze_rq2.py \
        --rq1-bundle artifacts/rq1/local_only/bundle.npz --rq2-bundle artifacts/rq2/local_only/rq2_bundle.npz \
        --runs artifacts/rq2/runs --out artifacts/rq2

Conventions are those of gnn/rq1/analyze.py: eligible nodes = feature nodes; tie-averaged Spearman and stable-sort
P@k per prompt, averaged over the 714 test prompts (FineWeb: 500 OOD prompts); trained models mean +- std (ddof=1)
over seeds 0-2 of that average; paired tests on per-prompt metrics averaged over seeds; R^2 in the log-target space
t = log(1 + 100|delta|), raw model output and isotonic-calibrated on the training nodes.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'rq1'))
from analyze import boot_ci, graph_rank_metrics, style  # noqa: E402

KS = (5, 10, 20, 50, 100, 200, 500)
FAMS = ['sva', 'ioi', 'facts', 'antonyms', 'multihop']
FAM_LAB = {'sva': 'SVA', 'ioi': 'IOI', 'facts': 'Facts', 'antonyms': 'Antonyms', 'multihop': 'Multi-Hop'}
SEEDS = (0,)   # one seed: 40-epoch budget run on Dec 10 to meet the deadline (gnn/rq2/run_rq2.sh SEEDS=0 EPOCHS=40)
MODELS = ['mlp', 'gcn', 'sage', 'gatv2', 'gine_undirected']
LABEL = {'mlp': 'Node MLP', 'gcn': 'GCN', 'sage': 'GraphSAGE', 'gatv2': 'GATv2', 'gine_undirected': 'GINE'}
FEATSETS = {'base17': 'All 17 Features', 'intrinsic': 'Intrinsic Features Only'}
COL = {'mlp': '#2a6f97', 'gcn': '#8fbc8f', 'sage': '#3a7d44', 'gatv2': '#e0a458', 'gine_undirected': '#6a4c93',
       'Circuit-tracer influence': '#c8553d', '|Direct effect|': '#b08d57', 'Random': '#9aa5b1'}


def run_name(model, fs, seed):
    return f'{model}_d256_{fs}_seed{seed}'


def load(p):
    Z = np.load(p, allow_pickle=False)
    return {k: Z[k] for k in Z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rq1-bundle', type=Path, required=True)
    ap.add_argument('--rq2-bundle', type=Path, required=True)
    ap.add_argument('--runs', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    out = args.out
    (out / 'figures').mkdir(parents=True, exist_ok=True)
    B, R = load(args.rq1_bundle), load(args.rq2_bundle)
    for k in ('offset', 'pid', 'split', 'target', 'delta'):
        assert np.array_equal(B[k], R[k]), k
    pred = lambda r: B[f'pred__{r}'] if f'pred__{r}' in B else R[f'pred__{r}']
    split, off = B['split'], B['offset']
    absd = np.abs(B['delta'])
    node_split = np.repeat(split, np.diff(off))
    idx = {s: np.where(split == s)[0] for s in ('test', 'test_ood')}

    def per_graph(score, s, method, fs, seed):
        rows = []
        for g in idx[s]:
            sl = slice(off[g], off[g + 1])
            rows.append({'split': s, 'pid': B['pid'][g], 'family': B['family'][g], 'method': method, 'features': fs,
                         'seed': seed, **graph_rank_metrics(score[sl], absd[sl])})
        return rows

    # ------------------------------------------------------------------ per-prompt ranking metrics
    rows = []
    for s in idx:
        for sd in range(10):
            rows += per_graph(np.random.default_rng(1000 + sd).random(len(absd)), s, 'Random', '-', sd)
        rows += per_graph(B['influence'], s, 'Circuit-tracer influence', '-', -1)
        rows += per_graph(absd * 0 + np.abs(B['direct']), s, '|Direct effect|', '-', -1)
        for fs in FEATSETS:
            for m in MODELS:
                for sd in SEEDS:
                    rows += per_graph(pred(run_name(m, fs, sd)), s, m, fs, sd)
    P = pd.DataFrame(rows)
    P[P.split == 'test'].drop(columns='split').to_csv(out / 'per_prompt_metrics.csv', index=False, float_format='%.5f')
    mets = ['spearman', 'spearman_ordinal'] + [f'p@{k}' for k in KS]

    # ------------------------------------------------------------------ aggregate (test + FineWeb)
    agg, seed_rows = [], []
    for (s, m, fs), d in P.groupby(['split', 'method', 'features'], sort=False):
        ps = d.groupby('seed')[mets].mean()
        for sd, r in ps.iterrows():
            seed_rows.append({'split': s, 'method': m, 'features': fs, 'seed': sd, **r.to_dict()})
        row = {'split': s, 'method': m, 'label': LABEL.get(m, m), 'features': fs, 'n_graphs': d.pid.nunique(),
               'n_seeds': len(ps)}
        for k in mets:
            row[k] = ps[k].mean()
            row[f'{k}_std'] = ps[k].std(ddof=1) if len(ps) > 1 else np.nan
        agg.append(row)
    A = pd.DataFrame(agg)
    pd.DataFrame(seed_rows).to_csv(out / 'per_seed_results.csv', index=False, float_format='%.5f')

    # ------------------------------------------------------------------ regression (log target)
    te, tr = node_split == 'test', node_split == 'train'
    t_te, t_tr = B['target'][te].astype(np.float64), B['target'][tr].astype(np.float64)
    gid = np.unique(np.repeat(np.arange(len(split)), np.diff(off))[te], return_inverse=True)[1]

    def r2s(p):
        num = np.bincount(gid, (p - t_te) ** 2)
        ybar = np.bincount(gid, t_te) / np.bincount(gid)
        den = np.bincount(gid, (t_te - ybar[gid]) ** 2)
        return float(1 - ((p - t_te) ** 2).sum() / ((t_te - t_te.mean()) ** 2).sum()), float(np.mean(1 - num / den))

    reg = []
    for fs in FEATSETS:
        for m in MODELS:
            for sd in SEEDS:
                p = pred(run_name(m, fs, sd)).astype(np.float64)
                raw = r2s(p[te])
                cal = r2s(IsotonicRegression(out_of_bounds='clip').fit(p[tr], t_tr).predict(p[te]))
                reg.append({'method': m, 'features': fs, 'seed': sd, 'r2_raw_pooled': raw[0], 'r2_raw_per_graph': raw[1],
                            'r2_cal_pooled': cal[0], 'r2_cal_per_graph': cal[1]})
                print('r2', m, fs, sd, reg[-1], flush=True)
    for name, raw in (('Circuit-tracer influence', B['influence']), ('|Direct effect|', np.abs(B['direct']))):
        raw = raw.astype(np.float64)
        cal = r2s(IsotonicRegression(out_of_bounds='clip').fit(raw[tr], t_tr).predict(raw[te]))
        reg.append({'method': name, 'features': '-', 'seed': -1, 'r2_cal_pooled': cal[0], 'r2_cal_per_graph': cal[1]})
    RG = pd.DataFrame(reg)
    RG.to_csv(out / 'regression_metrics_per_seed.csv', index=False, float_format='%.5f')
    rcols = ['r2_raw_pooled', 'r2_raw_per_graph', 'r2_cal_pooled', 'r2_cal_per_graph']
    RA = RG.groupby(['method', 'features'])[rcols].agg(['mean', 'std'])
    RA.columns = [c if s == 'mean' else f'{c}_std' for c, s in RA.columns]
    RA = RA.reset_index()

    # ------------------------------------------------------------------ main table
    T = A[A.split == 'test'].drop(columns='split').merge(RA, on=['method', 'features'], how='left')
    F = A[A.split == 'test_ood'][['method', 'features', 'spearman', 'spearman_std', 'p@10', 'p@10_std']]
    F.columns = ['method', 'features'] + [f'fineweb_{c}' for c in F.columns[2:]]
    T = T.merge(F, on=['method', 'features'], how='left')
    T.to_csv(out / 'main_metrics.csv', index=False, float_format='%.5f')

    # ------------------------------------------------------------------ paired tests: each GNN vs node MLP (same inputs)
    tests = []
    for s in idx:
        Ps = P[P.split == s]
        for fs in FEATSETS:
            base = {k: Ps[(Ps.method == 'mlp') & (Ps.features == fs)].groupby('pid')[k].mean() for k in ('spearman', 'p@10', 'p@50')}
            for m in MODELS[1:] + ['mlp_intrinsic_vs_influence']:
                for k in ('spearman', 'p@10', 'p@50'):
                    if m == 'mlp_intrinsic_vs_influence':
                        if fs != 'intrinsic':
                            continue
                        x = base[k]; y = Ps[Ps.method == 'Circuit-tracer influence'].set_index('pid')[k]; a, b = 'mlp', 'influence'
                    else:
                        x = Ps[(Ps.method == m) & (Ps.features == fs)].groupby('pid')[k].mean(); y = base[k]; a, b = m, 'mlp'
                    x, y = x.align(y, join='inner')
                    dl = (x - y).values
                    lo, hi = boot_ci(dl)
                    w = stats.wilcoxon(x.values, y.values)
                    tests.append({'split': s, 'features': fs, 'a': a, 'b': b, 'metric': k, 'n': len(dl),
                                  'mean_a': float(x.mean()), 'mean_b': float(y.mean()), 'mean_diff': float(dl.mean()),
                                  'boot95_lo': lo, 'boot95_hi': hi, 'wilcoxon_p': float(w.pvalue),
                                  'frac_a_better': float((dl > 0).mean())})
    S = pd.DataFrame(tests)
    S.to_csv(out / 'paired_tests.csv', index=False, float_format='%.6g')

    # ------------------------------------------------------------------ per family (test)
    fam = []
    Pt = P[P.split == 'test']
    for (m, fs), d in Pt[Pt.method.isin(MODELS)].groupby(['method', 'features']):
        for f in FAMS:
            ps = d[d.family == f].groupby('seed')[['spearman', 'p@10', 'p@50']].mean()
            fam.append({'method': m, 'features': fs, 'family': f, 'n': d[d.family == f].pid.nunique(),
                        **{k: ps[k].mean() for k in ps}, **{f'{k}_std': ps[k].std(ddof=1) for k in ps}})
    for m in ('Circuit-tracer influence', '|Direct effect|'):
        d = Pt[Pt.method == m]
        for f in FAMS:
            fam.append({'method': m, 'features': '-', 'family': f, 'n': (d.family == f).sum(),
                        **d[d.family == f][['spearman', 'p@10', 'p@50']].mean().to_dict()})
    FM = pd.DataFrame(fam)
    FM.to_csv(out / 'per_family_metrics.csv', index=False, float_format='%.5f')

    # ------------------------------------------------------------------ training curves
    curves = []
    for js in sorted(args.runs.glob('*.json')):
        j = json.loads(js.read_text())
        for h in j['history']:
            curves.append({'run': js.stem, **h})
    pd.DataFrame(curves).to_csv(out / 'training_curves.csv', index=False, float_format='%.5f')

    print(T[['method', 'features', 'spearman', 'spearman_std', 'p@10', 'p@50', 'r2_raw_pooled', 'r2_cal_pooled',
             'fineweb_spearman']].to_string())
    figures(out, T, S, FM, P)


# ====================================================================== figures
def save(fig, out, name):
    fig.savefig(out / 'figures' / f'{name}.png', dpi=300)
    fig.savefig(out / 'figures' / f'{name}.svg')


def figures(out, T, S, FM, P):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    style()
    Ti = T.set_index(['method', 'features'])
    infl, dirr = Ti.loc[('Circuit-tracer influence', '-')], Ti.loc[('|Direct effect|', '-')]
    x = np.arange(len(MODELS))
    mets = [('spearman', 'Spearman ρ'), ('p@10', 'Precision@10'), ('p@50', 'Precision@50'),
            ('r2_cal_pooled', 'Calibrated R²')]

    def ref_lines(ax, k, legend=False):
        for name, row, ls in (('Circuit-Tracer Influence', infl, ':'), ('|Direct Effect|', dirr, (0, (1, 3)))):
            if k in row and not np.isnan(row[k]):
                ax.axhline(row[k], color=COL['Circuit-tracer influence' if 'Influence' in name else '|Direct effect|'],
                           ls=':', lw=1.6, label=name if legend else None, zorder=1)

    # ---- Figure 1: all 17 features, every model
    fig, axs = plt.subplots(1, 4, figsize=(13.2, 3.7))
    for ax, (k, title) in zip(axs, mets):
        v = [Ti.loc[(m, 'base17'), k] for m in MODELS]
        e = [Ti.loc[(m, 'base17'), f'{k}_std'] for m in MODELS]
        ax.bar(x, v, 0.68, yerr=e, capsize=2.5, color=[COL[m] for m in MODELS], error_kw={'lw': 0.9}, zorder=2)
        for xi, vi, ei in zip(x, v, e):
            ax.text(xi, vi + (ei if not np.isnan(ei) else 0) + 0.008, f'{vi:.3f}', ha='center', va='bottom', fontsize=6.8)
        ref_lines(ax, k, legend=(k == 'spearman'))
        lo = 0.30
        ax.set_ylim(lo, max(v) + 0.06)
        ax.set_xticks(x, [LABEL[m] for m in MODELS], rotation=30, ha='right')
        ax.set_title(title)
        ax.yaxis.grid(True, linestyle='--', alpha=0.3, color='#888'); ax.set_axisbelow(True)
    axs[0].set_ylabel('Mean Over 714 Test Prompts')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, 0.02))
    fig.suptitle('Standard GNNs vs. Node MLP on All 17 Node Features', fontweight='bold', fontsize=11,
                 x=0.01, ha='left', y=0.99)
    fig.text(0.01, -0.09, 'All models: width 256 × 4 layers, λ = 0.9, same 40-epoch budget, seed 0. '
             'Calibrated R²: isotonic fit of each score to t = log(1 + 100·|Δ|) on training nodes.', fontsize=7, color='#555')
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    save(fig, out, 'fig1_gnn_vs_mlp'); plt.close(fig)

    # ---- Figure 2: remove the precomputed graph summaries
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.9))
    w = 0.38
    for ax, (k, title) in zip(axs, mets[:2]):
        for j, (fs, lab) in enumerate(FEATSETS.items()):
            v = [Ti.loc[(m, fs), k] for m in MODELS]
            e = [Ti.loc[(m, fs), f'{k}_std'] for m in MODELS]
            xs = x + (j - 0.5) * w
            ax.bar(xs, v, w, yerr=e, capsize=2, color=[COL[m] for m in MODELS], alpha=1.0 if j == 0 else 0.45,
                   hatch=None if j == 0 else '///', edgecolor='white' if j == 0 else [COL[m] for m in MODELS],
                   lw=0.0 if j == 0 else 0.8, error_kw={'lw': 0.8}, zorder=2)
            for xi, vi in zip(xs, v):
                ax.text(xi, vi + 0.008, f'{vi:.2f}', ha='center', va='bottom', fontsize=6.3)
        ref_lines(ax, k, legend=(k == 'spearman'))
        ax.set_xticks(x, [LABEL[m] for m in MODELS])
        ax.set_ylim(0.25, 0.75)
        ax.set_title(title)
        ax.yaxis.grid(True, linestyle='--', alpha=0.3, color='#888'); ax.set_axisbelow(True)
    axs[0].set_ylabel('Mean Over 714 Test Prompts')
    h, l = axs[0].get_legend_handles_labels()
    h = [Patch(facecolor='#777', label=FEATSETS['base17']),
         Patch(facecolor='#777', alpha=0.45, hatch='///', edgecolor='#777', label=FEATSETS['intrinsic'])] + h
    fig.legend(h, [FEATSETS['base17'], FEATSETS['intrinsic'] + ' (No Graph Summaries)'] + l, ncol=4, fontsize=8,
               loc='upper center', bbox_to_anchor=(0.5, 0.03))
    fig.suptitle('Removing Precomputed Graph Summaries: The Node MLP Collapses, GNNs Recover', fontweight='bold',
                 fontsize=11, x=0.01, ha='left', y=0.99)
    fig.text(0.01, -0.1, 'Intrinsic features: node type, layer, position, last-position flag, activation. Dropped: '
             'direct effect, influence, degrees, input/output weight sums. Same training for every bar (seed 0).',
             fontsize=7, color='#555')
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    save(fig, out, 'fig2_graph_summary_ablation'); plt.close(fig)

    # ---- Figure 3: gain of each GNN over the node MLP (paired, 95% bootstrap CI)
    St = S[(S.split == 'test') & (S.b == 'mlp')]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.5), sharey=False)
    gnns = MODELS[1:]
    for ax, (k, title) in zip(axs, mets[:2]):
        for j, (fs, lab) in enumerate(FEATSETS.items()):
            d = St[(St.features == fs) & (St.metric == k)].set_index('a').loc[gnns]
            xs = np.arange(len(gnns)) + (j - 0.5) * w
            ax.bar(xs, d.mean_diff, w, color=[COL[m] for m in gnns], alpha=1.0 if j == 0 else 0.45,
                   hatch=None if j == 0 else '///', edgecolor='white' if j == 0 else [COL[m] for m in gnns],
                   lw=0 if j == 0 else 0.8, zorder=2,
                   yerr=[d.mean_diff - d.boot95_lo, d.boot95_hi - d.mean_diff], capsize=2, error_kw={'lw': 0.8})
            for xi, (_, r) in zip(xs, d.iterrows()):
                ax.text(xi, max(r.boot95_hi, 0) + 0.004, (f'{r.mean_diff:+.3f}\n{100 * r.frac_a_better:.0f}%' if k == 'spearman' else f'{r.mean_diff:+.3f}'),
                        ha='center', va='bottom', fontsize=6.0, linespacing=1.0)
        ax.axhline(0, color='k', lw=0.7)
        ax.set_xticks(np.arange(len(gnns)), [LABEL[m] for m in gnns])
        ax.set_title(f'Gain Over Node MLP: {title}')
        ax.set_ylim(min(-0.01, St[St.metric == k].boot95_lo.min() - 0.01), St[St.metric == k].boot95_hi.max() * 1.25 + 0.01)
        ax.yaxis.grid(True, linestyle='--', alpha=0.3, color='#888'); ax.set_axisbelow(True)
    axs[0].set_ylabel('GNN − Node MLP (Same Inputs)')
    h = [Patch(facecolor='#777', label=FEATSETS['base17']),
         Patch(facecolor='#777', alpha=0.45, hatch='///', edgecolor='#777', label=FEATSETS['intrinsic'])]
    fig.legend(h, [p.get_label() for p in h], ncol=2, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, 0.03))
    fig.suptitle('How Much Message Passing Adds Over the Node MLP', fontweight='bold', fontsize=11, x=0.01, ha='left', y=0.99)
    fig.text(0.01, -0.1, 'Bars: mean paired difference over 714 test prompts; error bars: 95% bootstrap CI over prompts. '
             'Spearman labels: difference and share of prompts where the GNN wins.', fontsize=7, color='#555')
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    save(fig, out, 'fig3_gain_over_mlp'); plt.close(fig)

    # ---- Figure 4: Precision@k (all 17 features)
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.8), sharey=True)
    for ax, fs in zip(axs, FEATSETS):
        for name in ('Circuit-tracer influence', '|Direct effect|'):
            ax.plot(KS, [Ti.loc[(name, '-'), f'p@{k}'] for k in KS], ls=':', lw=1.6, marker='o', ms=3, color=COL[name],
                    label={'Circuit-tracer influence': 'Circuit-Tracer Influence', '|Direct effect|': '|Direct Effect|'}[name])
        for m in MODELS:
            ax.plot(KS, [Ti.loc[(m, fs), f'p@{k}'] for k in KS], marker='o', ms=3.5, lw=2.4 if m == 'mlp' else 1.6,
                    ls='--' if m == 'mlp' else '-', color=COL[m], label=LABEL[m])
        ax.set_xscale('log'); ax.set_xticks(KS, [str(k) for k in KS]); ax.minorticks_off()
        ax.set_xlabel('Top-k Feature Nodes (of ~1,000)')
        ax.set_title(FEATSETS[fs])
        ax.yaxis.grid(True, linestyle='--', alpha=0.3, color='#888'); ax.set_axisbelow(True)
    axs[0].set_ylabel('Precision@k'); axs[0].set_ylim(0.2, 0.8)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=7, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, 0.03))
    fig.suptitle('Precision@k on 714 Test Prompts', fontweight='bold', fontsize=11, x=0.01, ha='left', y=0.99)
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    save(fig, out, 'fig4_precision_at_k'); plt.close(fig)

    # ---- Figure 5: per-prompt Spearman, best GNN vs node MLP, both input sets
    Pt = P[P.split == 'test']
    best = {fs: max(MODELS[1:], key=lambda m: Ti.loc[(m, fs), 'spearman']) for fs in FEATSETS}
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.2))
    fcol = dict(zip(FAMS, ['#2a6f97', '#c8553d', '#e0a458', '#6a4c93', '#3a7d44']))
    for ax, fs in zip(axs, FEATSETS):
        g = Pt[(Pt.method == best[fs]) & (Pt.features == fs)].groupby('pid').agg(s=('spearman', 'mean'), f=('family', 'first'))
        mm = Pt[(Pt.method == 'mlp') & (Pt.features == fs)].groupby('pid')['spearman'].mean().loc[g.index]
        for f in FAMS:
            k = g.f == f
            ax.scatter(mm[k], g.s[k], s=6, alpha=0.6, color=fcol[f], lw=0, label=FAM_LAB[f])
        lo, hi = 0.25, 0.85
        ax.plot([lo, hi], [lo, hi], color='k', lw=0.8, ls='--')
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
        ax.set_xlabel('Node MLP: Per-Prompt Spearman'); ax.set_ylabel(f'{LABEL[best[fs]]}: Per-Prompt Spearman')
        win = float((g.s > mm).mean())
        ax.set_title(f'{FEATSETS[fs]}')
        ax.text(0.97, 0.04, f'{LABEL[best[fs]]} Wins on {100 * win:.1f}%\nMean Δρ = {float((g.s - mm).mean()):+.3f}',
                transform=ax.transAxes, ha='right', va='bottom', fontsize=7.5,
                bbox=dict(fc='white', ec='#ccc', lw=0.5, boxstyle='round,pad=0.3'))
    axs[0].legend(fontsize=7, loc='upper left', markerscale=2.5)
    fig.suptitle('Per-Prompt Comparison: Best GNN vs. Node MLP', fontweight='bold', fontsize=11,
                 x=0.01, ha='left', y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save(fig, out, 'fig5_per_prompt'); plt.close(fig)

    # ---- Figure 6: per-family Spearman gain over the node MLP
    Fi = FM.set_index(['method', 'features', 'family'])
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.6), sharey=True)
    gnns = MODELS[1:]
    for ax, fs in zip(axs, FEATSETS):
        for i, m in enumerate(gnns):
            d = [Fi.loc[(m, fs, f), 'spearman'] - Fi.loc[('mlp', fs, f), 'spearman'] for f in FAMS]
            ax.bar(np.arange(len(FAMS)) + (i - 1.5) * 0.2, d, 0.2, color=COL[m], label=LABEL[m], zorder=2)
        ax.axhline(0, color='k', lw=0.7)
        n = [int(Fi.loc[('mlp', fs, f), 'n']) for f in FAMS]
        ax.set_xticks(np.arange(len(FAMS)), [f'{FAM_LAB[f]}\n(n={k})' for f, k in zip(FAMS, n)])
        ax.set_title(FEATSETS[fs])
        ax.yaxis.grid(True, linestyle='--', alpha=0.3, color='#888'); ax.set_axisbelow(True)
    axs[0].set_ylabel('Δ Spearman vs. Node MLP')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, 0.03))
    fig.suptitle('Message-Passing Gain by Task Family', fontweight='bold', fontsize=11, x=0.01, ha='left', y=0.99)
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    save(fig, out, 'fig6_per_family'); plt.close(fig)

    # ---- Figure 7: in-distribution vs FineWeb
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.7), sharey=True)
    for ax, fs in zip(axs, FEATSETS):
        for j, (k, lab) in enumerate((('spearman', 'In-Distribution Test (714)'), ('fineweb_spearman', 'FineWeb OOD (500)'))):
            v = [Ti.loc[(m, fs), k] for m in MODELS]
            e = [Ti.loc[(m, fs), f'{k}_std'] for m in MODELS]
            xs = x + (j - 0.5) * w
            ax.bar(xs, v, w, yerr=e, capsize=2, color=[COL[m] for m in MODELS], alpha=1.0 if j == 0 else 0.45,
                   hatch=None if j == 0 else '...', edgecolor='white' if j == 0 else [COL[m] for m in MODELS],
                   lw=0 if j == 0 else 0.8, error_kw={'lw': 0.8}, zorder=2)
            for xi, vi in zip(xs, v):
                ax.text(xi, vi + 0.006, f'{vi:.2f}', ha='center', va='bottom', fontsize=6.3)
        for kk, ls, lab in (('spearman', ':', 'Influence, Test'), ('fineweb_spearman', (0, (1, 3)), 'Influence, FineWeb')):
            ax.axhline(infl[kk], color=COL['Circuit-tracer influence'], ls=ls, lw=1.5, label=lab)
        ax.set_xticks(x, [LABEL[m] for m in MODELS])
        ax.set_ylim(0.4, 0.72)
        ax.set_title(FEATSETS[fs])
        ax.yaxis.grid(True, linestyle='--', alpha=0.3, color='#888'); ax.set_axisbelow(True)
    axs[0].set_ylabel('Spearman ρ')
    h, l = axs[0].get_legend_handles_labels()
    h = [Patch(facecolor='#777', label='In-Distribution Test (714)'),
         Patch(facecolor='#777', alpha=0.45, hatch='...', edgecolor='#777', label='FineWeb OOD (500)')] + h
    fig.legend(h, [p.get_label() for p in h[:2]] + l, ncol=4, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, 0.03))
    fig.suptitle('Generalization to Natural Web Text (FineWeb)', fontweight='bold', fontsize=11, x=0.01, ha='left', y=0.99)
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    save(fig, out, 'fig7_fineweb'); plt.close(fig)


if __name__ == '__main__':
    main()
