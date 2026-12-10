#!/usr/bin/env python3
"""RQ1 analysis: ranking + regression metrics, statistics and blog figures from the export_preds.py bundle.

    uv run --with numpy,scipy,pandas,scikit-learn,matplotlib python gnn/rq1/analyze.py \
        --bundle artifacts/rq1/local_only/bundle.npz --runs artifacts/rq1/runs --out artifacts/rq1

Conventions (identical for every method):
* Eligible nodes: the feature nodes of each graph (label_mask); error / token / logit nodes are never scored.
* Ground truth ranking: |delta| per graph, descending.
* Spearman: Pearson correlation of *average* ranks (scipy.stats.spearmanr, ties share their mean rank). The original
  gnn/train.py uses ordinal ranks (ties broken by index order); both are reported for the reproduction check.
* P@k = |top-k by score  intersect  top-k by |delta|| / k with k_eff = min(k, n_eligible). Ties inside the top-k
  boundary are broken by node index (stable sort) for both score and truth; how often the truth has a tie exactly
  at the boundary is in dataset_validation.json.
* Per-graph metrics are averaged over the 714 test graphs. Trained models: mean +- std over 3 seeds of that average.
  Random: mean +- std over 10 seeds. Deterministic baselines: 95% bootstrap CI over prompts.
* Paired tests use per-prompt metrics of the seed-averaged *metric* (no prediction ensembling).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression

KS = (5, 10, 20, 50, 100, 200, 500)
FAMS = ['sva', 'ioi', 'facts', 'antonyms', 'multihop']
N_RANDOM = 10
N_BOOT = int(__import__("os").environ.get("N_BOOT", 10000))
COL = {'Random': '#9aa5b1', '|Direct effect|': '#e0a458', 'Circuit-tracer influence': '#c8553d',
       'Node MLP 256 (rank)': '#2a6f97', 'Node MLP 512 (rank)': '#61a5c2', 'Node MLP 256 (regression)': '#6a4c93'}


# ----------------------------------------------------------------------------------------------- metrics
def ordinal_ranks(v):
    r = np.empty(len(v)); r[np.argsort(v, kind='stable')] = np.arange(len(v)); return r


def pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-12))


def graph_rank_metrics(score, absd):
    n = len(score)
    out = {'n': n, 'spearman': pearson(stats.rankdata(score), stats.rankdata(absd)),
           'spearman_ordinal': pearson(ordinal_ranks(score), ordinal_ranks(absd))}
    os_, ot = np.argsort(-score, kind='stable'), np.argsort(-absd, kind='stable')
    for k in KS:
        ke = min(k, n)
        out[f'p@{k}'] = len(np.intersect1d(os_[:ke], ot[:ke], assume_unique=True)) / ke
    return out


def per_graph_table(score, B, idx, method, seed):
    rows = []
    for gi in idx:
        sl = slice(B['offset'][gi], B['offset'][gi + 1])
        m = graph_rank_metrics(score[sl], np.abs(B['delta'][sl]))
        rows.append({'pid': B['pid'][gi], 'family': B['family'][gi], 'method': method, 'seed': seed, **m})
    return rows


def boot_ci(x, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def reg_metrics(pred, true):
    err = pred - true
    return {'r2': float(1 - (err ** 2).sum() / ((true - true.mean()) ** 2).sum()), 'mae': float(np.abs(err).mean()),
            'rmse': float(np.sqrt((err ** 2).mean()))}


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', type=Path, required=True)
    ap.add_argument('--runs', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    out = args.out; (out / 'figures').mkdir(parents=True, exist_ok=True)
    Z = np.load(args.bundle, allow_pickle=False)
    B = {k: Z[k] for k in Z.files}
    split = B['split']
    node_split = np.repeat(split, np.diff(B['offset']))
    test_idx = np.where(split == 'test')[0]
    runs = sorted(k[6:] for k in B if k.startswith('pred__'))
    groups = {'Node MLP 256 (rank)': [r for r in runs if r.startswith('mlp_d256_rank')],
              'Node MLP 512 (rank)': [r for r in runs if r.startswith('mlp_d512_rank')],
              'Node MLP 256 (regression)': [r for r in runs if r.startswith('mlp_d256_reg')]}
    print('runs', runs)

    # ---------------- per-prompt ranking metrics (test)
    rows = []
    for s in range(N_RANDOM):
        rng = np.random.default_rng(1000 + s)
        rows += per_graph_table(rng.random(len(B['delta'])), B, test_idx, 'Random', s)
    rows += per_graph_table(np.abs(B['direct']), B, test_idx, '|Direct effect|', -1)
    rows += per_graph_table(B['influence'], B, test_idx, 'Circuit-tracer influence', -1)
    for g, rs in groups.items():
        for r in rs:
            rows += per_graph_table(B[f'pred__{r}'], B, test_idx, g, int(r.rsplit('seed', 1)[1]))
    P = pd.DataFrame(rows)
    P.to_csv(out / 'per_prompt_metrics.csv', index=False, float_format='%.5f')
    metrics = ['spearman', 'spearman_ordinal'] + [f'p@{k}' for k in KS]
    methods = ['Random', '|Direct effect|', 'Circuit-tracer influence'] + list(groups)

    # ---------------- aggregate ranking metrics
    agg, seed_rows = [], []
    for m in methods:
        d = P[P.method == m]
        per_seed = d.groupby('seed')[metrics].mean()
        for sd, r in per_seed.iterrows():
            seed_rows.append({'method': m, 'seed': sd, **r.to_dict()})
        row = {'method': m, 'n_test_graphs': d.pid.nunique(), 'n_seeds': len(per_seed)}
        for k in metrics:
            row[k] = per_seed[k].mean()
            if len(per_seed) > 1:
                row[f'{k}_std_seeds'] = per_seed[k].std(ddof=1)
            pp = d.groupby('pid')[k].mean().values
            row[f'{k}_ci95_lo'], row[f'{k}_ci95_hi'] = boot_ci(pp)
        agg.append(row)
    A = pd.DataFrame(agg)
    A.to_csv(out / 'ranking_metrics.csv', index=False, float_format='%.5f')
    pd.DataFrame(seed_rows).to_csv(out / 'per_seed_results.csv', index=False, float_format='%.5f')

    # ---------------- per family
    fam_rows = []
    for m in methods:
        d = P[P.method == m]
        for f in FAMS:
            per_seed = d[d.family == f].groupby('seed')[metrics].mean()
            r = {'method': m, 'family': f, 'n_test_graphs': d[d.family == f].pid.nunique()}
            for k in ('spearman', 'p@10', 'p@50'):
                r[k] = per_seed[k].mean()
                r[f'{k}_std_seeds'] = per_seed[k].std(ddof=1) if len(per_seed) > 1 else np.nan
            fam_rows.append(r)
    F = pd.DataFrame(fam_rows)
    F.to_csv(out / 'per_family_metrics.csv', index=False, float_format='%.5f')

    # ---------------- statistics
    def pp(m, k):  # per-prompt metric, averaged over seeds, indexed by pid
        return P[P.method == m].groupby('pid')[k].mean()

    comps = [('Node MLP 256 (rank)', 'Circuit-tracer influence'), ('Node MLP 256 (rank)', '|Direct effect|'),
             ('Node MLP 512 (rank)', 'Circuit-tracer influence'), ('Node MLP 512 (rank)', 'Node MLP 256 (rank)'),
             ('Node MLP 256 (rank)', 'Node MLP 256 (regression)'), ('Circuit-tracer influence', '|Direct effect|'),
             ('Node MLP 256 (regression)', 'Circuit-tracer influence')]
    tests = []
    for a, b in comps:
        for k in ('spearman', 'p@10', 'p@50'):
            x, y = pp(a, k), pp(b, k)
            x, y = x.align(y, join='inner')
            dlt = (x - y).values
            w = stats.wilcoxon(x.values, y.values, zero_method='wilcox')
            lo, hi = boot_ci(dlt)
            per_seed_win = []
            if a in groups:
                for r in groups[a]:
                    sd = int(r.rsplit('seed', 1)[1])
                    xs = P[(P.method == a) & (P.seed == sd)].set_index('pid')[k]
                    per_seed_win.append(float((xs.loc[y.index].values > y.values).mean()))
            tests.append({'a': a, 'b': b, 'metric': k, 'n_prompts': len(dlt), 'mean_a': float(x.mean()),
                          'mean_b': float(y.mean()), 'mean_diff': float(dlt.mean()), 'median_diff': float(np.median(dlt)),
                          'boot95_lo': lo, 'boot95_hi': hi, 'wilcoxon_stat': float(w.statistic),
                          'wilcoxon_p': float(w.pvalue), 'frac_a_better': float((dlt > 0).mean()),
                          'frac_ties': float((dlt == 0).mean()), 'frac_a_better_per_seed': per_seed_win})
    (out / 'statistical_tests.json').write_text(json.dumps({
        'method': 'Paired over the 714 test prompts. Per-prompt metric of a trained model = mean over its 3 seeds '
                  '(metric averaging, not prediction ensembling). Bootstrap: 10,000 resamples of prompts, 95% '
                  'percentile CI of the mean difference. Wilcoxon signed-rank, two-sided, zero differences dropped.',
        'tests': tests}, indent=1))
    lines = ['# Paired statistical tests (714 test prompts)', '',
             'Per-prompt metric of a trained model = mean over 3 seeds (no prediction ensembling). '
             'Bootstrap: 10,000 prompt resamples, 95% CI of the mean difference. Wilcoxon: two-sided signed-rank.', '',
             '| A | B | metric | mean A | mean B | Δ (A−B) | 95% bootstrap CI | Wilcoxon p | A better on |',
             '|---|---|---|---|---|---|---|---|---|']
    for t in tests:
        lines.append(f"| {t['a']} | {t['b']} | {t['metric']} | {t['mean_a']:.3f} | {t['mean_b']:.3f} | "
                     f"{t['mean_diff']:+.3f} | [{t['boot95_lo']:+.3f}, {t['boot95_hi']:+.3f}] | {t['wilcoxon_p']:.1e} | "
                     f"{100 * t['frac_a_better']:.1f}% |")
    (out / 'statistical_tests.md').write_text('\n'.join(lines) + '\n')

    # ---------------- regression evaluation
    t_tr = B['target'][node_split == 'train']
    mu, sd = float(t_tr.mean()), float(t_tr.std())
    te = node_split == 'test'
    tr = node_split == 'train'
    t_te, a_te = B['target'][te].astype(np.float64), np.abs(B['delta'][te]).astype(np.float64)
    gid_te = np.repeat(np.arange(len(split)), np.diff(B['offset']))[te]
    gid_te = np.unique(gid_te, return_inverse=True)[1]

    def all_spaces(pred_t, name, seed, kind):
        """pred_t is a prediction of t = log1p(100|delta|). Returns rows for the three target spaces."""
        res = []
        pt = np.asarray(pred_t, dtype=np.float64)
        spaces = {
            'log target t=log(1+100|delta|)': (pt, t_te),
            'normalized target z=(t-mu_train)/sd_train': ((pt - mu) / sd, (t_te - mu) / sd),
            'raw |delta| (inverse of t, pred clipped at t>=0)': (np.expm1(np.clip(pt, 0, None)) / 100, a_te)}
        for sp, (p, y) in spaces.items():
            # mean over graphs of the per-graph R^2 (the convention of gnn/train.py graph_metrics)
            num = np.bincount(gid_te, (p - y) ** 2)
            ybar = np.bincount(gid_te, y) / np.bincount(gid_te)
            den = np.bincount(gid_te, (y - ybar[gid_te]) ** 2)
            res.append({'model': name, 'seed': seed, 'kind': kind, 'space': sp, **reg_metrics(p, y),
                        'r2_mean_per_graph': float(np.mean(1 - num / den))})
        return res

    reg_rows = []
    for g, rs in groups.items():
        for r in rs:
            sd_ = int(r.rsplit('seed', 1)[1])
            p_te = B[f'pred__{r}'][te]
            reg_rows += all_spaces(p_te, g, sd_, 'model output (uncalibrated)')
            iso = IsotonicRegression(out_of_bounds='clip').fit(B[f'pred__{r}'][tr].astype(np.float64), B['target'][tr].astype(np.float64))
            reg_rows += all_spaces(iso.predict(p_te.astype(np.float64)), g + ' + isotonic calib. (train)', sd_, 'calibrated on train')
    for name, raw in (('|Direct effect|', np.abs(B['direct'])), ('Circuit-tracer influence', B['influence'])):
        raw = raw.astype(np.float64)
        iso = IsotonicRegression(out_of_bounds='clip').fit(raw[tr], B['target'][tr].astype(np.float64))
        reg_rows += all_spaces(iso.predict(raw[te]), name + ' + isotonic calib. (train)', -1, 'calibrated on train')
        lx = np.log10(np.clip(raw.astype(np.float64), 1e-8, None))   # float64: float32 polyfit is ill-conditioned
        coef = np.linalg.lstsq(np.c_[np.ones(tr.sum()), lx[tr]], B['target'][tr].astype(np.float64), rcond=None)[0]
        reg_rows += all_spaces(coef[0] + coef[1] * lx[te], name + ' + linear calib. on log10 (train)', -1,
                               'calibrated on train')
    reg_rows += all_spaces(np.full(te.sum(), mu), 'Constant (train mean of t)', -1, 'reference')
    R = pd.DataFrame(reg_rows)
    # attach ranking metrics (Spearman / P@10 / P@50) of the underlying scores
    rank_lookup = A.set_index('method')
    RA = R.groupby(['model', 'kind', 'space'])[['r2', 'mae', 'rmse', 'r2_mean_per_graph']].agg(['mean', 'std']).reset_index()
    RA.columns = [' '.join(c).strip().replace(' mean', '') .replace(' std', '_std_seeds') for c in RA.columns]
    for k in ('spearman', 'p@10', 'p@50'):
        RA[k] = [rank_lookup.loc[m.split(' + ')[0], k] if m.split(' + ')[0] in rank_lookup.index else np.nan
                 for m in RA.model]
    RA['n_test_nodes'] = int(te.sum())
    RA.to_csv(out / 'regression_metrics.csv', index=False, float_format='%.5f')
    R.to_csv(out / 'regression_metrics_per_seed.csv', index=False, float_format='%.5f')

    # ---------------- training curves
    curves = []
    for js in sorted(args.runs.glob('mlp_*.json')):
        j = json.loads(js.read_text())
        for h in j['history']:
            curves.append({'run': js.stem, **{k: v for k, v in h.items()}})
    C = pd.DataFrame(curves)
    C.to_csv(out / 'training_curves.csv', index=False, float_format='%.5f')

    figures(out, A, P, F, B, groups, te, C, mu)
    print(A[['method', 'spearman', 'p@10', 'p@50']].to_string())


# ----------------------------------------------------------------------------------------------- figures
def style():
    import matplotlib as mpl
    mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titleweight': 'bold', 'axes.titlesize': 10,
                         'axes.titlelocation': 'left', 'legend.frameon': False, 'figure.dpi': 110,
                         'savefig.bbox': 'tight', 'svg.fonttype': 'none'})


def save(fig, out, name):
    fig.savefig(out / 'figures' / f'{name}.png', dpi=300)
    fig.savefig(out / 'figures' / f'{name}.svg')


def figures(out, A, P, F, B, groups, te, C, mu):
    import matplotlib.pyplot as plt
    style()
    main4 = ['Random', '|Direct effect|', 'Circuit-tracer influence', 'Node MLP 256 (rank)']
    Ai = A.set_index('method')
    # Figure 1
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    mets = [('spearman', 'Spearman ρ'), ('p@10', 'Precision@10'), ('p@50', 'Precision@50')]
    fig1_labels = {
        'Random': 'Random',
        '|Direct effect|': '|Direct Effect|',
        'Circuit-tracer influence': 'Circuit-Tracer Influence',
        'Node MLP 256 (rank)': 'Node MLP 256 (λ = 0.9)',
    }
    w = 0.2
    for i, m in enumerate(main4):
        vals = [Ai.loc[m, k] for k, _ in mets]
        if m in ('Random', 'Node MLP 256 (rank)'):
            err = [Ai.loc[m, f'{k}_std_seeds'] for k, _ in mets]
            yerr = np.array([err, err])
        else:
            yerr = np.array([[Ai.loc[m, k] - Ai.loc[m, f'{k}_ci95_lo'] for k, _ in mets],
                             [Ai.loc[m, f'{k}_ci95_hi'] - Ai.loc[m, k] for k, _ in mets]])
        x = np.arange(3) + (i - 1.5) * w
        ax.bar(x, vals, w, color=COL[m], label=fig1_labels[m], yerr=yerr, capsize=2, error_kw={'lw': 0.8})
        for xi, v in zip(x, vals):
            ax.text(xi, max(v, 0) + 0.015, f'{v:.3f}', ha='center', va='bottom', fontsize=6.5)
    ax.set_xticks(np.arange(3), [l for _, l in mets]); ax.set_ylim(-0.02, 0.78); ax.axhline(0, color='k', lw=0.5)
    ax.set_ylabel('Mean Over 714 Test Prompts')
    ax.set_title('Learned Node MLP vs. Linear Attribution: Ranking Knockout Effects')
    ax.legend(ncol=4, fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, -0.1))
    fig.text(0.0, -0.1, 'Error bars: MLP = std over 3 seeds; random = std over 10 seeds; attribution = 95% bootstrap CI over prompts.',
             fontsize=6.5, color='#555')
    save(fig, out, 'fig1_main_ranking'); plt.close(fig)
    # Figure 2
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    fig2_methods = ['|Direct effect|', 'Circuit-tracer influence', 'Node MLP 256 (rank)', 'Node MLP 512 (rank)']
    fig2_labels = {
        '|Direct effect|': '|Direct Effect|',
        'Circuit-tracer influence': 'Circuit-Tracer Influence',
        'Node MLP 256 (rank)': 'Node MLP 256 (λ = 0.9)',
        'Node MLP 512 (rank)': 'Node MLP 512 (λ = 0.9)',
    }
    ax.yaxis.grid(True, linestyle='--', alpha=0.3, color='#888')
    ax.set_axisbelow(True)
    for m in fig2_methods:
        ys = [Ai.loc[m, f'p@{k}'] for k in KS]
        ls = '--' if '512' in m else '-'
        lw = 1.8 if '512' in m else 2.2
        ax.plot(KS, ys, marker='o', ms=4.5, lw=lw, color=COL[m], ls=ls, label=fig2_labels[m])
        if 'p@10_std_seeds' in Ai.columns and not np.isnan(Ai.loc[m].get('p@10_std_seeds', np.nan)):
            sdv = np.array([Ai.loc[m, f'p@{k}_std_seeds'] for k in KS])
            ax.fill_between(KS, np.array(ys) - sdv, np.array(ys) + sdv, color=COL[m], alpha=0.18, lw=0)
    ax.set_xscale('log')
    ax.set_xticks(KS, [str(k) for k in KS])
    ax.minorticks_off()
    ax.set_xlabel('Top-k Feature Nodes (of ~1,000)')
    ax.set_ylabel('Precision@k')
    ax.set_ylim(0.0, 0.85)
    ax.set_title('Precision@k on 714 Test Prompts')
    ax.legend(fontsize=8.0, loc='upper left')
    fig.text(0.0, -0.04, 'Shaded bands (barely visible): ±1 std over 3 seeds for Node MLP models.',
             fontsize=6.5, color='#555')
    save(fig, out, 'fig2_precision_at_k'); plt.close(fig)
    # Figure 3
    inf = P[P.method == 'Circuit-tracer influence'].set_index('pid')['spearman']
    mlp = P[P.method == 'Node MLP 256 (rank)'].groupby('pid')['spearman'].mean().loc[inf.index]
    fam = P[P.method == 'Circuit-tracer influence'].set_index('pid')['family']
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    fcol = dict(zip(FAMS, ['#2a6f97', '#c8553d', '#e0a458', '#6a4c93', '#3a7d44']))
    for f in FAMS:
        k = fam == f
        ax.scatter(inf[k], mlp[k], s=7, alpha=0.6, color=fcol[f], label=f, lw=0)
    lo = min(inf.min(), mlp.min()) - 0.03

    win = float((mlp > inf).mean())
    hi = max(inf.max(), mlp.max()) + 0.03
    ax.plot([lo, hi], [lo, hi], color='k', lw=0.8, ls='--')
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel('Circuit-tracer influence: per-prompt Spearman'); ax.set_ylabel('Node MLP 256: per-prompt Spearman (3-seed mean)')
    ax.set_title(f'MLP beats influence on {100 * win:.1f}% of test prompts')
    ax.text(0.97, 0.03, f'mean Δρ = {float((mlp - inf).mean()):+.3f}\nn = {len(inf)} prompts', transform=ax.transAxes,
            ha='right', va='bottom', fontsize=7.5)
    ax.legend(fontsize=7, loc='upper left', markerscale=2)
    save(fig, out, 'fig3_per_prompt_improvement'); plt.close(fig)
    # Figure 4: predicted vs measured
    t_te, a_te = B['target'][te], np.abs(B['delta'][te])
    pick = {'Ranking-trained MLP 256 (λ=0.9)': groups['Node MLP 256 (rank)'][0],
            'Regression-trained MLP 256 (λ=0)': groups['Node MLP 256 (regression)'][0]}
    fig, axs = plt.subplots(2, 2, figsize=(7.6, 7.0))
    for j, (lab, r) in enumerate(pick.items()):
        p = B[f'pred__{r}'][te].astype(np.float64)
        ax = axs[0, j]
        lo_y = min(-1.0, float(np.floor(p.min())))
        ax.hexbin(t_te, p, gridsize=80, bins='log', cmap='viridis', mincnt=1, extent=(0, 6, lo_y, 6))
        ax.set_xlim(-0.1, 6); ax.set_ylim(lo_y, 6)
        ax.plot([0, 6], [0, 6], color='r', lw=0.9, ls='--')
        mt = reg_metrics(p, t_te)
        ax.set_title(f'{lab}\nlog-target space', fontsize=9)
        ax.set_xlabel('measured t = log(1 + 100·|Δ|)'); ax.set_ylabel('predicted t')
        ax.text(0.03, 0.97, f"R² = {mt['r2']:.3f}\nMAE = {mt['mae']:.3f}\nRMSE = {mt['rmse']:.3f}\nSpearman (per prompt) = "
                f"{P[(P.method == ('Node MLP 256 (rank)' if j == 0 else 'Node MLP 256 (regression)')) & (P.seed == int(r.rsplit('seed', 1)[1]))].spearman.mean():.3f}",
                transform=ax.transAxes, va='top', fontsize=7, bbox=dict(fc='white', ec='none', alpha=0.8))
        ax = axs[1, j]
        pr = np.expm1(np.clip(p, 0, None)) / 100
        x, y = np.clip(a_te, 1e-5, None), np.clip(pr, 1e-5, None)
        ax.hexbin(np.log10(x), np.log10(y), gridsize=80, bins='log', cmap='viridis', mincnt=1, extent=(-5, 0.5, -5, 0.5))
        ax.plot([-5, 0.5], [-5, 0.5], color='r', lw=0.9, ls='--')
        mr = reg_metrics(pr, a_te)
        ax.set_title('raw knockout-effect space (log axes)', fontsize=9)
        ax.set_xlabel('measured log10 |Δ| (clipped at 1e-5)'); ax.set_ylabel('predicted log10 |Δ| (inverse of t; t<0 → 1e-5)')
        ax.set_xlim(-5.1, 0.6); ax.set_ylim(-5.1, 0.6)
        ax.text(0.03, 0.97, f"R² (linear |Δ|) = {mr['r2']:.3f}\nMAE = {mr['mae']:.4f}\nRMSE = {mr['rmse']:.4f}",
                transform=ax.transAxes, va='top', fontsize=7, bbox=dict(fc='white', ec='none', alpha=0.8))
    fig.suptitle('Predicted vs. measured knockout effect, 714 test prompts (seed 0; all test feature nodes)',
                 fontweight='bold', fontsize=10, x=0.02, ha='left')
    fig.tight_layout()
    save(fig, out, 'fig4_regression_comparison'); plt.close(fig)
    # Figure 5: per family
    fig, axs = plt.subplots(1, 3, figsize=(11.8, 3.9), sharey=True)
    ms = ['|Direct effect|', 'Circuit-tracer influence', 'Node MLP 256 (rank)']
    fig5_labels = {
        '|Direct effect|': '|Direct Effect|',
        'Circuit-tracer influence': 'Circuit-Tracer Influence',
        'Node MLP 256 (rank)': 'Node MLP 256 (λ = 0.9)',
    }
    fam_labels = {'sva': 'SVA', 'ioi': 'IOI', 'facts': 'Facts', 'antonyms': 'Antonyms', 'multihop': 'Multi-Hop'}
    Fi = F.set_index(['method', 'family'])
    for ax_i, (ax, (k, lab)) in enumerate(zip(axs, [('spearman', 'Spearman ρ'), ('p@10', 'Precision@10'), ('p@50', 'Precision@50')])):
        ax.yaxis.grid(True, linestyle='--', alpha=0.25, color='#888')
        ax.set_axisbelow(True)
        for i, m in enumerate(ms):
            v = [Fi.loc[(m, f), k] for f in FAMS]
            e = [Fi.loc[(m, f), f'{k}_std_seeds'] for f in FAMS]
            has_err = not np.isnan(e).all()
            x = np.arange(len(FAMS)) + (i - 1) * 0.27
            ax.bar(x, v, 0.27, color=COL[m], label=fig5_labels[m], yerr=e if has_err else None, capsize=2,
                   error_kw={'lw': 0.8})
            for j, (xi, vi) in enumerate(zip(x, v)):
                top = vi + (e[j] if has_err and not np.isnan(e[j]) else 0.0)
                ax.text(xi, top + 0.015, f'{vi:.2f}', ha='center', va='bottom', fontsize=6.0)
        ax.set_xticks(np.arange(len(FAMS)),
                      [f'{fam_labels[f]}\n(n={int(Fi.loc[(ms[0], f), "n_test_graphs"])})' for f in FAMS], fontsize=7.8)
        ax.set_title(lab, pad=8)
        ax.set_ylim(0, 0.82)
        if ax_i == 0:
            ax.set_ylabel('Mean Over Test Prompts')
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, 0.04))
    fig.suptitle('Per-Family Test Results Across All Five Structured Prompt Families', fontweight='bold', fontsize=10.5, x=0.01, ha='left', y=0.99)
    fig.text(0.01, -0.05, 'Error bars: Node MLP 256 (λ = 0.9) = ±1 std over 3 seeds; attribution baselines are deterministic.',
             fontsize=7.0, color='#555')
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    save(fig, out, 'fig5_per_family'); plt.close(fig)
    # training curves
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.0))
    for run, d in C.groupby('run'):
        c = COL['Node MLP 256 (rank)'] if 'd256_rank' in run else COL['Node MLP 512 (rank)'] if 'd512' in run else COL['Node MLP 256 (regression)']
        axs[0].plot(d.epoch, d.loss, color=c, lw=0.9, alpha=0.8)
        axs[1].plot(d.epoch, d.val_spearman, color=c, lw=0.9, alpha=0.8)
        axs[1].plot(d.epoch, d.train_spearman, color=c, lw=0.7, alpha=0.6, ls=':')
        axs[2].plot(d.epoch, d.val_r2, color=c, lw=0.9, alpha=0.8)
    axs[0].set_title('training loss'); axs[1].set_title('Spearman (val solid, train probe dotted)')
    axs[2].set_title('val R² (mean per graph)'); axs[2].set_ylim(-1, 1)
    for ax in axs: ax.set_xlabel('epoch')
    from matplotlib.lines import Line2D
    axs[0].legend([Line2D([], [], color=COL[k]) for k in ('Node MLP 256 (rank)', 'Node MLP 512 (rank)', 'Node MLP 256 (regression)')],
                  ['MLP 256 rank', 'MLP 512 rank', 'MLP 256 regression'], fontsize=7)
    fig.tight_layout()
    save(fig, out, 'training_curves'); plt.close(fig)


if __name__ == '__main__':
    main()
