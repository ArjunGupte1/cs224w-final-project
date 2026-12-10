#!/usr/bin/env python3
"""RQ1 loss-weight (lambda) sweep for Node MLP 256: metrics table + Figure 6.

lambda = 0 and 0.9 reuse the RQ1 runs (mlp_d256_reg_seed*, mlp_d256_rank_seed*, predictions in the RQ1 bundle);
lambda in {0.1, 0.25, 0.5, 0.75, 1.0} are the runs mlp_d256_lam{lam}_seed* (predictions in the sweep bundle).
Metric conventions are those of gnn/rq1/analyze.py (tie-averaged Spearman, stable-sort P@k, mean over the 714 test
prompts; R^2 of the raw model output in log-target space t = log(1 + 100|delta|), pooled over all test feature nodes
and mean of per-graph R^2), then mean +- std (ddof=1) over seeds 0, 1, 2.

    uv run --with numpy,scipy,pandas,scikit-learn,matplotlib python gnn/rq1/lambda_sweep.py \
        --rq1-bundle artifacts/rq1/local_only/bundle.npz --sweep-bundle artifacts/rq1/local_only/lambda_bundle.npz \
        --out artifacts/rq1
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import COL, graph_rank_metrics, style  # noqa: E402

LAMS = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
SEEDS = (0, 1, 2)


def run_name(lam, seed):
    if lam == 0.0:
        return f'mlp_d256_reg_seed{seed}'
    if lam == 0.9:
        return f'mlp_d256_rank_seed{seed}'
    return f'mlp_d256_lam{lam:g}_seed{seed}'


def load(path):
    Z = np.load(path, allow_pickle=False)
    return {k: Z[k] for k in Z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rq1-bundle', type=Path, required=True)
    ap.add_argument('--sweep-bundle', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    B, S = load(args.rq1_bundle), load(args.sweep_bundle)
    for k in ('offset', 'pid', 'split'):   # same graphs, same order, same split
        assert np.array_equal(B[k], S[k]), k
    assert np.array_equal(B['target'], S['target'])
    split = B['split']
    test_idx = np.where(split == 'test')[0]
    node_split = np.repeat(split, np.diff(B['offset']))
    te = node_split == 'test'
    gid = np.unique(np.repeat(np.arange(len(split)), np.diff(B['offset']))[te], return_inverse=True)[1]
    t_te = B['target'][te].astype(np.float64)
    absd = np.abs(B['delta'])
    print('test graphs', len(test_idx), 'test nodes', int(te.sum()))

    def rank_metrics(score):
        rows = [graph_rank_metrics(score[B['offset'][g]:B['offset'][g + 1]], absd[B['offset'][g]:B['offset'][g + 1]])
                for g in test_idx]
        return {k: float(np.mean([r[k] for r in rows])) for k in ('spearman', 'p@10', 'p@50')}

    def r2s(p):
        p = p.astype(np.float64)
        pooled = 1 - ((p - t_te) ** 2).sum() / ((t_te - t_te.mean()) ** 2).sum()
        num = np.bincount(gid, (p - t_te) ** 2)
        ybar = np.bincount(gid, t_te) / np.bincount(gid)
        den = np.bincount(gid, (t_te - ybar[gid]) ** 2)
        return {'r2_pooled': float(pooled), 'r2_per_graph': float(np.mean(1 - num / den))}

    seed_rows = []
    for lam in LAMS:
        for sd in SEEDS:
            r = run_name(lam, sd)
            src = B if f'pred__{r}' in B else S
            score = src[f'pred__{r}']
            seed_rows.append({'lam': lam, 'seed': sd, 'run': r, **rank_metrics(score), **r2s(score[te])})
            print(seed_rows[-1], flush=True)
    D = pd.DataFrame(seed_rows)
    out = args.out / 'lambda_sweep'
    out.mkdir(parents=True, exist_ok=True)
    D.to_csv(out / 'lambda_sweep_per_seed.csv', index=False, float_format='%.5f')
    mets = ['spearman', 'p@10', 'p@50', 'r2_pooled', 'r2_per_graph']
    G = D.groupby('lam')[mets].agg(['mean', 'std'])
    G.columns = [f'{m}_{s}' for m, s in G.columns]
    G.insert(0, 'n_seeds', D.groupby('lam').size())
    G.insert(0, 'selection', ['val R^2' if l == 0 else 'val Spearman' for l in G.index])
    G = G.reset_index()
    G.to_csv(out / 'lambda_sweep_metrics.csv', index=False, float_format='%.5f')
    print(G.to_string())

    # baselines (deterministic), same conventions
    base = {'Circuit-Tracer Influence': rank_metrics(B['influence']), '|Direct Effect|': rank_metrics(np.abs(B['direct']))}
    from sklearn.isotonic import IsotonicRegression
    tr = node_split == 'train'
    iso = IsotonicRegression(out_of_bounds='clip').fit(B['influence'][tr].astype(np.float64), B['target'][tr].astype(np.float64))
    base_r2 = r2s(iso.predict(B['influence'][te].astype(np.float64)))
    print('baselines', base, 'influence+isotonic R2', base_r2)
    figure(G, base, base_r2, args.out)


def figure(G, base, base_r2, out):
    import matplotlib.pyplot as plt
    style()
    x = G.lam.values
    c_mlp = COL['Node MLP 256 (rank)']
    bcol = {'Circuit-Tracer Influence': COL['Circuit-tracer influence'], '|Direct Effect|': COL['|Direct effect|']}
    fig, axs = plt.subplots(1, 4, figsize=(13.2, 3.6))
    panels = [('spearman', 'Spearman ρ', (0.38, 0.70)), ('p@10', 'Precision@10', (0.30, 0.65)),
              ('p@50', 'Precision@50', (0.38, 0.64))]
    for ax, (k, title, ylim) in zip(axs, panels):
        for name, v in base.items():
            ax.axhline(v[k], color=bcol[name], ls=':', lw=1.6, label=name)
        ax.errorbar(x, G[f'{k}_mean'], yerr=G[f'{k}_std'], color=c_mlp, marker='o', ms=4.5, lw=1.8, capsize=3,
                    label='Node MLP 256 (Mean ± 1 Std)')
        ax.set_title(title)
        ax.set_ylim(*ylim)
    # R^2 panel
    ax = axs[3]
    lo, hi = -0.45, 0.75
    ax.axhline(base_r2['r2_pooled'], color=bcol['Circuit-Tracer Influence'], ls=':', lw=1.6,
               label='Calibrated Influence (Pooled)')
    ax.axhline(base_r2['r2_per_graph'], color=bcol['Circuit-Tracer Influence'], ls=(0, (1, 3)), lw=1.2,
               label='Calibrated Influence (Per-Graph)')
    ax.axhline(0, color='#444', lw=0.6)
    for k, mk, ls, lab in (('r2_pooled', 'o', '-', 'Node MLP 256, Pooled R²'),
                           ('r2_per_graph', 's', '--', 'Node MLP 256, Mean Per-Graph R²')):
        m, s = G[f'{k}_mean'].values, G[f'{k}_std'].values
        ok = m - s > lo
        ax.errorbar(x[ok], m[ok], yerr=s[ok], color=c_mlp, marker=mk, ms=4.5, lw=1.8, ls=ls, capsize=3,
                    label=lab, mfc=c_mlp if mk == 'o' else 'white')
        if ok.all():
            continue
        # connect into the off-scale point with a segment to the bottom edge and annotate the true value
        i_prev = np.where(ok)[0][-1]
        dx = -0.012 if mk == 'o' else 0.012   # keep the two off-scale markers side by side
        for i in np.where(~ok)[0]:
            ax.plot([x[i_prev], x[i] + dx], [m[i_prev], lo + 0.02], color=c_mlp, lw=1.8, ls=ls, clip_on=False)
            ax.plot(x[i] + dx, lo + 0.02, marker='v', color=c_mlp, ms=6, mfc=c_mlp if mk == 'o' else 'white', clip_on=False)
    off = [i for i in range(len(x))
           if G.r2_pooled_mean[i] - G.r2_pooled_std[i] <= lo or G.r2_per_graph_mean[i] - G.r2_per_graph_std[i] <= lo]
    for n, i in enumerate(off):
        f1 = lambda v: f'{v:.1f}'.replace('-', '−')
        txt = (f'λ = {x[i]:g}: Off Scale\nPooled R² = {f1(G.r2_pooled_mean[i])} ± {f1(G.r2_pooled_std[i])}\n'
               f'Per-Graph R² = {f1(G.r2_per_graph_mean[i])} ± {f1(G.r2_per_graph_std[i])}')
        ax.annotate(txt, xy=(x[i] - 0.015, lo + 0.03), xytext=(0.36, -0.22 + 0.2 * n), ha='center', va='center',
                    fontsize=7, color='#333', bbox=dict(fc='white', ec='#bbb', lw=0.6, boxstyle='round,pad=0.35'),
                    arrowprops=dict(arrowstyle='->', color='#666', lw=0.8, shrinkA=2, shrinkB=3,
                                    connectionstyle='arc3,rad=0.25'))
    ax.set_ylim(lo, hi)
    ax.set_title('Log-Target R²')
    for ax in axs:
        ax.set_xlabel('Ranking-Loss Weight (λ)')
        ax.set_xticks(LAMS, ['0', '.1', '.25', '.5', '.75', '.9', '1'])
        ax.set_xlim(-0.05, 1.05)
        ax.yaxis.grid(True, linestyle='--', alpha=0.3, color='#888')
        ax.set_axisbelow(True)
    axs[0].set_ylabel('Mean Over 714 Test Prompts')
    h1, l1 = axs[0].get_legend_handles_labels()
    h4, l4 = axs[3].get_legend_handles_labels()
    order1 = [l1.index(n) for n in ('Node MLP 256 (Mean ± 1 Std)', 'Circuit-Tracer Influence', '|Direct Effect|')]
    leg1 = fig.legend([h1[i] for i in order1], [l1[i] for i in order1], ncol=3, fontsize=8, loc='upper left',
                      bbox_to_anchor=(0.01, 0.035))
    fig.add_artist(leg1)
    fig.legend(h4[2:] + h4[:2], l4[2:] + l4[:2], ncol=2, fontsize=8, loc='upper right', bbox_to_anchor=(0.995, 0.035))
    fig.suptitle('Loss-Weight Sweep for Node MLP 256 (3 Seeds)', fontweight='bold', fontsize=11, x=0.01, ha='left',
                 y=0.97)
    fig.text(0.01, -0.13,
             'Loss = (1 − λ)·MSE + λ·RankNet. 714 test prompts, 711,136 test feature nodes; error bars ±1 std over seeds 0–2. '
             'λ = 0 selected on val R², λ > 0 on val Spearman. R² of the raw model output in t = log(1 + 100·|Δ|); '
             'influence is isotonic-calibrated on train.',
             fontsize=7, color='#555')
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    (out / 'figures').mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'figures' / 'fig6_lambda_sweep.png', dpi=300)
    fig.savefig(out / 'figures' / 'fig6_lambda_sweep.svg')
    plt.close(fig)


if __name__ == '__main__':
    main()
