#!/usr/bin/env python3
"""Publication plots for the beyond-DirGINE study.

    python gnn/beyond/plots.py --runs runs/ --latency latency.json --records records.jsonl --groups groups.json --out figs/

``groups.json`` maps a display label to a list of run names (seeds), in plotting order, e.g.
{"DirGINE 256x4": ["f_dirgine_s0", "f_dirgine_s1"], "DirGATv2 + v2 feats": [...]}. Writes:

* accuracy.png      test Spearman, P@10, P@50 and FineWeb Spearman (mean +- std over seeds; dots = seeds)
* per_family.png    test Spearman per family
* curves.png        train-probe vs validation Spearman per epoch (seed 0 of each group)
* latency.png       median ms / prompt, GPU and CPU, log scale, against measured LLM attribution + knockout time
* scaling.png       scoring time vs prompt length (tokens): median per length, GPU and CPU, plus LLM knockouts
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

PAL = ['#257de0', '#f47230', '#00b894', '#9b59b6', '#e84393', '#fdcb6e', '#636e72', '#00cec9', '#d63031']
INK, MUTED, GRID, AXIS = '#1a1a1a', '#6b6b6b', '#e7e7e7', '#c2c2c2'
FAMS = ['sva', 'ioi', 'facts', 'antonyms', 'multihop']


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load(runs, names):
    out = []
    for n in names:
        f = runs / f'{n}.json'
        if f.exists():
            out.append(json.loads(f.read_text()))
    return out


def accuracy(groups, runs, out, baselines):
    metrics = [('test', 'spearman', 'Test Spearman'), ('test', 'p@10', 'Test P@10'), ('test', 'p@50', 'Test P@50'),
               ('test_ood', 'spearman', 'FineWeb (OOD) Spearman')]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
    labels = list(groups)
    for ax, (split, key, title) in zip(axes, metrics):
        for i, lab in enumerate(labels):
            vals = [r[split]['all'][key] for r in load(runs, groups[lab])]
            if not vals:
                continue
            ax.bar(i, np.mean(vals), color=PAL[i % len(PAL)], alpha=.85, width=.7,
                   yerr=np.std(vals) if len(vals) > 1 else None, capsize=3, ecolor=INK)
            ax.scatter([i] * len(vals), vals, color=INK, s=8, zorder=3)
            ax.text(i, np.mean(vals) + (np.std(vals) if len(vals) > 1 else 0) + .004, f'{np.mean(vals):.3f}',
                    ha='center', va='bottom', fontsize=7.5, color=INK)
        for bl, v in baselines.get((split, key), {}).items():
            ax.axhline(v, color=MUTED, ls='--', lw=1)
            ax.text(len(labels) - .5, v, bl, fontsize=7, color=MUTED, ha='right', va='bottom')
        allv = [r[split]['all'][key] for lab in labels for r in load(runs, groups[lab])]
        lo = min(allv + list(baselines.get((split, key), {}).values())) if allv else 0
        ax.set_ylim(max(0, lo - .05), max(allv) + .03 if allv else 1)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha='right', fontsize=8)
        ax.set_title(title, fontsize=11, color=INK)
        style(ax)
    fig.tight_layout()
    fig.savefig(out / 'accuracy.png', dpi=200)
    plt.close(fig)


def per_family(groups, runs, out):
    fig, ax = plt.subplots(figsize=(12, 4.4))
    labels = list(groups)
    w = .8 / len(labels)
    for i, lab in enumerate(labels):
        rs = load(runs, groups[lab])
        if not rs:
            continue
        m = [np.mean([r['test'][f]['spearman'] for r in rs]) for f in FAMS]
        sd = [np.std([r['test'][f]['spearman'] for r in rs]) if len(rs) > 1 else 0 for f in FAMS]
        x = np.arange(len(FAMS)) + (i - (len(labels) - 1) / 2) * w
        ax.bar(x, m, w, yerr=sd, capsize=2, color=PAL[i % len(PAL)], label=lab, alpha=.85, ecolor=INK)
    ax.set_xticks(range(len(FAMS)))
    ax.set_xticklabels(FAMS)
    ax.set_ylabel('Test Spearman', color=INK)
    ax.set_ylim(.5, None)
    ax.legend(fontsize=8, frameon=False, ncol=3)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / 'per_family.png', dpi=200)
    plt.close(fig)


def curves(groups, runs, out):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, lab in enumerate(groups):
        rs = load(runs, groups[lab][:1])
        if not rs:
            continue
        h = rs[0]['history']
        ep = [r['epoch'] + 1 for r in h]
        ax.plot(ep, [r['train_spearman'] for r in h], color=PAL[i % len(PAL)], lw=1.6, label=f'{lab} (train probe)')
        ax.plot(ep, [r['val_spearman'] for r in h], color=PAL[i % len(PAL)], lw=1.6, ls='--')
    ax.set_xlabel('epoch', color=INK)
    ax.set_ylabel('Spearman (solid: train probe, dashed: val)', color=INK)
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / 'curves.png', dpi=200)
    plt.close(fig)


def latency(lat, records, out):
    rec = {}
    for line in open(records):
        r = json.loads(line)
        rec[r['id']] = r
    g = lat['graphs']
    llm = [rec[x['pid']]['attr_sec'] * 1000 + rec[x['pid']]['ko_sec'] * 1000 for x in g if x['pid'] in rec]
    ko = [rec[x['pid']]['ko_sec'] * 1000 for x in g if x['pid'] in rec]
    labels = list(lat['models'])
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(labels))
    gm = [np.median(lat['models'][l].get('gpu_ms', [np.nan])) for l in labels]
    cm = [np.median(lat['models'][l]['cpu_ms']) for l in labels]
    ax.bar(x - .2, gm, .4, color=PAL[0], label=f"GPU ({lat['gpu']})")
    ax.bar(x + .2, cm, .4, color=PAL[1], label=f"CPU ({lat['cpu_threads']} threads)")
    for xi, v in zip(x - .2, gm):
        ax.text(xi, v * 1.1, f'{v:.1f}', ha='center', fontsize=7, color=INK)
    for xi, v in zip(x + .2, cm):
        ax.text(xi, v * 1.1, f'{v:.0f}', ha='center', fontsize=7, color=INK)
    ax.axhline(np.median(ko), color=PAL[2], ls='--', lw=1.2)
    ax.text(len(labels) - .5, np.median(ko) * 1.1, f'LLM knockouts of all nodes, H100: {np.median(ko):.0f} ms',
            ha='right', fontsize=8, color=PAL[2])
    ax.axhline(np.median(llm), color=PAL[3], ls=':', lw=1.2)
    ax.text(len(labels) - .5, np.median(llm) * 1.1, f'attribution + knockouts, H100: {np.median(llm):.0f} ms',
            ha='right', fontsize=8, color=PAL[3])
    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha='right', fontsize=8)
    ax.set_ylabel('median ms / prompt (score all feature nodes)', color=INK)
    ax.legend(fontsize=8, frameon=False, loc='upper left')
    style(ax)
    fig.tight_layout()
    fig.savefig(out / 'latency.png', dpi=200)
    plt.close(fig)
    # scaling with prompt length
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, dev, idx_key in ((axes[0], 'gpu_ms', 'gpu_idx'), (axes[1], 'cpu_ms', 'cpu_idx')):
        for i, l in enumerate(labels):
            if dev not in lat['models'][l]:
                continue
            toks = np.array([g[j]['n_tokens'] for j in lat[idx_key]])
            t = np.array(lat['models'][l][dev])
            us = np.unique(toks)
            med = [np.median(t[toks == u]) for u in us]
            ax.plot(us, med, marker='o', ms=3, color=PAL[i % len(PAL)], label=l, lw=1.4)
        toks_all = np.array([x['n_tokens'] for x in g if x['pid'] in rec])
        kov = np.array(ko)
        us = np.unique(toks_all)
        ax.plot(us, [np.median(kov[toks_all == u]) for u in us], color=INK, ls='--', lw=1.4,
                label='LLM knockouts (H100, batched)')
        ax.set_yscale('log')
        ax.set_xlabel('prompt length (tokens)', color=INK)
        ax.set_title('GPU (batch 1)' if dev == 'gpu_ms' else f"CPU ({lat['cpu_threads']} threads)", fontsize=11)
        style(ax)
    axes[0].set_ylabel('ms / prompt (median per length)', color=INK)
    axes[1].legend(fontsize=7, frameon=False, loc='upper left')
    fig.tight_layout()
    fig.savefig(out / 'scaling.png', dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, required=True)
    ap.add_argument('--groups', type=Path, required=True)
    ap.add_argument('--latency', type=Path)
    ap.add_argument('--records', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    groups = json.loads(args.groups.read_text())
    baselines = {('test', 'spearman'): {'influence 0.549': .549, 'DirGINE 256x4 (report) 0.674': .674},
                 ('test', 'p@10'): {'influence 0.360': .360}, ('test_ood', 'spearman'): {'influence 0.497': .497}}
    accuracy(groups, args.runs, args.out, baselines)
    per_family(groups, args.runs, args.out)
    curves(groups, args.runs, args.out)
    if args.latency and args.latency.exists():
        latency(json.loads(args.latency.read_text()), args.records, args.out)


if __name__ == '__main__':
    main()
