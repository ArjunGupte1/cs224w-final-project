#!/usr/bin/env python3
"""Per-family charts for the Gemma-3-1B counterfactual-foil knockout dataset.

Input: the per-prompt ``.pt`` files written by ``scripts/gemma3/build_graphs_v2.py`` (one attribution graph
plus float32 knockout labels per prompt). For every task family this draws, in the style of
``scripts/milestone.py``:

  graph_<family>    attribution structure of one representative prompt, nodes coloured by measured knockout effect
  ranks_<family>    baseline rank vs knockout rank for that prompt (direct effect, influence)
  effects_<family>  its ten largest single-feature knockout effects

and across all prompts available per family:

  families_spearman   distribution of the per-prompt Spearman correlation between baselines and knockouts
  families_effects    distribution of knockout effect sizes (how concentrated the labels are)
  families.tex / measurements.json   the numbers behind the figures

The representative prompt of a family is the one whose Spearman(|knockout|, influence) is the family median,
so it is neither a best nor a worst case.

Protocol differences from scripts/milestone.py (documented in docs/GEMMA3_COUNTERFACTUAL_DATASET.md):
the margin is logit(answer) - logit(counterfactual foil), not answer minus baseline runner-up, and both
baselines are already attributed to that margin, so there are no separate "target" panels.

Usage:
  python scripts/family_charts.py --data path/to/data --out artifacts/gemma3-1b-counterfactual
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, Patch
import numpy as np
import torch

from ag_pruning.analysis import average_ranks
from milestone import NAVY, TEAL, ORANGE, GRAY, CMAP, clean_axes, save, tex

FAMILY_NAMES = {'sva': 'Subject-verb agreement', 'ioi': 'Indirect object identification',
                'facts': 'Single-hop facts', 'antonyms': 'Antonyms', 'multihop': 'Multi-hop geography',
                'fineweb': 'FineWeb (no foil)'}
ORDER = list(FAMILY_NAMES)


def spearman(x, y):
    """Spearman correlation with average ranks for ties (matches ag_pruning.analysis)."""
    rx, ry = np.asarray(average_ranks(list(x))), np.asarray(average_ranks(list(y)))
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else float('nan')


def topk_overlap(truth, score, k):
    k = min(k, len(truth))
    return len(set(np.argsort(-truth, kind='stable')[:k]) & set(np.argsort(-score, kind='stable')[:k])) / k


def load(path):
    """One prompt: arrays as numpy plus the per-prompt agreement statistics used in the figures."""
    d = torch.load(path, map_location='cpu', weights_only=False)
    e = {k: (v.numpy() if isinstance(v, torch.Tensor) else v) for k, v in d.items()}
    assert e['effect'].dtype == np.float32 and e['delta'].dtype == np.float32, 'labels must be float32'
    mag = np.abs(e['effect'])
    e['stats_fig'] = {
        'spearman_influence': spearman(mag, e['influence']),
        'spearman_direct': spearman(mag, np.abs(e['direct'])),
        'p10_influence': topk_overlap(mag, e['influence'], 10), 'p10_direct': topk_overlap(mag, np.abs(e['direct']), 10),
        'p50_influence': topk_overlap(mag, e['influence'], 50), 'p50_direct': topk_overlap(mag, np.abs(e['direct']), 50),
        'n_features': int(len(mag)), 'n_unique_effects': int(len(np.unique(e['effect']))),
        'margin': float(e['m']), 'top10_share': float(np.sort(mag)[-10:].sum() / mag.sum()),
        'frac_rel_lt_0.01': float((np.abs(e['delta']) < 0.01).mean()),
    }
    e['path'] = path
    return e


def label(e):
    r = e['record']
    foil = r['foil'].strip() or 'mean logit'
    return f"{r['answer'].strip()} vs {foil}"


def short(text, n=64):
    text = text.replace('\n', ' / ')
    return text if len(text) <= n else '...' + text[-(n - 3):]


def ranks_plot(e, fam, out):
    mag = np.abs(e['effect']); n = len(mag)
    y = np.asarray(average_ranks(list(mag))) / n
    panels = [('Direct effect / margin', np.abs(e['direct']), e['stats_fig']['spearman_direct'], NAVY),
              ('Influence / margin', e['influence'], e['stats_fig']['spearman_influence'], TEAL)]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.15))
    for ax, (name, values, rho, color) in zip(axes, panels):
        x = np.asarray(average_ranks(list(values))) / n
        ax.plot([0, 1], [0, 1], color=GRAY, lw=.8, ls='--')
        ax.scatter(x, y, c=color, s=9, alpha=.55, edgecolors='white', linewidth=.25, zorder=3)
        ax.set(xlim=(0, 1.03), ylim=(0, 1.03), xlabel='Baseline rank percentile', ylabel='Knockout rank percentile')
        ax.set_title(f'{name}\nSpearman = {rho:.3f}', loc='left', fontsize=9, fontweight='bold', color=NAVY)
        clean_axes(ax)
    fig.suptitle(f"{FAMILY_NAMES[fam]}: {label(e)}  |  {n} labeled features, {e['stats_fig']['n_unique_effects']} distinct effects",
                 x=.06, ha='left', fontweight='bold', color=NAVY, fontsize=9)
    fig.tight_layout(); save(fig, out, f'ranks_{fam}')


def effects_plot(e, fam, out, tokens):
    order = np.argsort(-np.abs(e['effect']), kind='stable')[:10][::-1]
    effects = e['effect'][order]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ax.barh(range(len(order)), effects, color=[ORANGE if v > 0 else TEAL for v in effects], height=.65, zorder=3)
    ax.axvline(0, color=NAVY, lw=.7)
    names = []
    for i in order:
        layer, pos, fid = (int(v) for v in e['features'][i])
        names.append(f"L{layer} / f{fid} / p{pos} {tokens[pos]!r}")
    ax.set_yticks(range(len(order)), names, fontsize=7)
    for y0, v in enumerate(effects):
        ax.annotate(f'{v:+.3f}', (v, y0), xytext=(4 if v >= 0 else -4, 0), textcoords='offset points',
                    ha='left' if v >= 0 else 'right', va='center', fontsize=7, color=NAVY)
    lo, hi = ax.get_xlim(); span = max(hi - lo, .1); ax.set_xlim(lo - .18 * span, hi + .18 * span)
    ax.set_xlabel(f"Margin drop after individual ablation (logits); clean margin {e['m']:.2f}")
    ax.set_title(f"{FAMILY_NAMES[fam]}: {label(e)} | largest measured effects", loc='left', color=NAVY, fontweight='bold', fontsize=9)
    clean_axes(ax); fig.tight_layout(); save(fig, out, f'effects_{fam}')


def graph_plot(e, fam, out, tokens):
    """Same display rule as milestone.graph_plot, read from the stored top-K incoming edges of each node."""
    nf, n_nodes, n_pos = len(e['effect']), int(e['n_nodes']), int(e['n_pos'])
    token_start, output = n_nodes - 1 - n_pos, n_nodes - 1
    row_of = {int(r): i for i, r in enumerate(e['edge_rows'])}

    def incoming(target):
        i = row_of[target]
        return {int(s): float(w) for s, w in zip(e['edge_src'][i], e['edge_w'][i]) if w != 0}

    top = [int(i) for i in np.argsort(-np.abs(e['effect']), kind='stable')[:16]]
    extras = [int(i) for i in np.argsort(-np.abs(e['logit_row'][:nf]), kind='stable') if int(i) not in top][:8]
    features = top + extras
    relevance = np.zeros(n_pos)
    for f in features:
        for s, w in incoming(f).items():
            if token_start <= s < token_start + n_pos: relevance[s - token_start] += abs(w)
    token_nodes = [token_start + int(i) for i in np.argsort(-relevance)[:6] if relevance[i] > 0]
    token_nodes.sort()
    nodes = set(features + token_nodes + [output])
    layers = sorted({int(e['features'][i][0]) for i in features}); ymap = {l: i + 1 for i, l in enumerate(layers)}
    groups = {}
    for i in features: groups.setdefault(int(e['features'][i][0]), []).append(i)
    pos = {}
    for layer, members in groups.items():
        members = sorted(members, key=lambda i: (int(e['features'][i][1]), i))
        for node, x in zip(members, np.linspace(.08, .92, len(members)) if len(members) > 1 else [.5]): pos[node] = (float(x), ymap[layer])
    for node, x in zip(token_nodes, np.linspace(.08, .92, len(token_nodes)) if len(token_nodes) > 1 else [.5]): pos[node] = (float(x), 0)
    pos[output] = (.5, len(layers) + 1)
    edges = []
    for target in features + [output]:
        inc = [(s, w) for s, w in incoming(target).items() if s in nodes and s != target]
        edges.extend((s, target, w) for s, w in sorted(inc, key=lambda x: -abs(x[1]))[:3])
    fig, ax = plt.subplots(figsize=(9, max(4.5, .52 * (len(layers) + 2))))
    vmax = float(np.abs(e['effect'][top]).max()) or 1.
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    edge_max = max([abs(w) for _, _, w in edges] or [1.])
    for s, t, w in edges:
        ax.add_patch(FancyArrowPatch(pos[s], pos[t], arrowstyle='-|>', mutation_scale=7, linewidth=.5 + 1.6 * abs(w) / edge_max,
                                     color=NAVY if w > 0 else ORANGE, alpha=.3, linestyle='-' if w > 0 else '--',
                                     connectionstyle='arc3,rad=.07', zorder=1, shrinkA=9, shrinkB=9))
    for node in features:
        layer, p, f = (int(v) for v in e['features'][node])
        ax.scatter(*pos[node], s=165, c=[CMAP(norm(float(e['effect'][node])))], edgecolors=NAVY, linewidth=.55, zorder=4)
        ax.annotate(f'L{layer}:f{f}\np{p}', pos[node], xytext=(0, 10), textcoords='offset points', ha='center', va='bottom', fontsize=6, color=NAVY)
    for node in token_nodes:
        ax.scatter(*pos[node], s=125, marker='s', c='#e3e8ee', edgecolors='white', zorder=4)
        p = node - token_start
        ax.annotate(f'p{p} {tokens[p]!r}', pos[node], xytext=(0, -14), textcoords='offset points', ha='center', fontsize=7, color=NAVY)
    ax.scatter(*pos[output], s=230, marker='D', c=NAVY, edgecolors='white', zorder=4)
    answer, foil = e['record']['answer'].strip(), e['record']['foil'].strip()
    ax.annotate(f'Margin: logit({answer}) - ' + (f'logit({foil})' if foil else 'mean logit'), pos[output], xytext=(0, 12), textcoords='offset points',
                ha='center', fontsize=9, color=NAVY, fontweight='bold')
    ax.set(xlim=(-.08, 1.08), ylim=(-.65, len(layers) + 1.8), xticks=[], yticks=[0] + list(ymap.values()) + [len(layers) + 1],
           yticklabels=['Input'] + [f'L{l}' for l in layers] + ['Output'])
    ax.spines[:].set_visible(False); ax.tick_params(left=False)
    ax.set_title(f"{FAMILY_NAMES[fam]} | \"{short(e['record']['prompt'])}\"", loc='left', fontweight='bold', color=NAVY, pad=17, fontsize=9)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), ax=ax, shrink=.5, pad=.02)
    bar.set_label('Individual knockout margin drop (logits)', fontsize=8)
    ax.legend(handles=[Patch(color=NAVY, label='Positive edge'), Patch(color=ORANGE, label='Negative edge (dashed)')],
              loc='lower left', bbox_to_anchor=(0, -.1), ncol=2, frameon=False, fontsize=7)
    fig.tight_layout(); save(fig, out, f'graph_{fam}')
    return {'features': len(features), 'edges': len(edges)}


def family_summaries(stats, out):
    fams = [f for f in ORDER if f in stats]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, key, name, color in [(axes[0], 'spearman_direct', 'Direct effect', NAVY), (axes[1], 'spearman_influence', 'Influence', TEAL)]:
        data = [[s[key] for s in stats[f]] for f in fams]
        parts = ax.violinplot(data, showextrema=False, widths=.8)
        for body in parts['bodies']: body.set(facecolor=color, alpha=.25, edgecolor='none')
        ax.boxplot(data, widths=.18, showfliers=False, medianprops={'color': ORANGE, 'lw': 1.4}, boxprops={'color': color},
                   whiskerprops={'color': color}, capprops={'color': color})
        for i, values in enumerate(data, 1):
            ax.annotate(f'{np.median(values):.2f}', (i + .14, np.median(values)), fontsize=7, color=NAVY, va='center')
        ax.set_xticks(range(1, len(fams) + 1), [f"{f}\n(n={len(stats[f])})" for f in fams], fontsize=7)
        ax.set_title(f'{name} vs knockout: per-prompt Spearman', loc='left', fontsize=9, fontweight='bold', color=NAVY)
        ax.set_ylim(0, 1); clean_axes(ax)
    axes[0].set_ylabel('Spearman(|knockout effect|, baseline)')
    fig.tight_layout(); save(fig, out, 'families_spearman')

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, key, name in [(axes[0], 'top10_share', 'Share of total |effect| in the 10 largest nodes'),
                          (axes[1], 'frac_rel_lt_0.01', 'Fraction of nodes with |effect| < 1% of the margin')]:
        data = [[s[key] for s in stats[f]] for f in fams]
        ax.boxplot(data, widths=.5, showfliers=False, medianprops={'color': ORANGE, 'lw': 1.4}, boxprops={'color': NAVY},
                   whiskerprops={'color': NAVY}, capprops={'color': NAVY})
        ax.set_xticks(range(1, len(fams) + 1), fams, fontsize=7)
        ax.set_title(name, loc='left', fontsize=9, fontweight='bold', color=NAVY); ax.set_ylim(0, 1); clean_axes(ax)
    fig.tight_layout(); save(fig, out, 'families_effects')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, nargs='+', required=True, help='directories of per-prompt .pt files')
    ap.add_argument('--out', type=Path, default=ROOT / 'artifacts/gemma3-1b-counterfactual')
    ap.add_argument('--tokenizer', default='google/gemma-3-1b-pt', help='only used to print token strings')
    ap.add_argument('--source', default='', help='where the data came from, recorded in measurements.json')
    args = ap.parse_args(); out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 10, 'axes.labelsize': 8, 'axes.edgecolor': GRAY,
                         'text.color': NAVY, 'axes.labelcolor': NAVY, 'xtick.color': NAVY, 'ytick.color': NAVY, 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'savefig.facecolor': 'white'})
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    files = {}
    for directory in args.data:
        for path in sorted(directory.glob('*.pt')): files.setdefault(path.stem, path)  # first directory wins
    stats, paths = {}, {}
    for stem, path in sorted(files.items()):
        e = load(path); fam = e['record']['family']
        stats.setdefault(fam, []).append(e['stats_fig']); paths.setdefault(fam, []).append(path)
    family_summaries(stats, out)
    rows = [r'Family & Prompts & Margin & $\rho$ direct & $\rho$ influence & P@10 dir. & P@10 infl. & Top-10 share \\', r'\midrule']
    report = {'source': args.source, 'families': {}}
    for fam in [f for f in ORDER if f in stats]:
        s = stats[fam]; med = lambda k: float(np.median([x[k] for x in s]))
        rows.append(f"{tex(FAMILY_NAMES[fam])} & {len(s)} & {med('margin'):.2f} & {med('spearman_direct'):.3f} & {med('spearman_influence'):.3f} & "
                    f"{med('p10_direct'):.2f} & {med('p10_influence'):.2f} & {med('top10_share'):.2f} \\\\")
        rho = np.array([x['spearman_influence'] for x in s])
        pick = int(np.argsort(rho, kind='stable')[(len(rho) - 1) // 2])  # the family-median prompt
        e = load(paths[fam][pick]); tokens = [tok.decode([int(t)]) for t in e['tokens']]
        ranks_plot(e, fam, out); effects_plot(e, fam, out, tokens); display = graph_plot(e, fam, out, tokens)
        r = e['record']
        report['families'][fam] = {
            'n_prompts': len(s), 'median': {k: med(k) for k in s[0]},
            'quartiles_spearman_influence': [float(q) for q in np.percentile(rho, [25, 50, 75])],
            'representative': {'id': r['id'], 'prompt': r['prompt'], 'answer': r['answer'], 'foil': r['foil'],
                               'counterfactual_prompt': r.get('counterfactual_prompt'), 'stats': e['stats_fig'], 'graph_display': display,
                               'sha256': hashlib.sha256(paths[fam][pick].read_bytes()).hexdigest()}}
    (out / 'families.tex').write_text('\\begin{tabular}{lrrrrrrr}\n\\toprule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
    (out / 'measurements.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({f: {'n': v['n_prompts'], 'rho_infl': round(v['median']['spearman_influence'], 3),
                          'rho_direct': round(v['median']['spearman_direct'], 3), 'rep': v['representative']['id']}
                      for f, v in report['families'].items()}, indent=1))


if __name__ == '__main__':
    main()
