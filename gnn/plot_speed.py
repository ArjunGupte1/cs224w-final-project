#!/usr/bin/env python3
"""Plot controlled speed comparison: one-by-one knockouts vs batched knockouts vs GNN inference."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from milestone import NAVY, TEAL, ORANGE, GRAY, clean_axes, save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    r = json.loads(args.results.read_text())

    ko = r['knockouts']
    t_seq = float(np.mean([x['ko_seq_s'] for x in ko]))
    t_b128 = float(np.mean([x['ko_b128_s'] for x in ko]))
    t_b250 = float(np.mean([x['ko_b250_s'] for x in ko]))
    g32_gpu = r['gnn']['dirgine_d32_gpu']['mean_ms'] / 1e3
    g512_gpu = r['gnn']['dirgine_d512_gpu']['mean_ms'] / 1e3
    g32_cpu = r['gnn']['dirgine_d32_cpu']['mean_ms'] / 1e3
    g512_cpu = r['gnn']['dirgine_d512_cpu']['mean_ms'] / 1e3
    mlp512_gpu = r['gnn']['mlp_d512_gpu']['mean_ms'] / 1e3
    h100 = r['h100_test_summary']['ALL']

    md = [
        f"# Latency Benchmark: Knockouts vs. GNN Inference ({r['gpu']}, FP32)",
        '',
        f"Measured on the same 25 stratified test prompts (5 per family, length 3–27 tokens, 1,000 feature nodes/prompt) on `{r['gpu']}` in strict FP32.",
        '',
        '## Scoring step only (all 1,000 feature nodes per prompt)',
        '',
        '| Method | Device | Mean latency / prompt | Time for 1,000 prompts | Speedup vs. 1-by-1 | Speedup vs. batched (250) |',
        '|---|---|---:|---:|---:|---:|',
        f'| One-by-one knockouts (`bs=1`, 1,000 passes) | {r["gpu"]} | {t_seq:.2f} s | {t_seq*1000/3600:.1f} h | 1× | 0.04× |',
        f'| Batched knockouts (`bs=128`, 8 passes) | {r["gpu"]} | {t_b128:.2f} s | {t_b128*1000/60:.1f} min | {t_seq/t_b128:.1f}× | {t_b250/t_b128:.2f}× |',
        f'| Batched knockouts (`bs=250`, 4 passes) | {r["gpu"]} | {t_b250:.2f} s | {t_b250*1000/60:.1f} min | {t_seq/t_b250:.1f}× | 1× |',
        f'| Directed GINE (512×4, CPU) | 4-thread CPU | {g512_cpu*1e3:.1f} ms | {g512_cpu*1000/60:.1f} min | {t_seq/g512_cpu:,.0f}× | {t_b250/g512_cpu:.1f}× |',
        f'| Directed GINE (32×4, CPU) | 4-thread CPU | {g32_cpu*1e3:.2f} ms | {g32_cpu*1000:.1f} s | {t_seq/g32_cpu:,.0f}× | {t_b250/g32_cpu:,.0f}× |',
        f'| **Directed GINE (512×4, GPU)** | {r["gpu"]} | **{g512_gpu*1e3:.2f} ms** | **{g512_gpu*1000:.1f} s** | **{t_seq/g512_gpu:,.0f}×** | **{t_b250/g512_gpu:,.0f}×** |',
        f'| **Directed GINE (32×4, GPU)** | {r["gpu"]} | **{g32_gpu*1e3:.2f} ms** | **{g32_gpu*1000:.1f} s** | **{t_seq/g32_gpu:,.0f}×** | **{t_b250/g32_gpu:,.0f}×** |',
        f'| Node MLP (512×4, GPU) | {r["gpu"]} | {mlp512_gpu*1e3:.2f} ms | {mlp512_gpu*1000:.2f} s | {t_seq/mlp512_gpu:,.0f}× | {t_b250/mlp512_gpu:,.0f}× |',
        '',
        '## End-to-end per prompt (including attribution-graph extraction)',
        '',
        f'- On H100 (714 test prompts): attribution graph = **{h100["attr_mean"]:.2f} s**, batched knockouts (`bs=250`) = **{h100["ko_mean"]:.2f} s**.',
        f'- End-to-end H100 (`attr + batched KO`): **{h100["attr_mean"]+h100["ko_mean"]:.2f} s** vs. `attr + DirGINE-512`: **{h100["attr_mean"]+g512_gpu:.2f} s** (**{(h100["attr_mean"]+h100["ko_mean"])/(h100["attr_mean"]+g512_gpu):.2f}×**).',
        f'- End-to-end vs. naive 1-by-1 knockouts (`attr + seq KO` on V100, using H100 attr as lower bound): **≥{h100["attr_mean"]+t_seq:.1f} s** vs. **{h100["attr_mean"]+g512_gpu:.2f} s** (**~{(h100["attr_mean"]+t_seq)/(h100["attr_mean"]+g512_gpu):.0f}×**).',
    ]
    (args.out / 'SPEED.md').write_text('\n'.join(md) + '\n')

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': GRAY,
                         'text.color': NAVY, 'axes.labelcolor': NAVY, 'xtick.color': NAVY,
                         'ytick.color': NAVY, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))

    # Panel A: Scoring latency per prompt (log scale)
    labels = ['One-by-one\nknockouts\n(bs=1, GPU)', 'Batched\nknockouts\n(bs=250, GPU)',
              'DirGINE 512×4\n(CPU)', 'DirGINE 32×4\n(CPU)', 'DirGINE 512×4\n(GPU)', 'DirGINE 32×4\n(GPU)']
    vals_ms = [t_seq * 1e3, t_b250 * 1e3, g512_cpu * 1e3, g32_cpu * 1e3, g512_gpu * 1e3, g32_gpu * 1e3]
    colors = [ORANGE, '#d99b66', '#6b8fa3', '#6b8fa3', TEAL, TEAL]
    y = np.arange(len(labels))[::-1]
    axes[0].barh(y, vals_ms, color=colors, height=0.62, zorder=3)
    axes[0].set_xscale('log')
    axes[0].set_yticks(y, labels, fontsize=7.5)
    axes[0].set_xlim(0.8, 3e5)
    for yi, v in zip(y, vals_ms):
        txt = f'{v/1e3:.2f} s' if v >= 1000 else f'{v:.1f} ms' if v >= 10 else f'{v:.2f} ms'
        spd = f'  ({t_seq*1e3/v:,.0f}× faster)' if v < t_seq * 1e3 else ''
        axes[0].annotate(txt + spd, (v, yi), xytext=(4, 0), textcoords='offset points',
                         va='center', fontsize=7, color=NAVY, fontweight='bold' if v < 10 else 'normal')
    axes[0].set_xlabel('Time to score all 1,000 nodes of one prompt (ms, log scale)')
    axes[0].set_title(f'Scoring latency on {r["gpu"]} (FP32)', loc='left', fontweight='bold', fontsize=9)
    clean_axes(axes[0])

    # Panel B: Latency vs prompt length (shows LLM knockouts scale with T, GNN stays flat!)
    Ts = np.array([x['n_tokens'] for x in ko])
    b250_ms = np.array([x['ko_b250_s'] * 1e3 for x in ko])
    seq_ms = np.array([x['ko_seq_s'] * 1e3 for x in ko])
    g512_ms = np.array(r['gnn']['dirgine_d512_gpu']['per_prompt_ms'])
    g32_ms = np.array(r['gnn']['dirgine_d32_gpu']['per_prompt_ms'])
    order = np.argsort(Ts)
    axes[1].scatter(Ts, seq_ms, color=ORANGE, s=26, label='One-by-one knockouts (bs=1)', zorder=3)
    axes[1].scatter(Ts, b250_ms, color='#d99b66', marker='s', s=24, label='Batched knockouts (bs=250)', zorder=3)
    axes[1].scatter(Ts, g512_ms, color=TEAL, marker='^', s=28, label='DirGINE 512×4 (GPU)', zorder=3)
    axes[1].scatter(Ts, g32_ms, color=NAVY, marker='v', s=24, label='DirGINE 32×4 (GPU)', zorder=3)
    # linear trend on batched knockouts
    c = np.polyfit(Ts, b250_ms, 1)
    axes[1].plot(Ts[order], np.polyval(c, Ts[order]), color='#d99b66', ls='--', lw=1, alpha=0.8)
    axes[1].set_yscale('log')
    axes[1].set_ylim(0.8, 1.5e5)
    axes[1].set_xlabel('Prompt length (tokens)')
    axes[1].set_ylabel('Scoring time per prompt (ms, log scale)')
    axes[1].set_title('Scaling with prompt length (LLM grows, GNN stays flat)', loc='left', fontweight='bold', fontsize=9)
    axes[1].legend(frameon=False, fontsize=7, loc='center right')
    clean_axes(axes[1])

    fig.tight_layout()
    save(fig, args.out, 'speed_comparison')
    print('PLOT_DONE')


if __name__ == '__main__':
    main()
