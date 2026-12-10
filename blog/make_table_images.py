#!/usr/bin/env python3
"""Render the 4 numeric tables of the CS224W Medium blog post as crisp, publication-grade PNGs
(since Medium's editor does not support native Markdown/HTML tables)."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAVY, TEAL, ORANGE, LIGHT, ALT, BORDER = '#233b53', '#248788', '#c9653e', '#e8f3f3', '#f7f9fb', '#d5dde4'
OUT = Path('/home/mridulag/cs224w-final-project/blog/figures')
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'savefig.facecolor': 'white'})


def render_table(stem, title, headers, rows, col_widths, highlight_rows=(), right_align_from=1):
    nrows = len(rows) + 1
    fig_w = sum(col_widths) * 1.05
    fig_h = 0.55 + nrows * 0.42
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis('off')
    ax.set_xlim(0, sum(col_widths))
    ax.set_ylim(0, nrows + 0.7)

    ax.text(0.05, nrows + 0.32, title, fontsize=10.5, fontweight='bold', color=NAVY, va='center')

    xs = [0.0]
    for w in col_widths:
        xs.append(xs[-1] + w)

    # Header row
    y_top = nrows - 1
    ax.add_patch(plt.Rectangle((0, y_top), xs[-1], 0.92, facecolor=NAVY, edgecolor='none'))
    for j, h in enumerate(headers):
        ha = 'right' if j >= right_align_from else 'left'
        x_txt = xs[j + 1] - 0.14 if ha == 'right' else xs[j] + 0.14
        ax.text(x_txt, y_top + 0.46, h, color='white', fontsize=8.5, fontweight='bold', ha=ha, va='center')

    # Data rows
    for i, row in enumerate(rows):
        y = y_top - 1 - i
        is_hi = i in highlight_rows
        bg = LIGHT if is_hi else (ALT if i % 2 == 1 else 'white')
        ax.add_patch(plt.Rectangle((0, y), xs[-1], 1.0, facecolor=bg, edgecolor='none'))
        ax.plot([0, xs[-1]], [y, y], color=BORDER, lw=0.6)
        for j, val in enumerate(row):
            ha = 'right' if j >= right_align_from else 'left'
            x_txt = xs[j + 1] - 0.14 if ha == 'right' else xs[j] + 0.14
            bold = is_hi or (val.startswith('**') and val.endswith('**'))
            txt = val.strip('*')
            col = TEAL if (is_hi and j == 0) else (NAVY if bold else '#2f3f4f')
            ax.text(x_txt, y + 0.5, txt, color=col, fontsize=8.3,
                    fontweight='bold' if bold else 'normal', ha=ha, va='center')

    ax.plot([0, xs[-1]], [0, 0], color=NAVY, lw=1.1)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / f'{stem}.png', dpi=240, bbox_inches='tight', facecolor='white')
    plt.close(fig)


render_table(
    'table1_dataset',
    'Table 1. Public Gemma-3-1B FP32 Knockout Dataset (5,252 Graphs, 4.74M+ Labels)',
    ['Prompt Family', 'Graphs', 'Example Prompt', 'Answer vs. Foil', 'Gap m', 'Infl. ρ'],
    [
        ['Subject-verb agreement', '1,500', '"The manager that the guards praised"', 'is vs. are', '4.65', '0.55'],
        ['Indirect object ID (IOI)', '1,500', '"When John and Mary went to..., John gave..."', 'Mary vs. John', '5.70', '0.49'],
        ['Single-hop facts', '1,000', '"The capital city of Syria is"', 'Damascus vs. Beirut', '5.47', '0.60'],
        ['Antonyms (3-shot)', '500', '"never -> always ... dangerous ->"', 'safe vs. less', '6.49', '0.58'],
        ['Multi-hop geography', '252', '"Louisville is in the state whose capital is"', 'Frankfort vs. Columbus', '3.06', '0.62'],
        ['FineWeb (OOD test only)', '500', 'Natural web prefix (10-24 tokens)', 'next token vs. mean', '27.13', '0.50'],
    ],
    col_widths=[2.3, 0.85, 3.65, 2.05, 0.8, 0.8],
    highlight_rows=(),
    right_align_from=4,
)

render_table(
    'table2_architectures',
    'Table 2. Test-Set Ranking Results Across Baselines & GNN Architectures (714 Test + 500 FineWeb OOD)',
    ['Model', 'Test Spearman', 'P@10', 'P@50', 'FineWeb OOD'],
    [
        ['Random', '-0.002', '0.007', '0.047', '-0.002'],
        ['|Direct effect| (attribution)', '0.411', '0.459', '0.418', '0.393'],
        ['Influence (circuit-tracer baseline)', '0.549', '0.360', '0.412', '0.497'],
        ['Node MLP (no edges, 512 × 4)', '0.655', '0.596', '0.591', '0.552'],
        ['Directed GINE (256 × 4)', '0.674', '0.613', '0.622', '0.568'],
        ['Directed GINE (512 × 4, ours)', '**0.677**', '**0.623**', '**0.626**', '0.569'],
        ['GraphSAGE (256 × 4)', '**0.678**', '—', '—', '0.568'],
        ['GATv2 (256 × 4)', '0.675', '—', '—', '**0.575**'],
        ['GCN (256 × 4)', '0.664', '—', '—', '0.562'],
    ],
    col_widths=[3.4, 1.35, 1.0, 1.0, 1.35],
    highlight_rows=(5,),
    right_align_from=1,
)

render_table(
    'table3_faithfulness',
    'Table 4. Real Joint Circuit-Pruning Exact Faithfulness in Gemma-3-1B FP32 (714 Test Prompts)',
    ['Method', 'k=0', 'k=10', 'k=20', 'k=50', 'k=100', 'k=200', 'k=500', 'AUC'],
    [
        ['True |knockout| (oracle)', '0.470', '0.507', '0.564', '0.645', '0.723', '0.813', '0.941', '**0.892**'],
        ['Directed GINE (ours, width 32)', '0.470', '0.495', '0.585', '**0.675**', '**0.730**', '**0.814**', '**0.919**', '**0.883**'],
        ['Node MLP (no edges, width 32)', '0.470', '0.482', '0.568', '0.649', '0.712', '0.807', '0.918', '0.879'],
        ['Influence (circuit-tracer)', '0.470', '**0.550**', '**0.596**', '0.651', '0.703', '0.767', '0.898', '0.865'],
        ['|Direct effect|', '0.470', '0.445', '0.467', '0.546', '0.598', '0.656', '0.799', '0.783'],
        ['Random', '0.470', '0.472', '0.475', '0.480', '0.492', '0.507', '0.606', '0.648'],
    ],
    col_widths=[2.9, 0.72, 0.72, 0.72, 0.72, 0.78, 0.78, 0.78, 0.82],
    highlight_rows=(1,),
    right_align_from=1,
)

render_table(
    'table4_speed',
    'Table 5. Wall-Clock Latency per Prompt (1,000 Nodes, FP32) — Including Feature & Graph Extraction',
    ['Scoring Method', 'Device', 'Time / prompt', '1,000 prompts', 'vs. 1-by-1', 'vs. Batched'],
    [
        ['One-by-one knockouts (bs=1, 1,000 passes)', 'V100-32GB', '43.83 s', '12.2 hours', '1×', '0.04×'],
        ['Batched knockouts (bs=250, 4 passes)', 'V100-32GB', '1.64 s', '27.3 min', '27×', '1×'],
        ['GINE (32 × 4, forward only)', '4-thread CPU', '8.58 ms', '8.6 s', '5,111×', '191×'],
        ['GINE (512 × 4, forward only)', 'V100-32GB', '**5.73 ms**', '**5.7 s**', '**7,649×**', '**286×**'],
        ['Feature calc (2.91 ms) + GINE (512 × 4)', 'CPU + V100', '**8.64 ms**', '**8.6 s**', '**5,073×**', '**190×**'],
        ['End-to-end: circuit-tracer (1.30s) + feat + GINE', 'H100-80GB', '**1.31 s**', '**21.8 min**', '**~34×**', '**1.64×**'],
    ],
    col_widths=[3.15, 1.25, 1.25, 1.3, 1.05, 1.05],
    highlight_rows=(4, 5),
    right_align_from=2,
)
render_table(
    'table5_beyond',
    'Table 3. Inductive Structural GNNs vs. Transductive Feature-ID Embeddings (714 Test + 500 FineWeb)',
    ['Model Variant', 'Mode', 'Test Spearman', 'P@10', 'FineWeb OOD', '0-Shot 4B/12B'],
    [
        ['DirGINE (512 × 4) + JumpReLU cliffs', 'Inductive', '0.680 ± 0.000', '0.631', '0.576', 'Yes (+0.42 on 12B)'],
        ['DirGATv2 (256 × 4) + v3 (v2 + cliffs)', 'Inductive', '0.682 ± 0.000', '0.650', '**0.586**', 'Yes (ID-free)'],
        ['GraphGPS (DirGINE + global attn)', 'Inductive', '0.675', '0.630', '0.581', 'Yes (3× cost)'],
        ['Node MLP (512) + 64-d Feature-ID', 'Transductive', '0.713 ± 0.000', '0.639', '0.542 (−0.04)', 'No (1B IDs)'],
        ['DirGATv2 + v2 + 64-d Feature-ID', 'Transductive', '**0.719 ± 0.001**', '0.642', '0.549 (−0.04)', 'No (1B IDs)'],
        ['Blend: 3 ID + 3 non-ID DirGATv2 (v3)', 'Hybrid (1B)', '**0.725**', '**0.666**', '**0.592**', 'Partial'],
    ],
    col_widths=[3.15, 1.35, 1.55, 0.90, 1.55, 1.95],
    highlight_rows=(1, 4, 5),
    right_align_from=2,
)

print('TABLES_DONE')
