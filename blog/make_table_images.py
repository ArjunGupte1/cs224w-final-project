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
    'Table 4. Real Joint Circuit-Pruning in Gemma-3-1B FP32 (714 Test Prompts — Logit MAE ↓ & Faithfulness AUC ↑)',
    ['Selector (714 Test Prompts)', 'k=10 MAE', 'k=25 MAE', 'k=50 MAE', 'k=100 MAE', 'k=200 MAE', 'Preserved (50/100/200)', 'AUC [0..200]'],
    [
        ['DirGATv2 (Inductive, 3-seed, ours)', '2.535', '1.993', '**1.566**', '**1.209**', '0.807', '**98.5 / 99.3 / 100%**', '**0.722**'],
        ['DirGINE (256×4, Inductive, 3-seed)', '2.485', '1.954', '1.581', '1.257', '0.833', '98.3 / 99.6 / 100%', '0.720'],
        ['DirGATv2 + 64-d ID (Transductive)', '2.537', '2.020', '1.635', '1.253', '**0.779**', '98.2 / 99.3 / 100%', '0.719'],
        ['Node MLP + 64-d ID (No edges)', '2.591', '2.038', '1.655', '1.242', '0.784', '97.5 / 98.6 / 99.7%', '0.717'],
        ['circuit-tracer Influence', '**2.147**', '**1.828**', '1.653', '1.423', '1.103', '98.0 / 99.4 / 100%', '0.698'],
        ['Single-Knockout Oracle', '2.469', '2.089', '1.769', '1.337', '0.875', '97.6 / 99.0 / 99.9%', '0.705'],
        ['|Direct effect|', '2.705', '2.560', '2.268', '1.998', '1.698', '97.1 / 98.2 / 98.2%', '0.598'],
        ['Random', '2.507', '2.488', '2.462', '2.413', '2.293', '91.8 / 92.7 / 94.2%', '0.533'],
    ],
    col_widths=[2.95, 0.85, 0.85, 0.85, 0.90, 0.90, 1.90, 1.05],
    highlight_rows=(0,),
    right_align_from=1,
)

render_table(
    'table4_speed',
    'Table 5. Wall-Clock Latency per Prompt (1,000 Nodes, FP32) — DirGATv2, Feature Prep & End-to-End',
    ['Scoring Method', 'Device', 'Time / prompt', '1,000 prompts', 'vs. 1-by-1', 'vs. Batched'],
    [
        ['One-by-one knockouts (bs=1, 1,000 passes)', 'V100-32GB', '43.83 s', '12.2 hours', '1×', '0.04×'],
        ['End-to-end: attr (1.30s) + batched KO (0.84s)', 'H100-80GB', '2.15 s', '35.8 min', '20×', '0.76× (e2e)'],
        ['Batched knockouts only (bs=250, 4 passes)', 'V100-32GB', '1.64 s', '27.3 min', '27×', '1×'],
        ['End-to-end: attr (1.30s) + feat + DirGATv2', 'H100+CPU+A100', '**1.33 s**', '**22.2 min**', '**~33×**', '**1.61× (e2e)**'],
        ['Feature calc (20.4 ms) + DirGATv2 (256×4)', 'CPU + A100', '**27.2 ms**', '**27.2 s**', '**1,608×**', '**60×**'],
        ['Feature calc (2.9 ms) + DirGINE (512×4)', 'CPU + V100', '**8.64 ms**', '**8.6 s**', '**5,073×**', '**190×**'],
        ['DirGATv2 (256×4, inductive, forward only)', 'A100-80GB', '**6.81 ms**', '**6.8 s**', '**6,436×**', '**240×**'],
        ['DirGINE (512×4, inductive, forward only)', 'A100-80GB', '3.53 ms', '3.5 s', '12,416×', '463×'],
    ],
    col_widths=[3.25, 1.35, 1.25, 1.25, 1.05, 1.15],
    highlight_rows=(3, 4, 6),
    right_align_from=2,
)
render_table(
    'table5_beyond',
    'Table 3. Inductive Architecture & Feature Progression vs. Transductive Feature-ID Control (714 Test + 500 FineWeb)',
    ['Model Variant', 'Mode', 'Test Spearman', 'P@10', 'FineWeb OOD', 'Joint Pruning / Transfer'],
    [
        ['DirGINE (512 × 4) + Base (17-d)', 'Inductive', '0.677 ± 0.000', '0.626', '0.571', '1.581 / 1.257 MAE (256×4)'],
        ['DirGINE (512 × 4) + JumpReLU cliffs', 'Inductive', '0.680 ± 0.000', '0.631', '0.576', '0-shot 12B: +0.417 vs −0.001'],
        ['GraphGPS (DirGINE + global attn)', 'Inductive', '0.675', '0.630', '0.581', 'Yes (3× training cost)'],
        ['DirGATv2 (256 × 4) + Topological (3-seed)', 'Inductive', '**0.682 ± 0.001**', '**0.647**', '**0.586**', '**1.566 / 1.209 MAE (#1!)**'],
        ['DirGATv2 (256 × 4) + Topological + Cliffs', 'Inductive', '**0.682**', '**0.652**', '**0.586**', '**ID-free / 0-shot ready**'],
        ['8-Model Inductive GNN Ensemble', 'Inductive', '**0.696**', '**0.661**', '**0.597**', '**Best OOD inductive**'],
        ['Neg. Control: DirGATv2 + 64-d Feature-ID', 'Transductive', '0.719 ± 0.001', '0.642', '0.549 (−0.037)', '1.635 / 1.253 (worse; no 4B/12B)'],
    ],
    col_widths=[3.25, 1.15, 1.45, 0.80, 1.35, 2.35],
    highlight_rows=(3, 4, 5),
    right_align_from=2,
)

print('TABLES_DONE')
