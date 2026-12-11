#!/usr/bin/env python3
"""Generate three custom conceptual / summary figures for the CS224W Medium blog post in the project palette."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from milestone import NAVY, TEAL, ORANGE, GRAY, clean_axes, save

OUT = ROOT / 'blog' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.edgecolor': GRAY,
    'text.color': NAVY, 'axes.labelcolor': NAVY, 'xtick.color': NAVY,
    'ytick.color': NAVY, 'pdf.fonttype': 42, 'savefig.facecolor': 'white',
})


def make_fig1():
    """(a) Threshold nonlinearity intuition + (b) End-to-end pipeline."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 3.6), gridspec_kw={'width_ratios': [1.0, 1.45]})
    for ax in (ax1, ax2):
        ax.axis('off')

    # --- Panel (a): threshold example ---
    ax1.set_xlim(-0.2, 5.5); ax1.set_ylim(-0.45, 3.35); ax1.set_aspect('equal')
    ax1.text(0.0, 3.05, '(a) Why linear attribution can misrank nodes', fontweight='bold', fontsize=9.5, color=NAVY)

    # Nodes A1, A2, B
    for (x, y, lbl, fc, ec) in [(0.7, 2.15, '$A_1$', '#e9f0f5', NAVY),
                                (0.7, 0.95, '$A_2$', '#e9f0f5', NAVY),
                                (2.7, 1.50, '$B$', '#fcece6', ORANGE)]:
        ax1.add_patch(Circle((x, y), 0.36, facecolor=fc, edgecolor=ec, lw=1.6, zorder=3))
        ax1.text(x, y, lbl, ha='center', va='center', fontsize=10, fontweight='bold', color=NAVY, zorder=4)

    ax1.add_patch(FancyArrowPatch((1.08, 2.02), (2.32, 1.62), arrowstyle='-|>', mutation_scale=13,
                                  lw=2.6, color=NAVY, zorder=2))
    ax1.text(1.68, 2.04, 'edge = 0.9', ha='center', fontsize=8, fontweight='bold', color=NAVY)
    ax1.add_patch(FancyArrowPatch((1.08, 1.06), (2.32, 1.38), arrowstyle='-|>', mutation_scale=13,
                                  lw=1.3, color=TEAL, zorder=2))
    ax1.text(1.68, 0.92, 'edge = 0.3', ha='center', fontsize=8, fontweight='bold', color=TEAL)

    # Threshold callout box
    ax1.add_patch(FancyBboxPatch((3.3, 0.98), 1.95, 1.05, boxstyle='round,pad=0.08,rounding_size=0.12',
                                 facecolor='#f6f8fa', edgecolor=GRAY, lw=1.0))
    ax1.text(4.28, 1.72, 'Threshold = 1.0', ha='center', fontsize=8, fontweight='bold', color=NAVY)
    ax1.text(4.28, 1.40, 'Total input = 1.2', ha='center', fontsize=8, color=NAVY)
    ax1.text(4.28, 1.12, 'Status: ON', ha='center', fontsize=8, fontweight='bold', color=TEAL)

    # Takeaway banner
    ax1.add_patch(FancyBboxPatch((-0.05, -0.35), 5.45, 0.80, boxstyle='round,pad=0.06,rounding_size=0.1',
                                 facecolor='#fdf4f0', edgecolor=ORANGE, lw=1.0))
    ax1.text(2.67, 0.22, 'Linear attribution:  $A_1 \\gg A_2$  (3× larger edge)', ha='center', fontsize=7.6, color=NAVY)
    ax1.text(2.67, -0.12, 'True knockout: removing EITHER $A_1$ or $A_2$ kills $B$ (input < 1.0)!',
             ha='center', fontsize=7.6, fontweight='bold', color=ORANGE)

    # --- Panel (b): pipeline ---
    ax2.set_xlim(-0.2, 8.2); ax2.set_ylim(-0.3, 3.3)
    ax2.text(0.0, 3.05, '(b) Our approach: train a GNN once, replace 1,000 knockouts per prompt', fontweight='bold', fontsize=9.5, color=NAVY)

    def box(x, y, w, h, title, sub, fc, ec, lw=1.3, ls='-'):
        ax2.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08,rounding_size=0.12',
                                     facecolor=fc, edgecolor=ec, lw=lw, ls=ls, zorder=3))
        ax2.text(x + w/2, y + h*0.64, title, ha='center', va='center', fontsize=8.5, fontweight='bold', color=NAVY, zorder=4)
        ax2.text(x + w/2, y + h*0.28, sub, ha='center', va='center', fontsize=7.5, color='#455667', zorder=4)

    # Top test-time path
    box(0.0, 1.75, 1.55, 0.90, '1. Prompt', '"John & Mary..."', '#f4f6f8', NAVY)
    box(2.0, 1.75, 1.85, 0.90, '2. Attribution Graph', '~1,000 nodes (1.3s)', '#f4f6f8', NAVY)
    box(4.3, 1.75, 1.75, 0.90, '3. Directed GNN', '1 pass (~2–6 ms!)', '#e3f3f3', TEAL, lw=2.0)
    box(6.5, 1.75, 1.55, 0.90, '4. Top-k Circuit', 'Faithful subgraph', '#e3f3f3', TEAL, lw=1.6)

    for (x1, x2) in [(1.60, 1.94), (3.90, 4.24), (6.10, 6.44)]:
        ax2.add_patch(FancyArrowPatch((x1, 2.20), (x2, 2.20), arrowstyle='-|>', mutation_scale=12, lw=1.5, color=NAVY))

    # Bottom training-only box
    ax2.add_patch(FancyBboxPatch((1.85, -0.22), 4.35, 1.38, boxstyle='round,pad=0.08,rounding_size=0.14',
                                 facecolor='#fafafa', edgecolor=ORANGE, lw=1.1, ls='--', zorder=1))
    ax2.text(4.02, 0.99, 'Training time only (run once to build the dataset)', ha='center', fontsize=7.5,
             fontweight='bold', color=ORANGE)
    box(2.05, 0.02, 1.80, 0.80, 'Real Knockouts', '1,000 Gemma passes', '#fdf4f0', ORANGE)
    box(4.25, 0.02, 1.75, 0.80, r'Ground Truth $\Delta_v$', 'FP32 logit-gap drop', '#fdf4f0', ORANGE)

    ax2.add_patch(FancyArrowPatch((2.92, 1.70), (2.92, 0.88), arrowstyle='-|>', mutation_scale=11, lw=1.2, color=ORANGE, ls='--'))
    ax2.add_patch(FancyArrowPatch((3.90, 0.42), (4.20, 0.42), arrowstyle='-|>', mutation_scale=11, lw=1.2, color=ORANGE))
    ax2.add_patch(FancyArrowPatch((5.15, 0.88), (5.15, 1.70), arrowstyle='-|>', mutation_scale=11, lw=1.2, color=ORANGE, ls='--'))
    ax2.text(5.32, 1.46, 'supervises\nGNN', ha='left', va='center', fontsize=7.2, color=ORANGE, fontweight='bold')

    fig.tight_layout()
    save(fig, OUT, 'fig1_concept_pipeline')


def make_fig3():
    """Visual explanation of one Directed GINE layer for Graph ML novices."""
    fig, ax = plt.subplots(figsize=(11.0, 3.6))
    ax.axis('off')
    ax.set_xlim(-0.2, 11.2); ax.set_ylim(-0.3, 3.5)
    ax.text(0.0, 3.25, 'Inside one Directed GINE layer: how node v gathers upstream and downstream context',
            fontweight='bold', fontsize=10, color=NAVY)

    # Left: upstream neighbors -> v -> downstream neighbors
    # Upstream u1, u2
    for (x, y, lbl) in [(0.6, 2.35, '$u_1$'), (0.6, 0.75, '$u_2$')]:
        ax.add_patch(Circle((x, y), 0.34, facecolor='#e9f0f5', edgecolor=NAVY, lw=1.5, zorder=3))
        ax.text(x, y, lbl, ha='center', va='center', fontsize=9.5, fontweight='bold', color=NAVY, zorder=4)
    ax.text(0.6, 2.86, 'Upstream\n(feeds v)', ha='center', fontsize=7.5, color=NAVY, fontweight='bold')

    # Target v
    ax.add_patch(Circle((2.4, 1.55), 0.40, facecolor='#e3f3f3', edgecolor=TEAL, lw=2.2, zorder=3))
    ax.text(2.4, 1.55, '$v$', ha='center', va='center', fontsize=11, fontweight='bold', color=NAVY, zorder=4)
    ax.text(2.4, 2.15, 'Target node', ha='center', fontsize=7.5, color=TEAL, fontweight='bold')

    # Downstream w1, w2
    for (x, y, lbl) in [(4.2, 2.35, '$w_1$'), (4.2, 0.75, '$w_2$')]:
        ax.add_patch(Circle((x, y), 0.34, facecolor='#fdf4f0', edgecolor=ORANGE, lw=1.5, zorder=3))
        ax.text(x, y, lbl, ha='center', va='center', fontsize=9.5, fontweight='bold', color=NAVY, zorder=4)
    ax.text(4.2, 2.86, 'Downstream\n(fed by v → output)', ha='center', fontsize=7.5, color=ORANGE, fontweight='bold')

    # Edges
    for (y0, elbl, yoff) in [(2.22, '$e_{u_1 v}$', 0.22), (0.88, '$e_{u_2 v}$', -0.25)]:
        ax.add_patch(FancyArrowPatch((0.95, y0), (1.98, 1.55 + (0.12 if y0 > 1.5 else -0.12)),
                                     arrowstyle='-|>', mutation_scale=12, lw=1.6, color=NAVY))
        ax.text(1.45, (y0 + 1.55)/2 + yoff, elbl, ha='center', fontsize=8, color=NAVY)
    for (y1, elbl, yoff) in [(2.22, '$e_{v w_1}$', 0.22), (0.88, '$e_{v w_2}$', -0.25)]:
        ax.add_patch(FancyArrowPatch((2.82, 1.55 + (0.12 if y1 > 1.5 else -0.12)), (3.85, y1),
                                     arrowstyle='-|>', mutation_scale=12, lw=1.6, color=ORANGE))
        ax.text(3.35, (y1 + 1.55)/2 + yoff, elbl, ha='center', fontsize=8, color=ORANGE)

    # Right: three aggregation streams -> combine -> MLP + Residual + LayerNorm
    def pill(x, y, w, h, title, formula, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.07,rounding_size=0.12',
                                    facecolor=fc, edgecolor=ec, lw=1.3, zorder=3))
        ax.text(x + w/2, y + h*0.66, title, ha='center', va='center', fontsize=8, fontweight='bold', color=NAVY, zorder=4)
        ax.text(x + w/2, y + h*0.28, formula, ha='center', va='center', fontsize=7.5, color='#3a4a5a', zorder=4)

    pill(5.15, 2.30, 2.65, 0.72, '1. Upstream sum  (weight α)', r'$\sum_{u \to v} \mathrm{ReLU}(h_u + W_{\mathrm{in}} e_{uv})$', '#e9f0f5', NAVY)
    pill(5.15, 1.22, 2.65, 0.72, '2. Self state', r'$(1 + \epsilon)\, h_v$', '#f4f6f8', TEAL)
    pill(5.15, 0.14, 2.65, 0.72, '3. Downstream sum  (weight 1−α)', r'$\sum_{v \to w} \mathrm{ReLU}(h_w + W_{\mathrm{out}} e_{vw})$', '#fdf4f0', ORANGE)

    # Combine -> Update -> Output
    pill(8.45, 1.05, 2.45, 1.05, 'Update + Residual', r'$\mathrm{LayerNorm}(h_v + \mathrm{MLP}(\mathrm{sum}))$' + '\n' + r'Repeat $\times 4$ layers $\to$ score $s_v$', '#e3f3f3', TEAL)

    for y0 in (2.66, 1.58, 0.50):
        ax.add_patch(FancyArrowPatch((7.86, y0), (8.39, 1.58), arrowstyle='-|>', mutation_scale=11, lw=1.3, color=NAVY))

    ax.text(2.4, -0.08, 'Why both directions? Upstream reveals thresholds;\ndownstream reveals whether v reaches the output or has backups.',
            ha='center', fontsize=7.5, color='#455667', style='italic')

    fig.tight_layout()
    save(fig, OUT, 'fig4_architecture')


def make_fig5():
    """Summary of Sarthak's GPU scaling + architecture comparison (matched visual style)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 3.7), gridspec_kw={'width_ratios': [1.25, 1.0]})

    # Panel A: Architecture comparison at width 256 x 4 (test Spearman + FineWeb OOD)
    archs = ['GraphSAGE', 'GATv2', 'Directed GINE', 'GINE (undirected)', 'GINE (in only)',
             'GCN', 'GINE (out only)', 'Node MLP (no edges)', 'Influence (baseline)']
    id_sp = [0.678, 0.675, 0.674, 0.672, 0.665, 0.664, 0.656, 0.653, 0.549]
    ood_sp = [0.568, 0.575, 0.568, 0.574, 0.567, 0.562, 0.560, 0.552, 0.497]
    y = np.arange(len(archs))[::-1]

    for yi, a, v1, v2 in zip(y, archs, id_sp, ood_sp):
        c = TEAL if a in ('Directed GINE', 'GraphSAGE', 'GATv2') else ORANGE if a == 'Influence (baseline)' else NAVY
        ax1.plot([v2, v1], [yi, yi], color=GRAY, lw=1.4, zorder=1)
        ax1.scatter([v1], [yi], color=c, s=55, zorder=3, label='In-distribution (714 test)' if yi == y[0] else None)
        ax1.scatter([v2], [yi], facecolor='white', edgecolor=c, lw=1.8, s=55, zorder=3,
                    label='FineWeb OOD (500 prompts)' if yi == y[0] else None)
        ax1.annotate(f'{v1:.3f}', (v1, yi), xytext=(6, 0), textcoords='offset points', va='center', fontsize=7.2,
                     fontweight='bold' if v1 >= 0.674 else 'normal', color=NAVY)
        ax1.annotate(f'{v2:.3f}', (v2, yi), xytext=(-29, 0), textcoords='offset points', va='center', fontsize=6.8, color='#556575')

    ax1.axvline(0.549, color=ORANGE, ls=':', lw=0.9)
    ax1.axvline(0.653, color=NAVY, ls='--', lw=0.8, alpha=0.5)
    ax1.set_yticks(y, archs, fontsize=7.8)
    ax1.set_xlim(0.45, 0.715)
    ax1.set_xlabel('Mean per-prompt Spearman correlation')
    ax1.set_title('Architecture comparison (all GNNs/MLP at 256×4, 80 epochs)', loc='left', fontweight='bold', fontsize=9)
    ax1.legend(frameon=False, fontsize=7.5, loc='upper center', bbox_to_anchor=(0.48, -0.17), ncol=2)
    clean_axes(ax1)

    # Panel B: Scaling trajectory (width & epochs) for Directed GINE vs Node MLP
    stages = ['Influence\nbaseline', '32×4\n8 ep', '32×4\n30 ep', '256×4\n80 ep', '512×4\n80 ep']
    x = np.arange(len(stages))
    gnn_sp = [0.549, 0.630, 0.642, 0.674, 0.677]
    mlp_sp = [0.549, 0.616, 0.624, 0.653, 0.655]
    gnn_p10 = [0.360, 0.532, 0.567, 0.613, 0.623]
    mlp_p10 = [0.360, 0.521, 0.553, 0.595, 0.596]

    ax2.plot(x[1:], gnn_sp[1:], color=TEAL, marker='o', lw=2.0, ms=5, label='Directed GINE (Spearman)')
    ax2.plot(x[1:], mlp_sp[1:], color=NAVY, marker='s', lw=1.5, ls='-.', ms=4.5, label='Node MLP (Spearman)')
    ax2.plot(x[1:], gnn_p10[1:], color=TEAL, marker='^', lw=1.6, ls='--', ms=5, alpha=0.8, label='Directed GINE (P@10)')
    ax2.plot(x[1:], mlp_p10[1:], color=NAVY, marker='v', lw=1.2, ls=':', ms=4.5, alpha=0.8, label='Node MLP (P@10)')
    ax2.scatter([0], [0.549], color=ORANGE, marker='o', s=55, zorder=4)
    ax2.scatter([0], [0.360], color=ORANGE, marker='^', s=55, zorder=4)
    ax2.annotate('0.677', (4, 0.677), xytext=(0, 6), textcoords='offset points', ha='center', fontsize=7.5, fontweight='bold', color=TEAL)
    ax2.annotate('0.623', (4, 0.623), xytext=(0, -11), textcoords='offset points', ha='center', fontsize=7.5, fontweight='bold', color=TEAL)
    ax2.annotate('0.549', (0, 0.549), xytext=(4, 5), textcoords='offset points', fontsize=7, color=ORANGE, fontweight='bold')
    ax2.annotate('0.360', (0, 0.360), xytext=(4, 5), textcoords='offset points', fontsize=7, color=ORANGE, fontweight='bold')

    ax2.set_xticks(x, stages, fontsize=7.5)
    ax2.set_ylim(0.32, 0.72)
    ax2.set_ylabel('Test-set score (714 prompts)')
    ax2.set_title('Scaling width & epochs lifts both Spearman and P@10', loc='left', fontweight='bold', fontsize=9)
    ax2.legend(frameon=False, fontsize=6.8, loc='lower right')
    clean_axes(ax2)

    fig.tight_layout()
    save(fig, OUT, 'fig5_arch_scaling')


if __name__ == '__main__':
    # Figure 4 of the blog (bidirectional message-passing layer). Figure 1 is made by make_fig1_concept.py.
    make_fig3()
    print('ARCHITECTURE_FIG_DONE')
