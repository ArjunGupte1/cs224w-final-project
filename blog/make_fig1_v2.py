#!/usr/bin/env python3
"""Upgraded Figure 1: (a) Thresholds, (b) Backups, (c) Cancellations, and (d) Our GNN pipeline."""
import sys
from pathlib import Path
ROOT = Path('/home/mridulag/cs224w-final-project')
sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from milestone import NAVY, TEAL, ORANGE, GRAY, save

OUT = ROOT / 'blog' / 'figures'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.edgecolor': GRAY,
    'text.color': NAVY, 'axes.labelcolor': NAVY, 'xtick.color': NAVY,
    'ytick.color': NAVY, 'pdf.fonttype': 42, 'savefig.facecolor': 'white',
})

fig = plt.figure(figsize=(13.2, 6.2))
gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 0.92], hspace=0.22, wspace=0.14)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[0, 2])
ax_d = fig.add_subplot(gs[1, :])

def draw_motif(ax, title, e1, e2, c2_col, b_lbl, b_fc, b_ec, info_lines, take1, take2, ls2='-'):
    ax.axis('off')
    ax.set_xlim(-0.15, 5.25); ax.set_ylim(-0.55, 3.35); ax.set_aspect('equal')
    ax.text(-0.05, 3.12, title, fontweight='bold', fontsize=9.3, color=NAVY)

    # Nodes A1, A2, B
    for (x, y, lbl, fc, ec) in [(0.62, 2.25, '$A_1$', '#e9f0f5', NAVY),
                                (0.62, 0.95, '$A_2$', '#e9f0f5' if c2_col != ORANGE else '#fdf4f0', c2_col),
                                (2.45, 1.60, b_lbl, b_fc, b_ec)]:
        ax.add_patch(Circle((x, y), 0.36, facecolor=fc, edgecolor=ec, lw=1.6, zorder=3))
        ax.text(x, y, lbl, ha='center', va='center', fontsize=9.5, fontweight='bold', color=NAVY, zorder=4)

    # Edges
    ax.add_patch(FancyArrowPatch((0.99, 2.13), (2.08, 1.72), arrowstyle='-|>', mutation_scale=12,
                                 lw=2.4, color=NAVY, zorder=2))
    ax.text(1.62, 2.12, e1, ha='center', fontsize=8.4, fontweight='bold', color=NAVY)
    ax.add_patch(FancyArrowPatch((0.99, 1.07), (2.08, 1.48), arrowstyle='-|>', mutation_scale=12,
                                 lw=1.7, color=c2_col, ls=ls2, zorder=2))
    ax.text(1.62, 0.96, e2, ha='center', fontsize=8.4, fontweight='bold', color=c2_col)

    # Info box on right of B
    ax.add_patch(FancyBboxPatch((3.05, 1.00), 2.08, 1.18, boxstyle='round,pad=0.07,rounding_size=0.12',
                                facecolor='#f6f8fa', edgecolor=GRAY, lw=1.0))
    ys = [1.90, 1.58, 1.24]
    for y0, (txt, col, bold) in zip(ys, info_lines):
        ax.text(4.09, y0, txt, ha='center', va='center', fontsize=7.6,
                fontweight='bold' if bold else 'normal', color=col)

    # Takeaway banner
    ax.add_patch(FancyBboxPatch((-0.05, -0.45), 5.20, 0.84, boxstyle='round,pad=0.06,rounding_size=0.12',
                                facecolor='#fdf4f0', edgecolor=ORANGE, lw=1.0))
    ax.text(2.55, 0.14, take1, ha='center', va='center', fontsize=7.4, color=NAVY)
    ax.text(2.55, -0.20, take2, ha='center', va='center', fontsize=7.4, fontweight='bold', color=ORANGE)

# (a) Thresholds
draw_motif(
    ax_a, '(a) Activation thresholds',
    '+0.9', '+0.3', TEAL, '$B$', '#fcece6', ORANGE,
    [('Threshold = 1.0', NAVY, True), ('Input = 1.2', NAVY, False), ('Status: ON', TEAL, True)],
    'Linear attribution: $A_1 \\gg A_2$ (3× larger)',
    'Knockout: removing EITHER kills $B$ (< 1.0)!',
)

# (b) Backups (redundancy)
draw_motif(
    ax_b, '(b) Backups (redundancy)',
    '+1.3', '+1.2', TEAL, '$B$', '#e3f3f3', TEAL,
    [('Threshold = 1.0', NAVY, True), ('Input = 2.5', NAVY, False), ('Both > 1.0 alone', TEAL, True)],
    'Linear attribution: $A_1$ looks huge (+1.3)',
    'Knockout: removing $A_1$ leaves $B$ ON (1.2 > 1.0)!',
)

# (c) Cancellations (interference)
draw_motif(
    ax_c, '(c) Cancellations (interference)',
    '+2.0', '−1.8', ORANGE, 'out', '#f4f6f8', NAVY,
    [('Promoter: +2.0', NAVY, False), ('Inhibitor: −1.8', ORANGE, False), ('Net gap = +0.2', TEAL, True)],
    'Unsigned scores hide opposite-signed pushes',
    'Knockout: removing $A_2$ RAISES gap (+0.2 → +2.0)!',
    ls2='--',
)

# (d) Full-width Pipeline
ax_d.axis('off')
ax_d.set_xlim(-0.2, 13.4); ax_d.set_ylim(-0.35, 2.75)
ax_d.text(0.0, 2.52, '(d) Our approach: train a Directed GNN once on FP32 knockouts, then score all 1,000 nodes of any new prompt in milliseconds',
          fontweight='bold', fontsize=9.5, color=NAVY)

def pbox(x, y, w, h, title, sub, fc, ec, lw=1.4):
    ax_d.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.07,rounding_size=0.12',
                                  facecolor=fc, edgecolor=ec, lw=lw, zorder=3))
    ax_d.text(x + w/2, y + h*0.64, title, ha='center', va='center', fontsize=8.6, fontweight='bold', color=NAVY, zorder=4)
    ax_d.text(x + w/2, y + h*0.28, sub, ha='center', va='center', fontsize=7.6, color='#455667', zorder=4)

# Top test-time flow
pbox(0.0, 1.44, 2.55, 0.78, '1. Prompt', '"When John and Mary..."', '#f4f6f8', NAVY)
pbox(3.35, 1.44, 2.85, 0.78, '2. Attribution Graph', '1,000 candidate nodes (1.3 s)', '#f4f6f8', NAVY)
pbox(7.00, 1.44, 2.85, 0.78, '3. Directed GNN', '1 pass (2–6 ms, 7,650× faster!)', '#e3f3f3', TEAL, lw=2.1)
pbox(10.65, 1.44, 2.55, 0.78, '4. Pruned Top-k Circuit', 'Faithful minimal subgraph', '#e3f3f3', TEAL, lw=1.7)

for (x1, x2) in [(2.62, 3.28), (6.27, 6.93), (9.92, 10.58)]:
    ax_d.add_patch(FancyArrowPatch((x1, 1.83), (x2, 1.83), arrowstyle='-|>', mutation_scale=13, lw=1.6, color=NAVY))

# Bottom training-only box
ax_d.add_patch(FancyBboxPatch((3.15, -0.25), 6.90, 1.12, boxstyle='round,pad=0.07,rounding_size=0.14',
                              facecolor='#fafafa', edgecolor=ORANGE, lw=1.1, ls='--', zorder=1))
ax_d.text(6.60, 0.72, 'Training time only (run once to build the 5,252-graph FP32 dataset)',
          ha='center', fontsize=7.6, fontweight='bold', color=ORANGE)
pbox(3.45, -0.10, 2.75, 0.68, 'Real Knockouts in Gemma', '1,000 FP32 passes / prompt', '#fdf4f0', ORANGE)
pbox(6.95, -0.10, 2.80, 0.68, r'Ground-Truth Labels $\Delta_v$', 'Measured logit-gap drop', '#fdf4f0', ORANGE)

ax_d.add_patch(FancyArrowPatch((4.78, 1.37), (4.78, 0.65), arrowstyle='-|>', mutation_scale=11, lw=1.3, color=ORANGE, ls='--'))
ax_d.add_patch(FancyArrowPatch((6.27, 0.24), (6.88, 0.24), arrowstyle='-|>', mutation_scale=11, lw=1.3, color=ORANGE))
ax_d.add_patch(FancyArrowPatch((8.42, 0.65), (8.42, 1.37), arrowstyle='-|>', mutation_scale=11, lw=1.3, color=ORANGE, ls='--'))
ax_d.text(8.56, 1.16, 'supervises GNN', ha='left', va='center', fontsize=7.3, color=ORANGE, fontweight='bold')

save(fig, OUT, 'fig1_concept_pipeline')
print('FIG1_V2_DONE')
