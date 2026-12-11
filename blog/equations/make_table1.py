"""Table 1 (dataset) as a PNG for Medium. Every example is a real prompt from data/prompts/gemma3_counterfactual;
the gap is the per-family median from artifacts/gemma3-1b-counterfactual/measurements.json."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
M = json.load(open(ROOT / 'artifacts/gemma3-1b-counterfactual/measurements.json'))['families']
# key, family, prompt, counterfactual prompt (its answer is the foil), answer, foil, foil type
ROWS = [
    ('sva', 'Subject–Verb Agreement', 'The manager that the guards admired', 'The managers that the guards admired', 'was', 'were', 'Minimal pair'),
    ('ioi', 'Indirect Object (IOI)', 'Then, John and Mary had a long argument at\nthe garden, and afterwards John said to', '… and afterwards Mary said to', 'Mary', 'John', 'Minimal pair'),
    ('facts', 'Single-Hop Facts', 'The capital city of Syria is', 'The capital city of Lebanon is', 'Damascus', 'Beirut', 'Confusable'),
    ('antonyms', 'Antonyms (3-Shot)', 'right → left … above → below  dangerous →', '…  more →', 'safe', 'less', 'Confusable'),
    ('multihop', 'Multi-Hop Geography', 'Louisville is in the state whose capital is', 'Cleveland is in the state whose capital is', 'Frankfort', 'Columbus', 'Confusable'),
    ('fineweb', 'FineWeb (OOD Test Only)', 'Programs like SilverSneakers are helping older', 'none: gap is vs. the mean logit', 'adults', 'mean', 'No foil'),
]
N = {'sva': 1500, 'ioi': 1500, 'facts': 1000, 'antonyms': 500, 'multihop': 252, 'fineweb': 500}
ACCENT = {'sva': '#2a6f97', 'ioi': '#c8553d', 'facts': '#d08c2e', 'antonyms': '#6a4c93', 'multihop': '#3a7d44',
          'fineweb': '#8a96a3'}
NAVY, INK, MUTED, RULE = '#1f3349', '#1f2d3d', '#6b7785', '#e3e8ee'

X = {'fam': 0.025, 'n': 0.245, 'prompt': 0.28, 'cf': 0.555, 'af': 0.805, 'gap': 0.995}
plt.rcParams['font.family'] = 'DejaVu Sans'
nrow = len(ROWS)
fig, ax = plt.subplots(figsize=(18.5, 5.6))
ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(-0.9, nrow + 1.9)

ax.text(0.0, nrow + 1.55, 'Table 1. Gemma-3-1B Knockout Dataset', fontsize=17, fontweight='bold', color=NAVY, va='center')
ax.text(0.0, nrow + 1.08, '5,252 attribution graphs  ·  5.24M FP32 knockout labels  ·  1,000 feature nodes per graph',
        fontsize=11.5, color=MUTED, va='center')

hy = nrow + 0.42
for k, lab, ha in (('fam', 'Family', 'left'), ('n', 'Graphs', 'right'), ('prompt', 'Prompt', 'left'),
                   ('cf', 'Counterfactual Prompt → Foil', 'left'), ('af', 'Answer vs. Foil', 'left'),
                   ('gap', 'Median Gap m', 'right')):
    ax.text(X[k], hy, lab, fontsize=10.5, fontweight='bold', color=MUTED, va='center', ha=ha)
ax.plot([0, 1], [nrow + 0.08, nrow + 0.08], color=NAVY, lw=1.6)

for i, (k, fam, p, cf, a, f, ft) in enumerate(ROWS):
    y = nrow - 1 - i
    yc = y + 0.5
    if k == 'fineweb':
        ax.add_patch(plt.Rectangle((0, y), 1, 1, color='#f6f8fa', zorder=0))
    ax.add_patch(FancyBboxPatch((0.004, y + 0.22), 0.006, 0.56, boxstyle='round,pad=0,rounding_size=0.003',
                                color=ACCENT[k], lw=0))
    ax.text(X['fam'], yc + 0.14, fam, fontsize=11.5, fontweight='bold', color=INK, va='center')
    ax.text(X['fam'], yc - 0.2, ft, fontsize=9.3, color=MUTED, va='center')
    ax.text(X['n'], yc, f'{N[k]:,}', fontsize=11.5, color=INK, va='center', ha='right')
    ax.text(X['prompt'], yc, f'“{p}”', fontsize=11 if '\n' not in p else 10.2, color=INK, va='center', style='italic', linespacing=1.15)
    ax.text(X['cf'], yc, cf if k == 'fineweb' else f'“{cf}”', fontsize=11, va='center', color=MUTED,
            style='normal' if k == 'fineweb' else 'italic')
    t = ax.text(X['af'], yc, a, fontsize=11.5, fontweight='bold', color=ACCENT[k] if k != 'fineweb' else INK, va='center')
    ax.annotate('  vs.  ' + (f if k != 'fineweb' else 'mean logit'), xycoords=t, xy=(1, 0.5), va='center',
                fontsize=11.5, color=MUTED)
    ax.text(X['gap'], yc, f"{M[k]['median']['margin']:.2f}", fontsize=11.5, color=INK, va='center', ha='right')
    if i < nrow - 1:
        ax.plot([0, 1], [y, y], color=RULE, lw=1.0)
ax.plot([0, 1], [0, 0], color=NAVY, lw=1.6)
ax.text(0.0, -0.45, 'Five task families: 4,752 graphs (4.74M labels), split 70/15/15 by prompt. FineWeb: 500 graphs (0.50M labels), '
        'out-of-distribution test only.  m = logit(answer) − logit(foil); for FineWeb, logit(answer) − mean logit.',
        fontsize=9.5, color=MUTED, va='center')
fig.savefig(ROOT / 'blog/equations/table1_dataset.png', dpi=250, bbox_inches='tight', pad_inches=0.25, facecolor='white')
print('saved')
