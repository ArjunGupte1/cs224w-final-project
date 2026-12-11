"""Table 1 (dataset) as a PNG for Medium. Every example is a real prompt from data/prompts/gemma3_counterfactual;
gap and influence rho are per-family medians from artifacts/gemma3-1b-counterfactual/measurements.json."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
M = json.load(open(ROOT / 'artifacts/gemma3-1b-counterfactual/measurements.json'))['families']
ROWS = [  # family key, label, graphs, prompt, counterfactual (foil source), answer vs foil, foil type
    ('sva', 'Subject–verb agreement', 'The manager that the guards admired', 'The managers that the guards admired', 'was vs. were', 'minimal pair'),
    ('ioi', 'Indirect object (IOI)', '…John and Mary had an argument…, John said to', '…Mary said to', 'Mary vs. John', 'minimal pair'),
    ('facts', 'Single-hop facts', 'The capital city of Syria is', 'The capital city of Lebanon is', 'Damascus vs. Beirut', 'confusable'),
    ('antonyms', 'Antonyms (3-shot)', 'right -> left … above -> below  dangerous ->', '… more ->', 'safe vs. less', 'confusable'),
    ('multihop', 'Multi-hop geography', 'Louisville is in the state whose capital is', 'Cleveland is in the state whose capital is', 'Frankfort vs. Columbus', 'confusable'),
    ('fineweb', 'FineWeb (OOD test only)', 'Programs like SilverSneakers are helping older', '(none)', 'adults vs. mean logit', 'no foil'),
]
N = {'sva': 1500, 'ioi': 1500, 'facts': 1000, 'antonyms': 500, 'multihop': 252, 'fineweb': 500}
head = ['Family', 'Graphs', 'Prompt (Real Example)', 'Counterfactual Prompt (Gives the Foil)', 'Answer vs. Foil',
        'Median Gap m', 'Median Infl. ρ']
cells = []
for k, lab, p, cf, af, ft in ROWS:
    med = M[k]['median']
    cells.append([lab, f'{N[k]:,}', f'"{p}"', cf if cf == '(none)' else f'"{cf}"', af,
                  f"{med['margin']:.2f}", f"{med['spearman_influence']:.2f}"])
x = [0.008, 0.15, 0.2, 0.455, 0.68, 0.885, 0.995]
align = ['left', 'left', 'left', 'left', 'left', 'right', 'right']
fig, ax = plt.subplots(figsize=(19, 4.6)); ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(-0.8, len(cells) + 1.6)
NAVY = '#233a52'
ax.add_patch(plt.Rectangle((0, len(cells)), 1, 0.9, color=NAVY))
for xi, h, a in zip(x, head, align):
    ax.text(xi, len(cells) + 0.45, h, color='white', fontweight='bold', fontsize=10.5, va='center', ha=a)
for i, row in enumerate(cells):
    y = len(cells) - 1 - i
    if i % 2: ax.add_patch(plt.Rectangle((0, y), 1, 1, color='#f5f7f9'))
    ax.plot([0, 1], [y, y], color='#d0d7de', lw=0.8)
    for xi, c, a in zip(x, row, align):
        ax.text(xi, y + 0.5, c, fontsize=10, va='center', ha=a, color='#1f2d3d')
ax.text(0.005, len(cells) + 1.25, 'Table 1. Public Gemma-3-1B FP32 Knockout Dataset: 5,252 Graphs, 5.24M Knockout Labels',
        fontsize=13.5, fontweight='bold', color=NAVY, va='center')
ax.text(0.005, -0.45, 'Five task families: 4,752 graphs, 4.74M labels (70/15/15 split by prompt). FineWeb: 500 graphs, 0.50M labels, '
         'test only. m = answer logit − foil logit (FineWeb: answer − mean logit). Infl. ρ = Spearman of circuit-tracer influence vs. measured |Δ|.',
         fontsize=9, color='#555', va='center')
fig.savefig(ROOT / 'blog/equations/table1_dataset.png', dpi=250, bbox_inches='tight', facecolor='white')
