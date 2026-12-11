"""Render the Section 2.1 equations as PNGs for Medium (no LaTeX rendering there). matplotlib mathtext only."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
EQS = {
    'eq1_logit_gap': r'$m(x) \;=\; z_{\mathrm{answer}}(x) \;-\; z_{\mathrm{foil}}(x)$',
    'eq2_knockout_intervention': r'$\mathrm{MLP}_{\ell,p}(x) \;\leftarrow\; \mathrm{MLP}_{\ell,p}(x) \;-\; a_v\, W_{\mathrm{dec}}[v]$',
    'eq3_knockout_effect': r'$\Delta_v \;=\; \dfrac{m(x) \;-\; m_{-v}(x)}{m(x)}$',
    'eq4_target': r'$t_v \;=\; \log\left(1 + 100\,|\Delta_v|\right)$',
    'eq5_goal': r'$s_v = f_\theta(G)_v, \qquad s_u > s_v \;\;\Longleftrightarrow\;\; |\Delta_u| > |\Delta_v|$',
}
plt.rcParams.update({'mathtext.fontset': 'cm', 'font.size': 26})
for name, tex in EQS.items():
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, color='#111')
    fig.savefig(OUT / f'{name}.png', dpi=300, bbox_inches='tight', pad_inches=0.12, facecolor='white')
    plt.close(fig)
    print(name)
