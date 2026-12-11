from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
import matplotlib.ticker as mticker

# Exact OriginPro + WCM academic serif styling (identical to Figure 2)
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Liberation Serif', 'Nimbus Roman', 'Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'axes.edgecolor': '#2B303A',
    'axes.linewidth': 0.85,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'xtick.major.size': 4.0,
    'xtick.minor.size': 2.0,
    'ytick.major.size': 0.0,
    'xtick.color': '#2B303A',
    'ytick.color': '#2B303A',
    'text.color': '#1F242D',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# WCM Seaborn-Muted Palette (matching Figure 2)
WCM_GREEN = '#55A868'   # Patch < CLS (spatial observer more accurate)
WCM_GREEN_DK = '#2E7041'
WCM_CORAL = '#C44E52'   # Patch > CLS
WCM_CORAL_DK = '#8F2D31'
WCM_BLUE = '#4C72B0'    # Step 2c cohort header
WCM_AMBER = '#C86D3B'   # Expert25 cohort header
BG_STEP2C = '#F4F7FB'
BG_EXP25  = '#F3F9F4'
ZERO_CLR  = '#3C4452'

BASE = Path(__file__).resolve().parent
OUT = BASE / 'outputs'
OUT.mkdir(parents=True, exist_ok=True)
data = json.load(open(BASE / 'data' / 'paired_readout.json'))

rows = [
    ('step2c',   'Unseen_Actuator_Gain_Drift',   'Gain drift',            'Step 2c'),
    ('step2c',   'Unseen_Visual_Plus_Dyn',       'Visual + gain',         'Step 2c'),
    ('step2c',   'Unseen_Action_Rotation_30deg', r'30$^\circ$ rotation',  'Step 2c'),
    ('expert25', 'Unseen_Actuator_Gain_Drift',   'Gain drift',            'Expert25'),
    ('expert25', 'Unseen_Visual_Plus_Dyn',       'Visual + gain',         'Expert25'),
    ('expert25', 'Unseen_Action_Rotation_45deg', r'45$^\circ$ rotation',  'Expert25'),
]

# Vertical positions with a clear gap between Step 2c and Expert25
ys = [5.8, 4.8, 3.8, 2.2, 1.2, 0.2]

fig, (ax_m, ax_b) = plt.subplots(
    1, 2, figsize=(10.6, 4.25), sharey=True,
    gridspec_kw={'width_ratios': [1.0, 1.0], 'wspace': 0.14}
)
fig.patch.set_facecolor('white')

rng = np.random.default_rng(20261211)  # deterministic jitter for reproducibility

panels = [
    (ax_m, 'matrix_error_patch_minus_cls', 'median_matrix_error_patch_minus_cls',
     r'(a) Matrix Error Difference ($\Delta$ Frobenius: Patch $-$ CLS)',
     (-0.42, 0.42), 0.1, 0.05),
    (ax_b, 'bias_error_patch_minus_cls', 'median_bias_error_patch_minus_cls',
     r'(b) Bias Error Difference ($\Delta L_2$: Patch $-$ CLS)',
     (-0.14, 0.14), 0.04, 0.02),
]

for ax, key_root, key_med, title, xlim, maj_step, min_step in panels:
    ax.set_facecolor('white')
    # Subtle cohort background bands
    ax.axhspan(3.30, 6.45, color=BG_STEP2C, alpha=0.85, zorder=0)
    ax.axhspan(-0.35, 2.80, color=BG_EXP25, alpha=0.85, zorder=0)
    # Divider between Step 2c and Expert25
    ax.axhline(3.05, color='#CBD2DC', lw=0.9, ls='-', zorder=1)
    # Zero reference line
    ax.axvline(0.0, color=ZERO_CLR, lw=1.05, ls='--', zorder=2)

    # Subtle vertical grid
    ax.xaxis.set_major_locator(mticker.MultipleLocator(maj_step))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(min_step))
    ax.grid(axis='x', which='major', color='#DCE1E8', lw=0.55, ls=':', zorder=0)

    for idx, (rk, ck, label, cohort) in enumerate(rows):
        y = ys[idx]
        ma = data['runs'][rk]['conditions'][ck]['matched_affine']
        vals = np.array([r[key_root] for r in ma['per_root']], dtype=float)
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        med = float(ma[key_med])
        assert abs(q50 - med) < 1e-12

        favor_patch = (med < 0.0)
        c_fill = WCM_GREEN if favor_patch else WCM_CORAL
        c_edge = WCM_GREEN_DK if favor_patch else WCM_CORAL_DK

        # Clipped display positions for extreme outliers (noted in footnote if any outside xlim)
        vals_in = vals[(vals >= xlim[0] + 0.01*(xlim[1]-xlim[0])) & (vals <= xlim[1] - 0.01*(xlim[1]-xlim[0]))]
        jit = rng.uniform(-0.22, 0.22, size=len(vals_in))
        ax.scatter(
            vals_in, y + jit,
            s=14, color=c_fill, alpha=0.28, edgecolors='none', zorder=3
        )

        # Crisp OriginPro IQR box (Q25 to Q75)
        bar_h = 0.28
        rect = plt.Rectangle(
            (q25, y - bar_h / 2.0), q75 - q25, bar_h,
            facecolor=c_fill, edgecolor=c_edge, linewidth=1.0, alpha=0.52, zorder=4
        )
        ax.add_patch(rect)

        # Median diamond marker
        ax.scatter(
            [med], [y],
            s=58, marker='D', facecolor=c_edge, edgecolor='white', linewidth=0.95, zorder=6
        )

        # Signed median value label aligned neatly on the right inner margin
        txt = f'{med:+.4f}'.replace('-', '\u2212')
        ax.text(
            xlim[1] - 0.025 * (xlim[1] - xlim[0]), y,
            txt,
            ha='right', va='center', fontsize=8.4, fontweight='bold',
            color=c_edge, zorder=7,
            bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.78)
        )

    ax.set_xlim(xlim)
    ax.set_ylim(-0.45, 6.95)
    ax.set_title(title, fontsize=9.8, fontweight='bold', pad=8, color='#1A1F29')

    # Directional cue inside top band
    span = xlim[1] - xlim[0]
    ax.text(-0.03 * span, 6.68, r'$\leftarrow$ Patch more accurate',
            ha='right', va='center', fontsize=7.6, style='italic', color=WCM_GREEN_DK, fontweight='bold')
    ax.text(0.03 * span, 6.68, r'CLS more accurate $\rightarrow$',
            ha='left', va='center', fontsize=7.6, style='italic', color=WCM_CORAL_DK, fontweight='bold')

    ax.tick_params(axis='x', labelsize=8.4)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: ('0' if abs(v) < 1e-9 else f'{v:+.2f}'.replace('-', '\u2212'))
    ))

# Y-axis labels on left panel with exact n counts
ylabels = []
for rk, ck, label, cohort in rows:
    n = data['runs'][rk]['conditions'][ck]['matched_affine']['n']
    ylabels.append(f'{label}  ($n={n}$)')

ax_m.set_yticks(ys)
ax_m.set_yticklabels(ylabels, fontsize=8.6, color='#1F242D')
ax_b.tick_params(axis='y', which='both', left=False, right=False)

# Cohort section badges on the far left of panel (a)
ax_m.text(-0.412, 6.32, 'Step 2c  (Shared patch guard)',
          ha='left', va='center', fontsize=8.0, fontweight='bold', color=WCM_BLUE, zorder=7)
ax_m.text(-0.412, 2.66, 'Expert25  (Observer-specific guards)',
          ha='left', va='center', fontsize=8.0, fontweight='bold', color=WCM_GREEN_DK, zorder=7)

# Compact bottom legend
handles = [
    Line2D([0], [0], marker='D', color='w', markerfacecolor=WCM_GREEN_DK, markeredgecolor='white',
           markersize=6.8, label='Median favors Patch (< 0)'),
    Line2D([0], [0], marker='D', color='w', markerfacecolor=WCM_CORAL_DK, markeredgecolor='white',
           markersize=6.8, label='Median favors CLS (> 0)'),
    plt.Rectangle((0, 0), 1, 1, facecolor=WCM_GREEN, edgecolor=WCM_GREEN_DK, alpha=0.55, lw=0.9,
                  label='Interquartile range (Q25–Q75)'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#6E7785', alpha=0.45,
           markersize=4.5, label='Per-root paired difference'),
]
fig.legend(
    handles=handles, loc='lower center', ncol=4, frameon=False,
    fontsize=8.2, bbox_to_anchor=(0.55, 0.01), handletextpad=0.5, columnspacing=1.4
)

fig.subplots_adjust(left=0.175, right=0.985, top=0.89, bottom=0.155)

out_pdf = OUT / 'fig5_affine_errors.pdf'
out_png = OUT / 'fig5_affine_errors.png'
fig.savefig(out_pdf, bbox_inches='tight', pad_inches=0.04)
fig.savefig(out_png, dpi=220, bbox_inches='tight', pad_inches=0.06)
print('SAVED:', out_pdf, out_png)
