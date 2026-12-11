from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Liberation Serif', 'Nimbus Roman', 'Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'text.color': '#1F242D',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

C_LAV_BG,  C_LAV_BD  = '#EFEBF8', '#6B5FA3'
C_ROSE_BG, C_ROSE_BD = '#F8E6E2', '#B85450'
C_AMB_BG,  C_AMB_BD  = '#FCF0D2', '#C58227'
C_BLU_BG,  C_BLU_BD  = '#E6EFFA', '#4C72B0'
C_GRN_BG,  C_GRN_BD  = '#E6F3EA', '#418655'
C_GRY_BG,  C_GRY_BD  = '#F3F5F8', '#5E6877'
C_INK                = '#1E232C'
C_SUB                = '#4A5260'
C_ARR                = '#4A5568'


def draw_box(ax, x, y, w, h, title, body, bg, bd, title_color=None, lw=1.15, r=0.14, title_fs=8.8, body_fs=7.6, header_bar=False, left_align=False):
    sh = FancyBboxPatch(
        (x + 0.03, y - 0.035), w, h,
        boxstyle=f'round,pad=0.0,rounding_size={r}',
        facecolor='#000000', edgecolor='none', alpha=0.045, zorder=1
    )
    ax.add_patch(sh)
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f'round,pad=0.0,rounding_size={r}',
        facecolor=bg, edgecolor=bd, linewidth=lw, zorder=2
    )
    ax.add_patch(box)
    tc = title_color if title_color else bd
    if header_bar:
        stripe = FancyBboxPatch(
            (x + 0.06, y + h - 0.075), w - 0.12, 0.055,
            boxstyle='round,pad=0.0,rounding_size=0.02',
            facecolor=bd, edgecolor='none', alpha=0.88, zorder=3
        )
        ax.add_patch(stripe)
        ax.text(x + w/2, y + h - 0.25, title, ha='center', va='center',
                fontsize=title_fs, fontweight='bold', color=tc, zorder=4)
        if left_align:
            ax.text(x + 0.18, y + (h - 0.36)/2 + 0.01, body, ha='left', va='center',
                    fontsize=body_fs, color=C_INK, linespacing=1.35, zorder=4)
        else:
            ax.text(x + w/2, y + (h - 0.36)/2 + 0.02, body, ha='center', va='center',
                    fontsize=body_fs, color=C_INK, linespacing=1.35, zorder=4)
    else:
        if body:
            ax.text(x + w/2, y + h * 0.72, title, ha='center', va='center',
                    fontsize=title_fs, fontweight='bold', color=tc, zorder=4)
            ax.text(x + w/2, y + h * 0.33, body, ha='center', va='center',
                    fontsize=body_fs, color=C_INK, linespacing=1.28, zorder=4)
        else:
            ax.text(x + w/2, y + h * 0.50, title, ha='center', va='center',
                    fontsize=title_fs, fontweight='bold', color=tc, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color=C_ARR, lw=1.25, ls='-', rad=0.0, label=None, lx=None, ly=None, lcolor=None, fs=7.2):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle='-|>,head_length=5.2,head_width=3.0',
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f'arc3,rad={rad}', zorder=5
    )
    ax.add_patch(arr)
    if label:
        mx = lx if lx is not None else (x1 + x2) / 2
        my = ly if ly is not None else (y1 + y2) / 2
        ax.text(mx, my, label, ha='center', va='center', fontsize=fs,
                color=lcolor if lcolor else color, style='italic',
                bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.88),
                zorder=6)


def build_method_flow():
    fig, ax = plt.subplots(figsize=(10.8, 3.72))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 3.72)
    ax.axis('off')

    lane_top = FancyBboxPatch((0.10, 2.04), 10.60, 1.56, boxstyle='round,pad=0.0,rounding_size=0.14',
                              facecolor='#FAFBFD', edgecolor='#DCE2EA', lw=0.8, zorder=0)
    lane_bot = FancyBboxPatch((0.10, 0.16), 10.60, 1.66, boxstyle='round,pad=0.0,rounding_size=0.14',
                              facecolor='#FAFDFB', edgecolor='#D6E6DA', lw=0.8, zorder=0)
    ax.add_patch(lane_top)
    ax.add_patch(lane_bot)

    ax.text(0.26, 3.42, '(a) Online Interface Calibration Path  (fit at 5-step boundaries; frozen encoder & observer)',
            fontsize=8.4, fontweight='bold', color=C_SUB, ha='left', va='center')
    # Split (b) title cleanly so the vertical dashed arrow at x=3.97 passes through clean whitespace!
    ax.text(0.26, 1.64, '(b) Model-Side Scoring vs. Execution',
            fontsize=8.4, fontweight='bold', color='#2E6940', ha='left', va='center')
    ax.text(10.52, 1.64, '(implicit compensation without inverting $I + \\Delta W$)',
            fontsize=7.9, style='italic', color='#3E734F', ha='right', va='center')

    yt, ht = 2.18, 1.02
    draw_box(ax, 0.28, yt, 2.05, ht,
             '1. Logged Transition',
             'RGB $(o_j, o_{j+1})$ & nominal\n5-step command block $U_j$',
             C_LAV_BG, C_LAV_BD)
    draw_box(ax, 2.86, yt, 2.22, ht,
             '2. Surprise Guard & Buffer',
             'Unadapted error $s_j > q_{99}$:\nflush $\\mathcal{H}$; else push (2–6 blocks)',
             C_ROSE_BG, C_ROSE_BD)
    draw_box(ax, 5.64, yt, 2.32, ht,
             '3. Frozen Observer Loss',
             '$\\hat{z}_{j+1} = F_{\\mathrm{obs}}(z_j, T_\\phi(U_j))$\n$\\mathcal{L}(\\phi)=\\mathrm{MSE}+(1-\\cos)+\\lambda\\Vert \\phi\\Vert ^2$',
             C_GRN_BG, C_GRN_BD)
    draw_box(ax, 8.48, yt, 2.05, ht,
             '4. Projected Adam (Only $\\phi$)',
             '25 steps (lr 0.05), warm-start\nclip $\\Vert \\Delta W\\Vert _F\\leq r_W,\\;\\Vert \\Delta b\\Vert _2\\leq r_b$',
             C_AMB_BG, C_AMB_BD, lw=1.55)

    draw_arrow(ax, 2.33, yt + ht/2, 2.86, yt + ht/2, label='encode $z$', ly=yt + ht/2 + 0.16)
    draw_arrow(ax, 5.08, yt + ht/2, 5.64, yt + ht/2, label='$|\\mathcal{H}|\\geq 2$', ly=yt + ht/2 + 0.16)
    draw_arrow(ax, 7.96, yt + ht/2, 8.48, yt + ht/2, label='$\\nabla_\\phi\\mathcal{L}$', ly=yt + ht/2 + 0.16, color=C_AMB_BD)

    yb, hb = 0.30, 1.04
    draw_box(ax, 0.28, yb, 2.05, hb,
             '5. Frozen CEM Planner',
             'Proposes nominal $U\\in[-1,1]$\n(180×10 cands/boundary)',
             C_BLU_BG, C_BLU_BD)
    draw_box(ax, 2.86, yb, 2.22, hb,
             '6. Action-Interface Map $T_\\phi$',
             '$T_\\phi(u)=\\mathrm{clip}((I+\\Delta W)u+\\Delta b,-1,1)$\nModel scoring only (6p / 30p)',
             C_AMB_BG, C_AMB_BD, lw=1.55)
    draw_box(ax, 5.64, yb, 2.32, hb,
             '7. Frozen World Predictor',
             '5-block rollout $\\hat{z}_{t+5}$ & goal cost\n$J(U)$ selects best nominal $u^\\star$',
             C_GRN_BG, C_GRN_BD)
    draw_box(ax, 8.48, yb, 2.05, hb,
             '8. Shifted Environment',
             'Executes raw $u^\\star$ under $M_{\\mathrm{env}}$\nEnd of episode: reset $\\phi\\leftarrow 0$',
             C_GRY_BG, C_GRY_BD)

    draw_arrow(ax, 2.33, yb + hb/2, 2.86, yb + hb/2, label='cand. $U$', ly=yb + hb/2 + 0.16)
    draw_arrow(ax, 5.08, yb + hb/2, 5.64, yb + hb/2, label='$T_\\phi(U)$', ly=yb + hb/2 + 0.16, color=C_AMB_BD)
    draw_arrow(ax, 7.96, yb + hb/2, 8.48, yb + hb/2, label='raw $u^\\star$', ly=yb + hb/2 + 0.16, color='#2E6940', lw=1.5)

    # Dashed parameter handoff through clean gutter y = 1.93 -> drops into Node 6 at x = 3.97
    ax.plot([9.50, 9.50, 3.97, 3.97], [yt, 1.93, 1.93, yb + hb + 0.04],
            color=C_AMB_BD, lw=1.35, ls='--', zorder=5)
    draw_arrow(ax, 3.97, 1.54, 3.97, yb + hb, color=C_AMB_BD, lw=1.35, ls='-')
    ax.text(6.75, 1.93, 'updated residual $\\phi = (\\Delta W, \\Delta b)$  [bypassed before first fit]',
            ha='center', va='center', fontsize=7.3, fontweight='bold', color='#9C6214',
            bbox=dict(boxstyle='round,pad=0.16', facecolor='#FFFDF5', edgecolor='#E6C88B', lw=0.7), zorder=6)

    # Clean feedback arrow along bottom margin back to Node 5
    ax.plot([9.50, 9.50, 1.30], [yb, 0.06, 0.06], color='#7A8596', lw=1.05, ls=':', zorder=4)
    draw_arrow(ax, 1.30, 0.06, 1.30, yb, color='#7A8596', lw=1.05, ls='-')
    ax.text(5.40, 0.06, 'next RGB observation $o_{t+1}$ + issued $u^\\star$ fed to next 5-step boundary (Step 1 & Step 5)',
            ha='center', va='center', fontsize=7.0, color=C_SUB, style='italic',
            bbox=dict(boxstyle='round,pad=0.12', facecolor='white', edgecolor='none', alpha=0.95), zorder=5)

    out_dir = Path(__file__).resolve().parent / 'outputs'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / 'fig2_method_flow.pdf'
    out_png = out_dir / 'fig2_method_flow.png'
    fig.savefig(out_pdf, bbox_inches='tight', pad_inches=0.04)
    fig.savefig(out_png, dpi=220, bbox_inches='tight', pad_inches=0.06)
    print('SAVED METHOD FLOW:', out_pdf)


def build_exp_protocol():
    fig, ax = plt.subplots(figsize=(10.8, 4.25))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 4.25)
    ax.axis('off')

    # --- Top Panel (a): Paired Rollout & Perturbation Timeline ---
    top_box = FancyBboxPatch((0.12, 2.74), 10.56, 1.40, boxstyle='round,pad=0.0,rounding_size=0.14',
                             facecolor='#FAFBFD', edgecolor='#D6DDE7', lw=0.85, zorder=0)
    ax.add_patch(top_box)
    ax.text(0.28, 3.96, '(a) Paired Episode Rollout, Replanning Cadence, and Perturbation Timeline  (cap: 50 native commands, $\\leq$ 18,000 candidates)',
            fontsize=8.4, fontweight='bold', color=C_INK, ha='left', va='center')

    # Timeline bar from x=0.45 (t=0) to x=9.20 (t=50), scale = 0.175 per step
    tx0, ty, th = 0.45, 3.16, 0.48
    sc = 0.175

    segs = [
        (0,  5,  '#E6EFFA', '#4C72B0', 'Clean\nprefix'),
        (5,  20, '#FCF0D2', '#C58227', 'Perturbation onset\n$t_0=5$ (TR/Rch/Cube); $[6,20]$ (Push-T)'),
        (20, 50, '#E6F3EA', '#418655', 'Persistent shift + episode-local calibration $T_\\phi$\n($|\\mathcal{H}|\\geq 2$ eligible 5-step windows)'),
    ]
    for s0, s1, fc, ec, lbl in segs:
        rect = Rectangle((tx0 + s0*sc, ty), (s1 - s0)*sc, th, facecolor=fc, edgecolor=ec, lw=1.0, zorder=2)
        ax.add_patch(rect)
        ax.text(tx0 + (s0 + s1)*sc/2, ty + th/2, lbl, ha='center', va='center',
                fontsize=7.2 if (s1-s0)>10 else 6.9,
                fontweight='bold' if s0>=20 else 'normal',
                color=C_INK, linespacing=1.22, zorder=3)

    for step in range(0, 55, 5):
        xx = tx0 + step * sc
        ax.plot([xx, xx], [ty - 0.06, ty], color='#2B303A', lw=0.85, zorder=4)
        ax.text(xx, ty - 0.18, f'$t={step}$' if step in (0, 5, 20, 50) else f'{step}',
                ha='center', va='center', fontsize=7.1,
                fontweight='bold' if step in (0, 5, 20, 50) else 'normal', color=C_SUB)

    # Episode-end hard reset badge cleanly separated on the right
    draw_box(ax, 9.64, 3.04, 0.90, 0.72, 'Hard Reset', '$\\phi\\leftarrow 0$\nclear $\\mathcal{H}$',
             C_ROSE_BG, C_ROSE_BD, lw=1.0, r=0.10, title_fs=7.5, body_fs=6.9)
    draw_arrow(ax, tx0 + 50*sc, ty + th/2, 9.64, 3.40, color=C_ROSE_BD, lw=1.2)

    # --- Middle Panel (b): Three-Tier Four-Domain Study Matrix ---
    ax.text(0.18, 2.53, '(b) Four-Domain Paired Evaluation Hierarchy  (6,360 audited rows across locked confirmatory, mechanism, and transfer cohorts)',
            fontsize=8.4, fontweight='bold', color=C_INK, ha='left', va='center')

    cy, ch = 0.62, 1.72
    draw_box(
        ax, 0.12, cy, 3.42, ch,
        'Tier 1: Confirmatory (Push-T Expert25)',
        '• 64 disjoint run4 zero-update roots ($\\Delta t_g=25$)\n'
        '• 5 shifts $\\times$ 3 arms = 960 rollouts (same B0/P1)\n'
        '• B0 vs. B0+CLS (6p) vs. B0+HierPatch (6p)\n'
        '• Locked Holm-4 primary & Holm-15 full family\n'
        '• + Step 2c (64 roots): shared-guard ablation',
        '#F2F9F4', C_GRN_BD, title_color='#2B663D', lw=1.25, r=0.12,
        title_fs=8.4, body_fs=7.35, header_bar=True, left_align=True
    )

    draw_box(
        ax, 3.69, cy, 3.42, ch,
        'Tier 2a: Exploratory 2D Transfer (0 Retrain)',
        '• Reacher (50 roots) & Two-Room (50 roots)\n'
        '• 4 shifts $\\times$ 3 arms $\\times$ 2 domains = 1,200 rollouts\n'
        '• Matched PAG-MPC: Static vs. +ActionTTA (6p)\n'
        '• Official B0 (25-cmd cadence) shown for context\n'
        '• Raw exact McNemar + conservative 95% CI',
        '#F2F6FC', C_BLU_BD, title_color='#2D4F85', lw=1.15, r=0.12,
        title_fs=8.4, body_fs=7.35, header_bar=True, left_align=True
    )

    draw_box(
        ax, 7.26, cy, 3.42, ch,
        'Tier 2b: Exploratory 5D & Gating (Cube)',
        '• OGBench Cube Off-50 (50 roots, $d=5$ actions)\n'
        '• 4 shifts $\\times$ 5 arms = 1,000 rollouts (30p map)\n'
        '• Matched 5-cmd Patch Static vs. Always / Gated\n'
        '• Train-Clean $q_{95}$ two-window gate (+ final64)\n'
        '• Raw exact McNemar + conservative 95% CI',
        '#FEF9EE', C_AMB_BD, title_color='#965E13', lw=1.15, r=0.12,
        title_fs=8.4, body_fs=7.35, header_bar=True, left_align=True
    )

    for cx in [0.12 + 3.42/2, 3.69 + 3.42/2, 7.26 + 3.42/2]:
        ax.plot([cx, cx], [cy, 0.44], color='#9AA3B0', lw=0.95, ls='--', zorder=1)

    cust = FancyBboxPatch((0.12, 0.08), 10.56, 0.36, boxstyle='round,pad=0.0,rounding_size=0.09',
                          facecolor='#F3F5F8', edgecolor='#5E6877', lw=0.95, zorder=2)
    ax.add_patch(cust)
    ax.text(5.40, 0.26,
            'Shared Custody:   Zero Offline Updates   |   303 Frozen LeWM Tensors SHA-256 Verified   |   '
            'Intention-to-Treat Assigned Denominator   |   Per-Episode Reset $\\phi\\leftarrow 0$',
            ha='center', va='center', fontsize=7.15, fontweight='bold', color='#252C37', zorder=3)

    out_dir = Path(__file__).resolve().parent / 'outputs'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / 'fig3_exp_protocol.pdf'
    out_png = out_dir / 'fig3_exp_protocol.png'
    fig.savefig(out_pdf, bbox_inches='tight', pad_inches=0.04)
    fig.savefig(out_png, dpi=220, bbox_inches='tight', pad_inches=0.06)
    print('SAVED EXP PROTOCOL:', out_pdf)


if __name__ == '__main__':
    build_method_flow()
    build_exp_protocol()
