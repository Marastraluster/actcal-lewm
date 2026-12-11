import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import AutoMinorLocator, MultipleLocator

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
ART = OUT
READOUT = BASE / "data" / "paired_readout.json"
E25_REC = BASE / "data" / "expert25_recomputed.json"
TR_REC  = BASE / "data" / "tworoom_reacher_recomputed.json"

# Authentic OriginPro / Nature-Elsevier Times-Serif Typography & Inward Boxed Ticks
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#1F2937",
    "axes.linewidth": 1.15,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.minor.width": 0.7,
    "ytick.minor.width": 0.7,
    "xtick.major.size": 4.2,
    "ytick.major.size": 4.2,
    "xtick.minor.size": 2.3,
    "ytick.minor.size": 2.3,
})

# Exact WCM Figure 1 Seaborn-Muted Academic Palette
C_GRAY   = "#B4BCC8"
C_GRAY_E = "#5E6775"
C_BLUE   = "#4C72B0"
C_BLUE_E = "#2E4A7A"
C_CYAN   = "#64B5CD"
C_CYAN_E = "#357B91"
C_AMBER  = "#DD8452"
C_AMBER_E= "#9E532A"
C_GREEN  = "#55A868"
C_GREEN_E= "#2B6B3B"
C_CORAL  = "#C44E52"
C_CORAL_E= "#8A2B2E"

def style_origin_axes(ax, y_minor=2, x_top=False, grid_axis="y"):
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#1F2937"); s.set_linewidth(1.1)
    ax.tick_params(axis="y", which="both", direction="in", right=True, colors="#1F2937")
    ax.tick_params(axis="x", which="major", direction="in", top=x_top, colors="#1F2937")
    if grid_axis == "y":
        ax.yaxis.set_minor_locator(AutoMinorLocator(y_minor))
        ax.yaxis.grid(True, which="major", color="#E2E8F0", linestyle="--", linewidth=0.65, zorder=0)
    else:
        ax.xaxis.set_minor_locator(AutoMinorLocator(y_minor))
        ax.xaxis.grid(True, which="major", color="#E2E8F0", linestyle="--", linewidth=0.65, zorder=0)
    ax.set_axisbelow(True)

def add_bracket(ax, x1, x2, y, h, text, color=C_GREEN_E, fs=7.0):
    ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], color=color, lw=0.95, zorder=6)
    ax.text((x1+x2)/2, y+h+1.3, text, ha="center", va="bottom", fontsize=fs, fontweight="bold", color=color, zorder=7)

def build_origin_figure2():
    data = json.loads(READOUT.read_text())
    e25_full = json.loads(E25_REC.read_text())["conditions"]
    tr = json.loads(TR_REC.read_text())["domains"]
    e25 = data["runs"]["expert25"]["conditions"]
    cb  = data["runs"]["cube_step3b"]["conditions"]

    fig = plt.figure(figsize=(16.0, 9.2), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    # 12-column grid: Top row = 4 equal panels (3+3+3+3); Bottom row = 3 equal balanced panels (4+4+4)!
    # Dedicated clean grids: Top row 4 equal bar charts; Bottom row 3 cleanly spaced panels with generous gutter for (f) y-labels!
    gs_top = gridspec.GridSpec(1, 4, left=0.052, right=0.985, top=0.935, bottom=0.590, wspace=0.22)
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_c = fig.add_subplot(gs_top[0, 2])
    ax_d = fig.add_subplot(gs_top[0, 3])

    ax_e = fig.add_axes([0.045, 0.105, 0.255, 0.320], polar=True)
    ax_f = fig.add_axes([0.415, 0.105, 0.255, 0.355])
    ax_g = fig.add_axes([0.735, 0.105, 0.250, 0.355])

    # ================= (a) Push-T Expert25 (Confirmatory, n=64) =================
    e_conds = [
        ("Clean", "Clean"),
        ("Unseen_Actuator_Gain_Drift", "Gain"),
        ("Unseen_Visual_Plus_Dyn", "Vis+\nGain"),
        ("Unseen_Action_Rotation_45deg", "Rot\n45°"),
        ("Unseen_Impulse", "Imp."),
    ]
    x = np.arange(len(e_conds)); w = 0.255
    arms_a = [
        ("B0", C_GRAY, C_GRAY_E, "Frozen B0"),
        ("B0-CLS-AlwaysActionTTA", C_CYAN, C_CYAN_E, "B0 + CLS TTA"),
        ("B0-HierPatchObserver-AlwaysActionTTA", C_GREEN, C_GREEN_E, "B0 + HierPatch TTA"),
    ]
    for idx, (ak, fc, ec, lbl) in enumerate(arms_a):
        vals = [100.0 * e25[ck]["arms"][ak]["hits"] / e25[ck]["arms"][ak]["assigned"] for ck, _ in e_conds]
        pos = x + (idx - 1) * w
        ax_a.bar(pos, vals, width=w*0.90, color=fc, edgecolor=ec, linewidth=0.75, label=lbl, zorder=3)
        for ci, (bx, v) in enumerate(zip(pos, vals)):
            bump = 3.2 if (ci == 3 and idx == 1) else 1.6
            ax_a.text(bx, v + bump, f"{v:.0f}", ha="center", va="bottom", fontsize=6.7,
                      fontweight="bold" if idx == 2 else "normal", color="#1F2937")
    add_bracket(ax_a, 1 - w, 1 + w, 92.0, 3.0, "***", color=C_GREEN_E, fs=8.0)
    add_bracket(ax_a, 2 - w, 2 + w, 87.0, 3.0, "***", color=C_GREEN_E, fs=8.0)
    ax_a.set_xticks(x); ax_a.set_xticklabels([lbl for _, lbl in e_conds], fontsize=8.5, fontweight="bold")
    ax_a.set_ylim(0, 128); ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_ylabel("Closed-Loop Success Rate (%)", fontsize=9.2, fontweight="bold", color="#1F2937")
    ax_a.set_title("(a) Push-T Expert25\nConfirmatory (n=64, 6p)", fontsize=9.8, fontweight="bold", color="#111827", pad=7)
    style_origin_axes(ax_a)
    ax_a.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
                framealpha=0.96, fontsize=6.7, handlelength=1.15, borderpad=0.32, labelspacing=0.22)

    # ================= (b) Reacher (Exploratory, n=50, 0 training) =================
    r_conds = [
        ("Clean", "Clean"),
        ("Unseen_Gain_Drift", "Gain"),
        ("Unseen_Visual_Plus_Dyn", "Vis+\nGain"),
        ("Unseen_Action_Rotation_45deg", "Rot\n45°"),
    ]
    xr = np.arange(len(r_conds)); wr = 0.25
    arms_tr = [
        ("B0", C_GRAY, C_GRAY_E, "Frozen B0"),
        ("PAG-MPC-Static", C_BLUE, C_BLUE_E, "PAG-MPC Static"),
        ("PAG-MPC-ActionTTA", C_GREEN, C_GREEN_E, "PAG + ActionTTA"),
    ]
    for idx, (ak, fc, ec, lbl) in enumerate(arms_tr):
        vals = [100.0 * tr["Reacher"][ck]["arms"][ak]["hits"] / tr["Reacher"][ck]["arms"][ak]["assigned"] for ck, _ in r_conds]
        pos = xr + (idx - 1) * wr
        ax_b.bar(pos, vals, width=wr*0.92, color=fc, edgecolor=ec, linewidth=0.75, label=lbl, zorder=3)
        for bx, v in zip(pos, vals):
            ax_b.text(bx, v + 1.6, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2,
                      fontweight="bold" if idx == 2 else "normal", color="#1F2937")
    add_bracket(ax_b, 1, 1 + wr, 108.0, 2.5, "p=3e-8", color=C_GREEN_E, fs=6.5)
    add_bracket(ax_b, 2, 2 + wr, 108.0, 2.5, "p=3e-8", color=C_GREEN_E, fs=6.5)
    ax_b.set_xticks(xr); ax_b.set_xticklabels([lbl for _, lbl in r_conds], fontsize=8.5, fontweight="bold")
    ax_b.set_ylim(0, 128); ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_title("(b) Reacher\nExploratory (n=50, 6p, 0 tr)", fontsize=9.8, fontweight="bold", color="#111827", pad=7)
    style_origin_axes(ax_b)
    ax_b.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
                framealpha=0.96, fontsize=6.6, handlelength=1.1, borderpad=0.3, labelspacing=0.22)

    # ================= (c) Two-Room (Exploratory, n=50, 0 training) =================
    for idx, (ak, fc, ec, lbl) in enumerate(arms_tr):
        vals = [100.0 * tr["TwoRoom"][ck]["arms"][ak]["hits"] / tr["TwoRoom"][ck]["arms"][ak]["assigned"] for ck, _ in r_conds]
        pos = xr + (idx - 1) * wr
        ax_c.bar(pos, vals, width=wr*0.92, color=fc, edgecolor=ec, linewidth=0.75, label=lbl, zorder=3)
        for bx, v in zip(pos, vals):
            ax_c.text(bx, v + 1.6, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2,
                      fontweight="bold" if idx == 2 else "normal", color="#1F2937")
    ax_c.set_xticks(xr); ax_c.set_xticklabels([lbl for _, lbl in r_conds], fontsize=8.5, fontweight="bold")
    ax_c.set_ylim(0, 128); ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.set_title("(c) Two-Room\nExploratory (n=50, 6p, 0 tr)", fontsize=9.8, fontweight="bold", color="#111827", pad=7)
    style_origin_axes(ax_c)
    ax_c.legend(loc="upper center", ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
                framealpha=0.96, fontsize=6.0, handlelength=0.95, columnspacing=0.5, handletextpad=0.35, borderpad=0.3)

    # ================= (d) OGBench Cube Off-50 (Exploratory, n=50, 30p) =================
    c_conds = [
        ("Clean", "Clean"),
        ("Unseen_3D_Arm_Gain_Drift", "3D\nGain"),
        ("Unseen_3D_Visual_Plus_Dyn", "Vis+\nGain"),
        ("Unseen_3D_XY_Rotation_45deg", "Rot\n45°"),
    ]
    xc = np.arange(len(c_conds)); wc = 0.20
    arms_c = [
        ("B0", C_GRAY, C_GRAY_E, "Frozen B0"),
        ("HierPatchDyn-Static", C_BLUE, C_BLUE_E, "HierPatch Static"),
        ("HierPatch-WM-AlwaysActionTTA", C_AMBER, C_AMBER_E, "Always TTA (30p)"),
        ("HierPatch-WM-GatedActionTTA", C_GREEN, C_GREEN_E, "Gated TTA (30p)"),
    ]
    for idx, (ak, fc, ec, lbl) in enumerate(arms_c):
        vals = [100.0 * cb[ck]["arms"][ak]["hits"] / cb[ck]["arms"][ak]["assigned"] for ck, _ in c_conds]
        pos = xc + (idx - 1.5) * wc
        ax_d.bar(pos, vals, width=wc*0.90, color=fc, edgecolor=ec, linewidth=0.72, label=lbl, zorder=3)
        for bx, v in zip(pos, vals):
            ax_d.text(bx, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6.6,
                      fontweight="bold" if idx == 3 else "normal", color="#1F2937")
    add_bracket(ax_d, 1 - 0.5*wc, 1 + 1.5*wc, 85.0, 2.8, "raw p=.031*", color=C_GREEN_E, fs=6.5)
    ax_d.set_xticks(xc); ax_d.set_xticklabels([lbl for _, lbl in c_conds], fontsize=8.5, fontweight="bold")
    ax_d.set_ylim(0, 128); ax_d.set_yticks([0, 20, 40, 60, 80, 100])
    ax_d.set_title("(d) OGBench Cube Off-50\nExploratory (n=50, 30p)", fontsize=9.8, fontweight="bold", color="#111827", pad=7)
    style_origin_axes(ax_d)
    ax_d.legend(loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
                framealpha=0.96, fontsize=6.3, handlelength=1.0, columnspacing=0.65, borderpad=0.3)

    # ================= (e) OriginPro 9-Axis Persistent-Shift OOD Radar Chart =================
    radar_specs = [
        ("Push-T\nGain",      100*e25["Unseen_Actuator_Gain_Drift"]["arms"]["B0"]["hits"]/64,
                              100*e25["Unseen_Actuator_Gain_Drift"]["arms"]["B0-CLS-AlwaysActionTTA"]["hits"]/64,
                              100*e25["Unseen_Actuator_Gain_Drift"]["arms"]["B0-HierPatchObserver-AlwaysActionTTA"]["hits"]/64),
        ("Push-T\nVis+Gain",  100*e25["Unseen_Visual_Plus_Dyn"]["arms"]["B0"]["hits"]/64,
                              100*e25["Unseen_Visual_Plus_Dyn"]["arms"]["B0-CLS-AlwaysActionTTA"]["hits"]/64,
                              100*e25["Unseen_Visual_Plus_Dyn"]["arms"]["B0-HierPatchObserver-AlwaysActionTTA"]["hits"]/64),
        ("Reacher\nGain",     100*tr["Reacher"]["Unseen_Gain_Drift"]["arms"]["B0"]["hits"]/50,
                              100*tr["Reacher"]["Unseen_Gain_Drift"]["arms"]["PAG-MPC-Static"]["hits"]/50,
                              100*tr["Reacher"]["Unseen_Gain_Drift"]["arms"]["PAG-MPC-ActionTTA"]["hits"]/50),
        ("Reacher\nVis+Gain", 100*tr["Reacher"]["Unseen_Visual_Plus_Dyn"]["arms"]["B0"]["hits"]/50,
                              100*tr["Reacher"]["Unseen_Visual_Plus_Dyn"]["arms"]["PAG-MPC-Static"]["hits"]/50,
                              100*tr["Reacher"]["Unseen_Visual_Plus_Dyn"]["arms"]["PAG-MPC-ActionTTA"]["hits"]/50),
        ("Reacher\nRot 45°",  100*tr["Reacher"]["Unseen_Action_Rotation_45deg"]["arms"]["B0"]["hits"]/50,
                              100*tr["Reacher"]["Unseen_Action_Rotation_45deg"]["arms"]["PAG-MPC-Static"]["hits"]/50,
                              100*tr["Reacher"]["Unseen_Action_Rotation_45deg"]["arms"]["PAG-MPC-ActionTTA"]["hits"]/50),
        ("Two-Room\nGain",    100*tr["TwoRoom"]["Unseen_Gain_Drift"]["arms"]["B0"]["hits"]/50,
                              100*tr["TwoRoom"]["Unseen_Gain_Drift"]["arms"]["PAG-MPC-Static"]["hits"]/50,
                              100*tr["TwoRoom"]["Unseen_Gain_Drift"]["arms"]["PAG-MPC-ActionTTA"]["hits"]/50),
        ("Two-Room\nRot 45°", 100*tr["TwoRoom"]["Unseen_Action_Rotation_45deg"]["arms"]["B0"]["hits"]/50,
                              100*tr["TwoRoom"]["Unseen_Action_Rotation_45deg"]["arms"]["PAG-MPC-Static"]["hits"]/50,
                              100*tr["TwoRoom"]["Unseen_Action_Rotation_45deg"]["arms"]["PAG-MPC-ActionTTA"]["hits"]/50),
        ("Cube\n3D Gain",     100*cb["Unseen_3D_Arm_Gain_Drift"]["arms"]["B0"]["hits"]/50,
                              100*cb["Unseen_3D_Arm_Gain_Drift"]["arms"]["HierPatchDyn-Static"]["hits"]/50,
                              100*cb["Unseen_3D_Arm_Gain_Drift"]["arms"]["HierPatch-WM-GatedActionTTA"]["hits"]/50),
        ("Cube\nRot 45°",     100*cb["Unseen_3D_XY_Rotation_45deg"]["arms"]["B0"]["hits"]/50,
                              100*cb["Unseen_3D_XY_Rotation_45deg"]["arms"]["HierPatchDyn-Static"]["hits"]/50,
                              100*cb["Unseen_3D_XY_Rotation_45deg"]["arms"]["HierPatch-WM-GatedActionTTA"]["hits"]/50),
    ]
    N = len(radar_specs)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist(); angles += angles[:1]
    v_b0 = [r[1] for r in radar_specs] + [radar_specs[0][1]]
    v_st = [r[2] for r in radar_specs] + [radar_specs[0][2]]
    v_tt = [r[3] for r in radar_specs] + [radar_specs[0][3]]

    ax_e.set_theta_offset(np.pi / 2); ax_e.set_theta_direction(-1)
    ax_e.spines["polar"].set_color("#475569"); ax_e.spines["polar"].set_linewidth(1.05)
    ax_e.set_rgrids([20, 40, 60, 80, 100], labels=["20", "40", "60", "80", "100%"], angle=18, fontsize=6.9, color="#64748B")
    ax_e.set_ylim(0, 108); ax_e.grid(color="#CBD5E1", linestyle="--", linewidth=0.65)
    ax_e.plot(angles, v_b0, color=C_GRAY_E, lw=1.4, ls="--", marker="s", ms=3.8, label="Frozen B0")
    ax_e.fill(angles, v_b0, color=C_GRAY, alpha=0.14)
    ax_e.plot(angles, v_st, color=C_BLUE, lw=1.65, marker="o", ms=4.2, label="Static / CLS*")
    ax_e.fill(angles, v_st, color=C_BLUE, alpha=0.14)
    ax_e.plot(angles, v_tt, color=C_GREEN, lw=2.1, marker="D", ms=4.8, label="+ ActionTTA")
    ax_e.fill(angles, v_tt, color=C_GREEN, alpha=0.20)
    ax_e.set_xticks(angles[:-1])
    ax_e.set_xticklabels([r[0] for r in radar_specs], fontsize=7.6, fontweight="bold", color="#1F2937")
    ax_e.tick_params(axis="x", pad=11)
    ax_e.set_title("(e) Four-Domain OOD Profile (%)", fontsize=10.0, fontweight="bold", color="#111827", pad=24)
    ax_e.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=True,
                facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.2, handlelength=1.4, columnspacing=0.8)

    # ================= (f) NEW! OriginPro Diverging Paired Win / Loss Bar Chart =================
    wl_specs = [
        ("Push-T · Gain*",       e25["Unseen_Actuator_Gain_Drift"]["paired"]["B0-HierPatchObserver-AlwaysActionTTA vs B0"]),
        ("Push-T · Vis+Gain*",   e25["Unseen_Visual_Plus_Dyn"]["paired"]["B0-HierPatchObserver-AlwaysActionTTA vs B0"]),
        ("Reacher · Gain",       tr["Reacher"]["Unseen_Gain_Drift"]["paired"]["PAG-MPC-ActionTTA vs PAG-MPC-Static"]),
        ("Reacher · Vis+Gain",   tr["Reacher"]["Unseen_Visual_Plus_Dyn"]["paired"]["PAG-MPC-ActionTTA vs PAG-MPC-Static"]),
        ("Reacher · Rot 45°",    tr["Reacher"]["Unseen_Action_Rotation_45deg"]["paired"]["PAG-MPC-ActionTTA vs PAG-MPC-Static"]),
        ("Two-Room · Gain",      tr["TwoRoom"]["Unseen_Gain_Drift"]["paired"]["PAG-MPC-ActionTTA vs PAG-MPC-Static"]),
        ("Two-Room · Rot 45°",   tr["TwoRoom"]["Unseen_Action_Rotation_45deg"]["paired"]["PAG-MPC-ActionTTA vs PAG-MPC-Static"]),
        ("Cube · 3D Gain",       cb["Unseen_3D_Arm_Gain_Drift"]["paired"]["HierPatch-WM-GatedActionTTA vs HierPatchDyn-Static"]),
        ("Cube · 45° XY Rot",    cb["Unseen_3D_XY_Rotation_45deg"]["paired"]["HierPatch-WM-GatedActionTTA vs HierPatchDyn-Static"]),
    ]
    yf = np.arange(len(wl_specs))[::-1]
    wins = [r.get("wins", r.get("win")) for _, r in wl_specs]
    losses = [r.get("losses", r.get("loss")) for _, r in wl_specs]

    ax_f.axvline(0, color="#1F2937", lw=1.1, zorder=4)
    ax_f.barh(yf, wins, height=0.62, color=C_GREEN, edgecolor=C_GREEN_E, lw=0.75, label="Rescued (+Win)", zorder=3)
    ax_f.barh(yf, [-l for l in losses], height=0.62, color=C_CORAL, edgecolor=C_CORAL_E, lw=0.75, label="Lost (−Loss)", zorder=3)
    for yi, wv, lv in zip(yf, wins, losses):
        ax_f.text(wv + 0.7, yi, f"+{wv}", va="center", ha="left", fontsize=7.6, fontweight="bold", color=C_GREEN_E)
        if lv > 0:
            ax_f.text(-lv - 0.7, yi, f"−{lv}", va="center", ha="right", fontsize=7.4, fontweight="bold", color=C_CORAL_E)
        else:
            ax_f.text(-0.7, yi, "0", va="center", ha="right", fontsize=7.0, color="#64748B")

    ax_f.set_yticks(yf)
    ax_f.set_yticklabels([lbl for lbl, _ in wl_specs], fontsize=8.2, fontweight="bold", color="#1F2937")
    ax_f.set_xlim(-8.5, 32.5)
    ax_f.xaxis.set_major_locator(MultipleLocator(5))
    ax_f.set_xlabel("Paired Discordant Roots (−Loss / +Win)", fontsize=8.8, fontweight="bold", color="#1F2937")
    ax_f.set_title("(f) Paired Rescue vs. Regression Asymmetry", fontsize=10.0, fontweight="bold", color="#111827", pad=8)
    style_origin_axes(ax_f, y_minor=2, x_top=True, grid_axis="x")
    ax_f.tick_params(axis="y", right=False)
    ax_f.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
                framealpha=0.96, fontsize=7.2, handlelength=1.2)

    # ================= (g) NEW! OriginPro Closed-Loop Rollout Latency Under Shift =================
    # Directly read from sealed Expert25 & Reacher recomputed.json!
    lat_items = [
        ("Push-T\nClean",    e25_full["Clean"]["arms"]["B0"]["median_rollout"],
                             e25_full["Clean"]["arms"]["B0-HierPatchObserver-AlwaysActionTTA"]["median_rollout"],
                             e25_full["Clean"]["arms"]["B0-HierPatchObserver-AlwaysActionTTA"]["median_adapt"]),
        ("Push-T\nGain",     e25_full["Unseen_Actuator_Gain_Drift"]["arms"]["B0"]["median_rollout"],
                             e25_full["Unseen_Actuator_Gain_Drift"]["arms"]["B0-HierPatchObserver-AlwaysActionTTA"]["median_rollout"],
                             e25_full["Unseen_Actuator_Gain_Drift"]["arms"]["B0-HierPatchObserver-AlwaysActionTTA"]["median_adapt"]),
        ("Push-T\nVis+Gain", e25_full["Unseen_Visual_Plus_Dyn"]["arms"]["B0"]["median_rollout"],
                             e25_full["Unseen_Visual_Plus_Dyn"]["arms"]["B0-HierPatchObserver-AlwaysActionTTA"]["median_rollout"],
                             e25_full["Unseen_Visual_Plus_Dyn"]["arms"]["B0-HierPatchObserver-AlwaysActionTTA"]["median_adapt"]),
        ("Reacher\nGain",    tr["Reacher"]["Unseen_Gain_Drift"]["arms"]["PAG-MPC-Static"]["median_latency_s"],
                             tr["Reacher"]["Unseen_Gain_Drift"]["arms"]["PAG-MPC-ActionTTA"]["median_latency_s"],
                             tr["Reacher"]["Unseen_Gain_Drift"]["arms"]["PAG-MPC-ActionTTA"]["median_observer_and_fit_s"]),
        ("Reacher\nVis+Gain",tr["Reacher"]["Unseen_Visual_Plus_Dyn"]["arms"]["PAG-MPC-Static"]["median_latency_s"],
                             tr["Reacher"]["Unseen_Visual_Plus_Dyn"]["arms"]["PAG-MPC-ActionTTA"]["median_latency_s"],
                             tr["Reacher"]["Unseen_Visual_Plus_Dyn"]["arms"]["PAG-MPC-ActionTTA"]["median_observer_and_fit_s"]),
    ]
    xg = np.arange(len(lat_items)); wg = 0.34
    base_l = [it[1] for it in lat_items]
    tta_l  = [it[2] for it in lat_items]
    adapt_l = [it[3] for it in lat_items]
    plan_l = [t - a for t, a in zip(tta_l, adapt_l)]

    ax_g.bar(xg - wg/2, base_l, width=wg*0.92, color=C_BLUE, edgecolor=C_BLUE_E, lw=0.75, label="Static / Frozen B0", zorder=3)
    # Stacked ActionTTA bar: green MPC planning + warm amber online fit slice!
    ax_g.bar(xg + wg/2, plan_l, width=wg*0.92, color=C_GREEN, edgecolor=C_GREEN_E, lw=0.75, label="+ ActionTTA (plan)", zorder=3)
    ax_g.bar(xg + wg/2, adapt_l, bottom=plan_l, width=wg*0.92, color=C_AMBER, edgecolor=C_AMBER_E, lw=0.75, label="+ ActionTTA (fit φ)", zorder=3)

    for i, (bl, tl) in enumerate(zip(base_l, tta_l)):
        ax_g.text(xg[i] - wg/2, bl + 0.07, f"{bl:.2f}", ha="center", va="bottom", fontsize=7.0, color="#1F2937")
        ax_g.text(xg[i] + wg/2, tl + 0.07, f"{tl:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_GREEN_E)
        if tl < bl:
            pct = 100.0 * (tl - bl) / bl
            ax_g.annotate(f"{pct:.0f}%", xy=(xg[i] + wg/2, tl + 0.25), ha="center", va="bottom",
                          fontsize=7.3, fontweight="bold", color=C_GREEN_E)

    ax_g.set_xticks(xg)
    ax_g.set_xticklabels([it[0] for it in lat_items], fontsize=8.2, fontweight="bold")
    ax_g.set_ylim(0, 3.85)
    ax_g.yaxis.set_major_locator(MultipleLocator(0.5))
    ax_g.set_ylabel("Median Episode Rollout Time (s)", fontsize=8.8, fontweight="bold", color="#1F2937")
    ax_g.set_title("(g) Wall-Clock Latency via Earlier Goal Hit", fontsize=10.0, fontweight="bold", color="#111827", pad=8)
    style_origin_axes(ax_g, y_minor=2, x_top=False, grid_axis="y")
    ax_g.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
                framealpha=0.96, fontsize=6.8, handlelength=1.1, borderpad=0.32, labelspacing=0.22)

    fig.text(0.5, 0.014,
             "All counts, paired outcomes, and median rollout latencies computed programmatically from sealed ledgers. "
             "*In (e), Push-T blue curve plots B0+CLS TTA; in (f), * denotes pre-registered confirmatory Holm-4 contrasts (Tables II, IV, V report full 95% CIs).",
             ha="center", va="bottom", fontsize=7.4, style="italic", color="#475569")


    fig.savefig(OUT / "fig4_four_domain_results.pdf", dpi=300)
    fig.savefig(OUT / "fig4_four_domain_results.png", dpi=240)
    plt.close(fig)
    print("Upgraded 7-panel OriginPro Figure 2 OK!")

if __name__ == "__main__":
    build_origin_figure2()
