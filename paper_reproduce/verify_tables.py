"""CPU-only independent verification of all paired contrasts, Holm families, CIs, and affine diagnostics."""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import beta as beta_dist


def exact_mcnemar_two_sided(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def clopper_pearson_two_sided(k: int, n: int, alpha: float = 0.025) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def conservative_paired_ci_pp(w: int, l: int, n: int) -> tuple[float, float]:
    lw, uw = clopper_pearson_two_sided(w, n, alpha=0.025)
    ll, ul = clopper_pearson_two_sided(l, n, alpha=0.025)
    lo = max(-1.0, lw - ul) * 100.0
    hi = min(1.0, uw - ll) * 100.0
    return lo, hi


def holm_step_down(pvals: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(ordered)
    out = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(ordered):
        adj = min(1.0, (m - idx) * p)
        running_max = max(running_max, adj)
        out[k] = running_max
    return out


def verify_paired_entry(c: dict, label: str) -> None:
    w, l = int(c["win"]), int(c["loss"])
    n = int(c["n"] if "n" in c else c["assigned"])
    p_rec = float(c["p_raw"] if "p_raw" in c else c["mcnemar_raw_p"])
    p_calc = exact_mcnemar_two_sided(w, l)
    assert abs(p_calc - p_rec) < 1e-12, f"p_raw mismatch on {label}: {p_calc} vs {p_rec}"
    diff_pp = (w - l) / n * 100.0
    assert abs(diff_pp - float(c["delta_pp"])) < 1e-9, f"delta_pp mismatch on {label}"
    lo, hi = conservative_paired_ci_pp(w, l, n)
    assert abs(lo - float(c["ci95_pp"][0])) < 1e-9, f"ci_lo mismatch on {label}"
    assert abs(hi - float(c["ci95_pp"][1])) < 1e-9, f"ci_hi mismatch on {label}"


def main() -> None:
    base = Path(__file__).resolve().parent
    out_dir = base / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads((base / "data" / "paired_readout.json").read_text())

    n_contrasts = 0
    n_affine = 0
    holm_buckets: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}

    for run_name, run_obj in data["runs"].items():
        if "conditions" in run_obj:
            for cond_name, cond_obj in run_obj["conditions"].items():
                for cname, cval in cond_obj.get("paired", {}).items():
                    verify_paired_entry(cval, f"{run_name}/{cond_name}/{cname}")
                    n_contrasts += 1
                    for hkey, hval in cval.get("p_holm", {}).items():
                        holm_buckets.setdefault((run_name, hkey), {})[f"{cond_name}::{cname}"] = (
                            float(cval["p_raw"]),
                            float(hval),
                        )
                ma = cond_obj.get("matched_affine")
                if ma:
                    md = float(np.median([r["matrix_error_patch_minus_cls"] for r in ma["per_root"]]))
                    bd = float(np.median([r["bias_error_patch_minus_cls"] for r in ma["per_root"]]))
                    assert abs(md - float(ma["median_matrix_error_patch_minus_cls"])) < 1e-12
                    assert abs(bd - float(ma["median_bias_error_patch_minus_cls"])) < 1e-12
                    n_affine += 1
        if "domains" in run_obj:
            for dom_name, dom_obj in run_obj["domains"].items():
                for cond_name, cond_obj in dom_obj.items():
                    for cname, cval in cond_obj.get("paired", {}).items():
                        verify_paired_entry(cval, f"{run_name}/{dom_name}/{cond_name}/{cname}")
                        n_contrasts += 1

    # Verify every Holm step-down family independently
    for (run_name, hkey), entries in holm_buckets.items():
        expected_m = int(data["runs"][run_name]["holm_families"][hkey])
        assert len(entries) == expected_m, f"Holm size mismatch for {run_name}/{hkey}: {len(entries)} vs {expected_m}"
        adj = holm_step_down({k: v[0] for k, v in entries.items()})
        for k, (_, recorded_h) in entries.items():
            assert abs(adj[k] - recorded_h) < 1e-12, f"Holm mismatch on {run_name}/{hkey}/{k}"

    # Emit clean Markdown summary of Tables II, IV, V
    lines = [
        "# Independently Verified Paper Tables (`ActCal-LeWM`)",
        "",
        f"- Verified assigned-root paired contrasts: **{n_contrasts}** (exact McNemar + conservative 95% Clopper-Pearson CIs, `< 1e-12` tolerance)",
        f"- Verified Holm-Bonferroni step-down families: **{len(holm_buckets)}**",
        f"- Verified matched per-root affine error summaries: **{n_affine}**",
        "",
        "## Table II: Push-T Expert25 Confirmatory (n = 64)",
        "| Condition | B0 | B0 + CLS | B0 + HierPatch | Patch vs B0 (W/L, p) |",
        "|---|---:|---:|---:|---|",
    ]
    e25 = data["runs"]["expert25"]["conditions"]
    for ck, lbl in [
        ("Clean", "Clean"),
        ("Unseen_Impulse", "Impulse"),
        ("Unseen_Actuator_Gain_Drift", "Gain drift"),
        ("Unseen_Visual_Plus_Dyn", "Visual + dynamics"),
        ("Unseen_Action_Rotation_45deg", "45 deg rotation"),
    ]:
        co = e25[ck]
        b0 = co["arms"]["B0"]["hits"]
        cls = co["arms"]["B0-CLS-AlwaysActionTTA"]["hits"]
        pat = co["arms"]["B0-HierPatchObserver-AlwaysActionTTA"]["hits"]
        cp = co["paired"]["B0-HierPatchObserver-AlwaysActionTTA vs B0"]
        if "p_holm_primary" in cp.get("p_holm", {}):
            pstr = f"Holm-4 p={cp['p_holm']['p_holm_primary']:.3e}"
        else:
            pstr = f"raw p={cp['p_raw']:.4f}"
        lines.append(f"| {lbl} | {b0}/64 | {cls}/64 | {pat}/64 | +{cp['win']}/-{cp['loss']} ({pstr}) |")

    lines += [
        "",
        "## Table IV: Exploratory Two-Room & Reacher Transfer (n = 50)",
        "| Domain | Condition | B0 | PAG-MPC Static | PAG + ActionTTA | ActionTTA vs Static (W/L, raw p) |",
        "|---|---|---:|---:|---:|---|",
    ]
    tr = data["runs"]["tworoom_reacher"]["domains"]
    for dom in ("TwoRoom", "Reacher"):
        for ck, co in tr[dom].items():
            b0 = co["arms"]["B0"]["hits"]
            st = co["arms"]["PAG-MPC-Static"]["hits"]
            tt = co["arms"]["PAG-MPC-ActionTTA"]["hits"]
            ct = co["paired"]["PAG-MPC-ActionTTA vs PAG-MPC-Static"]
            lines.append(f"| {dom} | {ck} | {b0}/50 | {st}/50 | {tt}/50 | +{ct['win']}/-{ct['loss']} (p={ct['mcnemar_raw_p']:.3e}) |")

    lines += [
        "",
        "## Table V: Exploratory OGBench Cube Off-50 Transfer (n = 50, 30p)",
        "| Condition | B0 | PAG-CLS | Patch Static | Gated TTA | Always TTA | Gated vs Static (W/L, raw p) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    cb = data["runs"]["cube_step3b"]["conditions"]
    for ck, co in cb.items():
        b0 = co["arms"]["B0"]["hits"]
        pc = co["arms"]["PAG_CLS"]["hits"]
        st = co["arms"]["HierPatchDyn-Static"]["hits"]
        gt = co["arms"]["HierPatch-WM-GatedActionTTA"]["hits"]
        al = co["arms"]["HierPatch-WM-AlwaysActionTTA"]["hits"]
        cg = co["paired"]["HierPatch-WM-GatedActionTTA vs HierPatchDyn-Static"]
        lines.append(f"| {ck} | {b0}/50 | {pc}/50 | {st}/50 | {gt}/50 | {al}/50 | +{cg['win']}/-{cg['loss']} (p={cg['p_raw']:.5f}) |")

    out_md = out_dir / "verified_tables.md"
    out_md.write_text("\n".join(lines) + "\n")
    print(f"VERIFIED_OK: {n_contrasts} contrasts, {len(holm_buckets)} Holm families, {n_affine} affine summaries -> {out_md}")


if __name__ == "__main__":
    main()
