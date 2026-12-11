# ActCal: Scoring-Side Action Calibration for Frozen Visual MPC

Official core modules, locked protocols, and CPU readout-verification scripts for:

> **ActCal: Scoring-Side Action Calibration for Frozen Visual MPC**  
> JianKai Zeng

---

## Overview

**ActCal** calibrates how a frozen visual world model scores candidate actions at test time—requiring **zero offline retraining**, **no privileged simulator state**, and **no explicit matrix inversion $(I + \Delta W)^{-1}$**.

At each five-command replanning boundary, a frozen observer (a $16\times 16 \leftrightarrow 8\times 8$ hierarchical spatial patch predictor or the official LeWorldModel CLS predictor) uses **observed RGB transitions** and **logged nominal commands** to fit only a bounded episode-local affine residual:

$$T_\phi(u) = \operatorname{clip}\!\big((I + \Delta W)\,u + \Delta b,\,-1,\,1\big), \qquad |\phi| = d^2 + d \in \{6,\,30\}.$$

Here $[-1, 1]$ bounds the output of the scoring map $T_\phi$ (not nominal commands across all domains). Candidate sequences proposed by frozen CEM are scored through $T_\phi(U)$ inside the frozen world model, while the selected nominal command $u^\star$ is executed **unmodified** in the environment. At episode end, $\phi$ is hard-reset byte-for-byte to zero.

---

## Reproducibility Scope (Three Distinct Tiers)

1. **Public readout verification & figure regeneration (this repository):** Verifies all 178 reported paired contrasts, 4 Holm step-down families, conservative 95% Clopper–Pearson intervals, and 6 matched affine medians directly from `paper_reproduce/data/paired_readout.json`, and regenerates vector PDF figures under `paper_reproduce/outputs/`.
2. **Local raw-ledger recomputation (archival manuscript bundle):** Re-aggregates all counts, intervals, and SHA-256 frozen-tensor checks from the 6,360 sealed per-episode JSONL records without modifying original experiment runs.
3. **Full closed-loop simulator re-execution (external setup required):** Re-running live rollouts from scratch is not bundled here; it requires installing external [LeWorldModel](https://arxiv.org/abs/2603.19312) (`stable-worldmodel`) checkpoints, raw datasets (Push-T, Two-Room, DMC Reacher, OGBench Cube), and domain simulator harnesses, then attaching `ActionInterfaceResidual` + `OnlineInterfaceCalibrator` via `scoring_only()` under `protocols/*.json`.

---

## Repository Structure

```text
actcal-lewm/
├── actcal_lewm/
│   ├── interface.py          # ActionInterfaceResidual (2D 6p / 5D 30p), scoring_only(), SHA-256 frozen guards
│   ├── calibration.py        # OnlineInterfaceCalibrator: q_99 impulse guard, q_95 pair gate, 25-step projected Adam
│   └── perturbations.py      # Experimenter-side test-time shift operators (Table VI specifications)
├── protocols/
│   ├── pusht_expert25.json   # Internally locked Push-T Expert25 confirmatory protocol (n=64, Holm-4 / Holm-15)
│   ├── tworoom_reacher.json  # Exploratory Two-Room & Reacher transfer protocol (n=50 each, 6p CLS)
│   └── cube_step3b.json      # Exploratory OGBench Cube Off-50 protocol (n=50, 30p Gated / Always)
├── paper_reproduce/
│   ├── data/                 # Published paired readouts and timing summaries
│   ├── verify_tables.py      # Independent CPU verification of exact McNemar, Holm, and conservative 95% CIs
│   ├── build_fig2_fig3_flowcharts.py
│   ├── build_fig4_results.py
│   ├── build_fig5_affine.py
│   └── reproduce_all.py      # Single-command readout verification & figure regeneration
└── tests/
    ├── test_actcal_lewm.py                 # PyTorch CPU unit & held-out synthetic calibration tests
    └── test_perturbations_and_protocols.py # Pure-NumPy shift-matrix, norm-cap, and protocol JSON tests
```

---

## Quick Start

### 1. Environment Setup
```bash
pip install -r requirements.txt
```

### 2. Run Unit & Synthetic Calibration Tests
Verifies bit-for-bit bypass before first fit, 2D/5D norm projection caps (including that 2D $\pm 45^\circ$ exceeds the $0.80$ cap while $0.85 R(25^\circ)$ lies strictly inside), byte-for-byte zero reset, frozen-backbone SHA-256 immutability, `scoring_only` isolation, surprise-guard impulse flushing, and held-out synthetic gain-drift recovery (verified **8/8 passing, 0 skipped** on Python 3.12 + `torch 2.7.1+cpu`; on PyTorch-free CPU hosts, the 4 pure-NumPy tests run while the 4 PyTorch tests are skipped):
```bash
python -m unittest discover -s tests -v
```

### 3. Verify Published Readouts & Regenerate Vector Figures (CPU-Only)
```bash
python paper_reproduce/reproduce_all.py
```

---

## Main Empirical Summary (Verified from Published Readouts)

| Domain | Tier | Comparator | Clean | Gain Drift | Visual + Gain | $\pm 45^\circ$ Rot |
|---|---|---|---:|---:|---:|---:|
| **Push-T Expert25** ($n=64$, 6p) | Confirmatory (internally locked) | B0 $\to$ B0 + Patch System | 59 $\to$ 57 | **32 $\to$ 53** ($p_{\text{Holm4}}=2.29\times 10^{-5}$) | **32 $\to$ 50** ($p_{\text{Holm4}}=3.63\times 10^{-4}$) | 41 $\to$ 42 |
| **Reacher** ($n=50$, 6p) | Exploratory | PAG-MPC Static $\to$ +ActionTTA | 50 $\to$ 50 | **24 $\to$ 50**$^\dagger$ ($p=2.98\times 10^{-8}$) | **24 $\to$ 50**$^\dagger$ ($p=2.98\times 10^{-8}$) | 28 $\to$ 35 |
| **Two-Room** ($n=50$, 6p) | Exploratory | PAG-MPC Static $\to$ +ActionTTA | 49 $\to$ 49 | 46 $\to$ 50 ($p=0.125$) | 46 $\to$ 49 ($p=0.375$) | 42 $\to$ 45 |
| **OGBench Cube** ($n=50$, 30p) | Exploratory | Patch Static $\to$ Gated / Always | 43 $\to$ 43 / 42 | **33 $\to$ 39 / 39** ($p=0.03125$) | 28 $\to$ 30 / 31 | 37 $\to$ 41 / 38 |

$^\dagger$ In Reacher, both gain-shift conditions rescue the identical 26 of 50 assigned roots. Two-Room, Cube, impulse, and rotation contrasts have conservative pointwise 95% intervals spanning zero and remain inconclusive.

## License

Released under the [MIT License](LICENSE).
