# ActCal-LeWM: Test-Time Action-Interface Calibration for Frozen LeWorldModel

Official implementation and paper reproduction bundle for:

> **ActCal-LeWM: Test-Time Action-Interface Calibration for Frozen LeWorldModel**  
> JianKai Zeng

---

## Overview

**ActCal-LeWM** calibrates how a frozen visual world model interprets issued commands at test time—requiring **zero offline retraining**, **no privileged simulator state**, and **no explicit matrix inversion $(I + \Delta W)^{-1}$**.

At each five-command replanning boundary, a frozen observer (a $16\times 16 \leftrightarrow 8\times 8$ hierarchical spatial patch predictor or the official LeWorldModel CLS predictor) supplies a self-supervised prediction loss to fit only a bounded episode-local affine residual:

$$T_\phi(u) = \operatorname{clip}\!\big((I + \Delta W)\,u + \Delta b,\,-1,\,1\big), \qquad |\phi| = d^2 + d \in \{6,\,30\}.$$

Candidate action sequences proposed by frozen CEM are scored through $T_\phi(U)$ inside the frozen world model, while the selected nominal command $u^\star$ is executed **unmodified** in the environment. At episode end, $\phi$ is hard-reset byte-for-byte to zero.

---

## Repository Structure

```text
actcal-lewm/
├── actcal_lewm/
│   ├── interface.py          # ActionInterfaceResidual (2D 6p / 5D 30p), scoring_only(), SHA-256 frozen guards
│   ├── calibration.py        # OnlineInterfaceCalibrator: q_99 impulse guard, q_95 pair gate, 25-step projected Adam
│   └── perturbations.py      # Experimenter-side test-time shift operators (Table VI specifications)
├── protocols/
│   ├── pusht_expert25.json   # Locked Push-T Expert25 confirmatory protocol (n=64, Holm-4 / Holm-15)
│   ├── tworoom_reacher.json  # Exploratory Two-Room & Reacher transfer protocol (n=50 each, 6p CLS)
│   └── cube_step3b.json      # Exploratory OGBench Cube Off-50 protocol (n=50, 30p Gated / Always)
├── paper_reproduce/
│   ├── data/                 # Sealed machine-readable paired readouts (6,360 audited rows)
│   ├── verify_tables.py      # Independent CPU verification of exact McNemar, Holm, and conservative 95% CIs
│   ├── build_fig2_fig3_flowcharts.py
│   ├── build_fig4_results.py # Seven-panel four-domain quantitative overview (Figure 4)
│   ├── build_fig5_affine.py  # Matched per-root affine identification diagnostics (Figure 5)
│   └── reproduce_all.py      # Single-command reproduction of all verified tables & vector PDF figures
└── tests/
    └── test_actcal_lewm.py   # CPU unit & synthetic persistent-drift calibration tests
```

---

## Quick Start

### 1. Environment Setup
```bash
pip install -r requirements.txt
```

### 2. Run CPU Unit & Calibration Tests
Verifies bit-for-bit bypass before first fit, 2D/5D norm projection caps, byte-for-byte zero reset, frozen-backbone SHA-256 immutability, `scoring_only` isolation, surprise-guard impulse flushing, and synthetic persistent gain-drift recovery:
```bash
python -m unittest discover -s tests -v
```

### 3. Reproduce All Paper Statistics, Tables, and Vector Figures (CPU-Only)
Runs independent exact McNemar, Holm-4/Holm-15, conservative Clopper–Pearson 95% CI, and per-root affine median verification from the sealed readouts, and regenerates Figures 2, 3, 4, and 5 as vector PDFs under `paper_reproduce/outputs/`:
```bash
python paper_reproduce/reproduce_all.py
```

---

## Main Empirical Summary (Verified from Sealed Readouts)

| Domain | Tier | Comparator | Clean | Gain Drift | Visual + Gain | $\pm 45^\circ$ Rot |
|---|---|---|---:|---:|---:|---:|
| **Push-T Expert25** ($n=64$, 6p) | Confirmatory | B0 $\to$ B0 + HierPatch | 59 $\to$ 57 | **32 $\to$ 53** ($p_{\text{Holm4}}=2.29\times 10^{-5}$) | **32 $\to$ 50** ($p_{\text{Holm4}}=3.63\times 10^{-4}$) | 41 $\to$ 42 |
| **Reacher** ($n=50$, 6p) | Exploratory | PAG-MPC Static $\to$ +ActionTTA | 50 $\to$ 50 | **24 $\to$ 50** ($p=2.98\times 10^{-8}$) | **24 $\to$ 50** ($p=2.98\times 10^{-8}$) | 28 $\to$ 35 |
| **Two-Room** ($n=50$, 6p) | Exploratory | PAG-MPC Static $\to$ +ActionTTA | 49 $\to$ 49 | 46 $\to$ 50 ($p=0.125$) | 46 $\to$ 49 ($p=0.375$) | 42 $\to$ 45 |
| **OGBench Cube** ($n=50$, 30p) | Exploratory | Patch Static $\to$ Gated / Always | 43 $\to$ 43 / 42 | **33 $\to$ 39 / 39** ($p=0.03125$) | 28 $\to$ 30 / 31 | 37 $\to$ 41 / 38 |

> **Full Closed-Loop Simulator Runs:** To run live closed-loop rollouts from scratch, install the official [LeWorldModel](https://arxiv.org/abs/2603.19312) (`stable-worldmodel`) checkpoints and datasets (Push-T, Two-Room, DMC Reacher, OGBench Cube) and attach `ActionInterfaceResidual` + `OnlineInterfaceCalibrator` via `scoring_only()` following the locked parameters in `protocols/*.json`.

## License

Released under the [MIT License](LICENSE).
