# Parameter-Efficient Fourier Neural Operators for Aerodynamic Flow Field Prediction (SAROD 2026 & v2)

[![CI](https://github.com/blaze505050/parameter-efficient-fno-aerodynamics/actions/workflows/ci.yml/badge.svg)](https://github.com/blaze505050/parameter-efficient-fno-aerodynamics/actions/workflows/ci.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-ee4c2c)](#quick-start)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Parity-%3C1e--7-brightgreen)](#upgrade-d--local-cpu--onnx-deployment-benchmarks)
[![Colab T4](https://img.shields.io/badge/Google%20Colab-Free%20T4%20GPU-F9AB00)](#google-colab-free-tier-t4-gpu-4-notebook-pipeline)

Clean, reproducible PyTorch repository accompanying the accepted **SAROD 2026** paper (*"Parameter-Efficient Fourier Neural Operators for Aerodynamic Flow Field Prediction"*) together with modular **v2 Extensions (Tiers 1–4)** built to execute end-to-end on Google Colab Free-Tier (T4 GPU):

1. **Tier 1 — Scientific Rigor (`src/models/baselines.py`, `src/evaluation/statistics.py`, `src/experiments/ablations.py`):**
   - Equal-budget `ShrunkDenseFNO` (~10k and ~56.5k params), structural ablations (`PureTuckerFNO`, `PureLocalConvFNO`), classical `PODSurrogate` (`POD-GP` / `POD-RBF`), `SobolevSpectralLoss` ($H^1$ + high-wavenumber regularization), train+test $\mu \pm \sigma$, 10,000-resample bootstrap 95% CIs, and Holm–Bonferroni corrected Wilcoxon tests.
2. **Tier 2 — Technical & Aerodynamic Depth (`src/upgrades/`, `src/aerodynamics/`, `src/evaluation/`):**
   - **Upgrade A (`DualHeadSurfaceDecoder` + `SkinFrictionHead`):** Queries latent FNO features at the 512 closed-TE NACA0012 wall faces via `grid_sample` + multi-scale leading-edge encodings + boundary-layer skin-friction $C_f(s) \to C_{d,f}$ so total drag $C_d = C_{d,p} + C_{d,f}$.
   - **Upgrade B (`StreamfunctionHead` + `PhysicsInformedLoss`):** Derives $(u, v) = (\partial\psi/\partial y, -\partial\psi/\partial x)$ so discrete divergence $\nabla\cdot\mathbf{u} = 0$ holds identically ($< 10^{-5}$), paired with Bernoulli & Kutta constraints.
   - **Upgrade C (`DifferentiableTrimOptimizer` + `DifferentiableShapeOptimizer`):** Wing + horizontal tail-plane static margin & exact 2×2 autograd Newton–Raphson trim, plus differentiable NACA 4-digit $(m, p, t, \alpha)$ shape optimization.
   - **UQ & Cross-Solver Validation (`DeepEnsembleUQ`, `cross_solver.py`):** Multi-seed $\pm 2\sigma$ uncertainty bands, empirical 95% coverage / NLL calibration, and SU2 (`su2_adjoint_verify.cfg`) grid alignment.
3. **Tier 3 — Production Engineering & Latency Recovery (`src/deployment/cuda_and_edge.py`, `src/cli.py`, `src/mcp_server/`):**
   - Pre-contracted `FusedInferenceWrapper` eliminating multi-einsum launch fragmentation, CUDA Graph capture, TorchScript & `torch.compile`, INT8/FP16 SRAM budget checks, `sarod-fno` CLI, and `AeroForge` MCP server.
4. **Tier 4 — Reproducibility, Docs & Portfolio Release (`docs/`, `CITATION.cff`, `hf_space_bundle/`):**
   - Automated `scripts/reproduce_all.py`, Model Card, Dataset Card, One-Page Executive Summary, paper errata & journal roadmap (`docs/PAPER_ERRATA_AND_JOURNAL_PLAN.md`), and upgraded Gradio Hugging Face Space bundle.

---

## Attribution & Honest Boundary Notice

To preserve strict scientific integrity:
- **Verified SAROD 2026 Published Paper Baseline:** The 150-case OpenFOAM (`simpleFoam`, Spalart–Allmaras, 283,400-cell 6-block C-grid) NACA0012 dataset (`105 train / 45 test`, `84 train / 66 extrapolation`), the exact architectures (`Dense FNO` `1,332,977`, `Hybrid-Tucker FNO` `56,513`, `SPARK-FNO` `9,969`), Table 4 physics checks, and the published metrics in the table below come directly from the accepted SAROD 2026 conference paper.
- **Independent `fno_project_v2` Extensions:** Equal-budget baselines, POD-GP/RBF, `SobolevSpectralLoss`, Upgrades A–D (`SkinFrictionHead`, `StreamfunctionHead`, `WingTailGeometry`, `DifferentiableShapeOptimizer`, `FusedInferenceWrapper`, CUDA Graphs), `DeepEnsembleUQ`, and the `AeroForge` MCP server are new v2 research/engineering additions built *after* the SAROD 2026 submission. No v2 accuracy metrics are fabricated in this repository—empirical v2 numbers are populated dynamically into JSON logs only when executed in Google Colab.

---

## Architecture Overview

```mermaid
flowchart LR
    IN["5-Ch Input (128x128)<br/>x, y, SDF, alpha, Re"] --> LIFT["Conv 1x1 Lift<br/>5 -> 24 ch"]
    LIFT --> PAD["8-Cell Zero Pad<br/>(136x136)"]
    PAD --> FL["4x Fourier Layers (24x12 modes, GELU)<br/>Dense / Hybrid-Tucker (8,8,8,6)+CNN / SPARK (r=4,P=3)"]
    FL --> CROP["Crop -> (128x128)<br/>Latent Features (24 ch)"]
    CROP --> PROJ["Pointwise Proj<br/>24 -> 128 -> Cp"]
    CROP --> UPGA["Upgrade A: DualHeadSurfaceDecoder + SkinFrictionHead<br/>512 Wall Faces -> Cp_surf, Cf_surf, Cl, Cd, Cm_c/4"]
    CROP --> UPGB["Upgrade B: StreamfunctionHead (psi)<br/>u = dpsi/dy, v = -dpsi/dx (div u = 0)"]
    PROJ --> UPGC["Upgrade C: Frozen Autograd<br/>Newton Wing-Tail Trim & NACA4 Shape Opt"]
    UPGA --> UPGC
    PROJ --> UPGD["Upgrade D: Fused Contractions & Real-DFT ONNX<br/>CUDA Graphs / TorchScript / ORT CPU / INT8"]
```

---

## Verified SAROD 2026 Baseline Benchmarks *(Published Paper Results)*

Dataset: 150 OpenFOAM (`simpleFoam`, SIMPLEC, Spalart–Allmaras) NACA0012 simulations on a 283,400-cell 6-block C-grid ($y^+ < 0.94$), interpolated to $128 \times 128$ on $x/c \in [-0.5, 1.5], y/c \in [-0.6, 0.6]$, split **105 train / 45 unseen test**, trained 1000 epochs (AdamW, OneCycleLR peak $2\times 10^{-3}$, batch size 8, 3 seeds, A100 GPU).

| Model | Params *(Verified Exact)* | Paper Memory | Paper $C_p$ Rel. $L_2$ (%) | Paper $\Delta C_l$ MAE $\times 10^3$ | Paper $R^2(C_l)$ | Paper GPU / CPU (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense FNO** | `1,332,977` (1×) | 5.3 MB | 0.26 [0.19, 0.35] | 0.98 [0.54, 1.62] | 0.99997 | 2.4 / 40 |
| **Hybrid-Tucker FNO** | `56,513` (24×) | 226 kB | 0.35 [0.29, 0.44] | 0.95 [0.53, 1.57] | 0.99997 | 4.3 / 54 |
| **SPARK-FNO** | `9,969` (134×) | 40 kB | 0.88 [0.79, 0.99] | 1.97 [1.40, 2.64] | 0.99993 | 4.5 / 33 |

---

## Upgrade D — Local CPU & ONNX Deployment Benchmarks *(Earlier Baseline Measurement)*

Previously measured on single-thread local CPU (`1 x 5 x 128 x 128` FP32 input) via `scripts/benchmark_deploy.py` (Tier 3 `FusedInferenceWrapper` and T4 CUDA Graph benchmarks run in Notebook 4):

| Model | Params | Param Mem (kB) | ONNX Size (kB) | PyTorch FP32 (ms) | Dynamic INT8 (ms) | ONNX Runtime CPU (ms) | ONNX Max Abs Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense FNO** | `1,332,977` | 5,206.94 | 5,277.36 | 123.00 | 129.73 | **51.29** *(2.40×)* | `7.45e-08` |
| **Hybrid-Tucker FNO** | `56,513` | 220.75 | 318.90 | 109.64 | 109.66 | **95.75** *(1.15×)* | `7.82e-08` |
| **SPARK-FNO** | `9,969` | 41.19 | 137.28 | 108.82 | 94.75 | **49.78** *(2.19×)* | `8.20e-08` |

---

## Google Colab Free-Tier (T4 GPU) 4-Notebook Pipeline

All heavy compute runs in 4 modular, crash-proof notebooks under `notebooks/` with atomic Drive checkpointing (`tmp -> os.replace + os.sync`) and a `MODE = "FAST_VERIFY"` (~5 min smoke check) vs. `MODE = "FULL_PAPER"` toggle (no ParaView required):

| Stage | Notebook | Scope (Tiers 1–4) | Colab Launcher |
| :---: | :--- | :--- | :--- |
| **1** | [`01_OpenFOAM_SU2_and_Data_Pipeline_Colab.ipynb`](notebooks/01_OpenFOAM_SU2_and_Data_Pipeline_Colab.ipynb) | Drive `.npz` audit, SU2 cross-solver alignment (`resample_su2_field_to_sarod_grid`), AirfRANS builder, live OpenFOAM `simpleFoam` NACA0012 case, PyVista/Plotly/GIF visualization | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blaze505050/parameter-efficient-fno-aerodynamics/blob/main/notebooks/01_OpenFOAM_SU2_and_Data_Pipeline_Colab.ipynb) |
| **2** | [`02_Tier1_Rigor_Baselines_Ablations_Colab.ipynb`](notebooks/02_Tier1_Rigor_Baselines_Ablations_Colab.ipynb) | Equal-budget `ShrunkDenseFNO`, `PureTuckerFNO`, `PureLocalConvFNO`, `POD-GP`/`POD-RBF`, `SobolevSpectralLoss`, multi-seed AMP-safe T4 training, 10k bootstrap CIs, Holm–Bonferroni Wilcoxon tests, Pareto frontiers | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blaze505050/parameter-efficient-fno-aerodynamics/blob/main/notebooks/02_Tier1_Rigor_Baselines_Ablations_Colab.ipynb) |
| **3** | [`03_Tier2_Physics_Loads_UQ_and_Trim_Colab.ipynb`](notebooks/03_Tier2_Physics_Loads_UQ_and_Trim_Colab.ipynb) | Upgrades A+B (`DualHeadSurfaceDecoder` + `SkinFrictionHead` + `StreamfunctionHead`), Table 4 physics audit ($\nabla\cdot\mathbf{u}<10^{-5}$), `DeepEnsembleUQ` ($\pm 2\sigma$ coverage/NLL), 2×2 Newton wing-tail trim, NACA 4-digit differentiable shape optimization | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blaze505050/parameter-efficient-fno-aerodynamics/blob/main/notebooks/03_Tier2_Physics_Loads_UQ_and_Trim_Colab.ipynb) |
| **4** | [`04_Tier3_Latency_EdgeDeploy_and_Portfolio_Colab.ipynb`](notebooks/04_Tier3_Latency_EdgeDeploy_and_Portfolio_Colab.ipynb) | `FusedInferenceWrapper` contraction fusion, CUDA Graphs, TorchScript, `torch.compile`, ORT/INT8/SRAM edge checks, `scripts/reproduce_all.py` LaTeX tables, updated `hf_space_bundle/` & `PORTFOLIO_METRICS_REPORT.md` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blaze505050/parameter-efficient-fno-aerodynamics/blob/main/notebooks/04_Tier3_Latency_EdgeDeploy_and_Portfolio_Colab.ipynb) |

```mermaid
flowchart LR
    NB1["Notebook 1: CFD & SU2 Data<br/>Drive .npz / SU2 Align / OpenFOAM"] --> NB2["Notebook 2: Tier 1 Rigor<br/>Shrunk Dense / POD-GP / Ablations"]
    NB2 --> NB3["Notebook 3: Tier 2 Physics & UQ<br/>Loads + Streamfn + UQ + Trim/Shape"]
    NB3 --> NB4["Notebook 4: Tier 3 & 4 Release<br/>Fused CUDA Graphs + Reproduce + HF Space"]
```

---

## Repository Structure

```text
fno_project_v2/
├── .github/workflows/ci.yml        # GitHub Actions: ruff, mypy, sarod-fno verify-params, pytest
├── .gitignore
├── AUDIT_REPORT.md                 # Recursive Drive audit, code-vs-paper diff, data readiness
├── CITATION.cff                    # Machine-readable academic citation metadata
├── README.md
├── pyproject.toml                  # Editable package metadata, `sarod-fno` CLI, ruff & mypy config
├── requirements.txt
├── requirements-lock.txt           # Pinned Colab-compatible reproducibility lockfile
├── app.py                          # Interactive Streamlit app (POD-GP comparison, UQ bands, Newton trim)
├── configs/
│   ├── sarod_baseline.yaml         # Exact SAROD 2026 baseline config
│   ├── sarod_v2_upgrades.yaml      # Toggleable Upgrades A + B + Physics-Informed Loss + SkinFriction
│   └── su2_adjoint_verify.cfg      # SU2 RANS + discrete adjoint verification template
├── docs/
│   ├── DATASET_CARD.md             # 150-case NACA0012 OpenFOAM dataset specification
│   ├── MODEL_CARD.md               # Dense, Hybrid-Tucker, SPARK & v2 intended uses / limits
│   ├── ONE_PAGE_SUMMARY.md         # Executive engineering summary
│   ├── PAPER_ERRATA_AND_JOURNAL_PLAN.md  # 7 surgical paper errata + journal/arXiv expansion plan
│   └── RESUME_BULLETS_TEMPLATE.md  # Recruiter-ready bullet templates wired to verified/placeholder slots
├── hf_space_bundle/
│   ├── app.py                      # Standalone Gradio HF Space demo (FNO + POD-GP + Trim + UQ + latency)
│   └── requirements.txt
├── notebooks/
│   ├── 01_OpenFOAM_SU2_and_Data_Pipeline_Colab.ipynb
│   ├── 02_Tier1_Rigor_Baselines_Ablations_Colab.ipynb
│   ├── 03_Tier2_Physics_Loads_UQ_and_Trim_Colab.ipynb
│   ├── 04_Tier3_Latency_EdgeDeploy_and_Portfolio_Colab.ipynb
│   └── archive/                    # Superseded v1 Colab notebooks preserved for reference
├── scripts/
│   ├── bench_edge_device.py        # Standalone SBC / CPU / ORT / SRAM latency probe
│   ├── benchmark_deploy.py         # Upgrade D ONNX/INT8/CPU latency profiler
│   ├── reproduce_all.py            # Deterministic log-to-LaTeX table & figure regenerator
│   ├── sync_to_drive.py            # Non-destructive sync helper to My Drive/fno_project/fno_project_v2
│   └── train.py                    # CLI trainer (baseline or v2 upgrades)
├── src/
│   ├── cli.py                      # `sarod-fno` CLI (`info`, `verify-params`, `reproduce`, `trim`, `export-onnx`, `serve-mcp`)
│   ├── config.py
│   ├── aerodynamics/
│   │   ├── geometry.py             # Closed-TE NACA0012, SDF, 512-face Cl/Cdp/Cm_{c/4} integration
│   │   ├── naca_parametric.py      # Differentiable NACA 4-digit (m, p, t) nodes, curvature, SDF
│   │   └── wing_tail.py            # Wing + horizontal tailplane loads & static margin
│   ├── data/
│   │   ├── dataset.py              # Lazy loader + exact 105/45 & 84/66 extrapolation splits
│   │   └── synthetic.py            # Analytical NACA0012 verification generator
│   ├── deployment/
│   │   ├── benchmark.py            # Real-DFT ONNX export, parity check, ORT/INT8/compile bench
│   │   └── cuda_and_edge.py        # FusedInferenceWrapper, CUDA Graph, TorchScript, SRAM checks
│   ├── evaluation/
│   │   ├── cross_solver.py         # SU2-to-SAROD grid alignment & cross-solver discrepancy
│   │   ├── statistics.py           # Seed summary, 10k bootstrap CIs, Holm-Bonferroni Wilcoxon
│   │   └── uncertainty.py          # DeepEnsembleUQ (+-2 sigma) & coverage/NLL calibration
│   ├── experiments/
│   │   └── ablations.py            # 3x3 physics-loss ablation grid & Pareto frontier plots
│   ├── mcp_server/
│   │   └── server.py               # AeroForge MCP server (`infer_surrogate`, `solve_wing_tail_trim`, `audit_flow_physics`)
│   ├── models/
│   │   ├── baselines.py            # ShrunkDenseFNO, PureTuckerFNO, PureLocalConvFNO, PODSurrogate
│   │   ├── fno.py                  # Exact SAROD 2026 backbone (1,332,977 / 56,513 / 9,969)
│   │   ├── fno_v2.py               # Modular v2 wrapper composing Upgrades A, B & SkinFrictionHead
│   │   └── spectral_layers.py      # Dense, Hybrid-Tucker (8,8,8,6), SPARK (r=4, P=3), AMP-safe FFT
│   ├── physics/checks.py           # SAROD Table 4 consistency suite & discrete divergence
│   ├── training/trainer.py         # AdamW + OneCycleLR + atomic checkpointing + CIs
│   └── upgrades/
│       ├── inverse_design.py       # DifferentiableTrimOptimizer (2x2 Newton) & DifferentiableShapeOptimizer
│       ├── physics_loss.py         # PhysicsInformedLoss (continuity, Bernoulli, Kutta, surface)
│       ├── skin_friction_head.py   # SkinFrictionHead (Cf(s) -> Cd,f)
│       ├── spectral_regularization.py # SobolevSpectralLoss (H1 + spectral roll-off)
│       ├── streamfunction.py       # Upgrade B: Divergence-free StreamfunctionHead
│       └── surface_head.py         # Upgrade A: DualHeadSurfaceDecoder + curvilinear BL query
└── tests/
    └── test_sarod_v2.py            # Automated CI unit verification suite (run via GitHub Actions / Colab)
```

---

## Quick Start (CI, CLI, MCP & Interactive Demos)

```bash
# 1. Install package cleanly in editable mode (for Colab / CI / workstation)
pip install -e ".[dev]"

# 2. Verify exact SAROD 2026 parameter counts and CLI info
sarod-fno verify-params
sarod-fno info

# 3. Run automated verification suite (run on CI / Colab; avoid heavy runs on low-spec laptops)
pytest tests/test_sarod_v2.py -v

# 4. Solve longitudinal wing-tail Newton trim via CLI
sarod-fno trim --variant hybrid_tucker --target-cl 0.65

# 5. Launch AeroForge MCP Server (FastMCP / JSON-RPC stdio fallback)
sarod-fno serve-mcp

# 6. Launch interactive Streamlit or standalone HF Space Gradio demo
streamlit run app.py
# or: python hf_space_bundle/app.py
```

---

## Verification & Reproducibility

- **CI Pipeline (`.github/workflows/ci.yml`):** Automatically runs `ruff`, `mypy`, `sarod-fno verify-params`, and `pytest tests/test_sarod_v2.py -v` on push/PR.
- **Google Colab Notebooks (`01` → `04`):** Execute full datasets, ablations, UQ ensembles, cross-solver SU2 checks, and fused CUDA Graph benchmarks cleanly on T4 GPU with atomic Google Drive resume, then run `scripts/reproduce_all.py` to generate camera-ready LaTeX tables and figures.
