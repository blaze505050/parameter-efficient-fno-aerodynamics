# Resume & Portfolio Bullets Template (Strictly Attributed)

> **Integrity Rule:** Keep confirmed SAROD 2026 team results cleanly separated from independent `fno_project_v2` extensions. Replace `[FILL FROM COLAB LOG]` placeholders ONLY with verified values generated in `PORTFOLIO_METRICS_REPORT.md` after running Notebooks 01–04 on Colab T4.

---

### Confirmed SAROD 2026 Team Research Baseline
*Co-authored with Dr. Arun Govind Neelan (SimuNetics) & Prof. Pradeep Kumar Seshadri (IIT Madras) — Accepted at SAROD 2026*

- Co-authored accepted SAROD 2026 paper comparing **Dense FNO** (`1.33M` params), **Hybrid-Tucker FNO** (`56.5k` params, **24× compression**), and **SPARK-FNO** (`10.0k` params, **134× compression**, **40 kB**) on a NASA-TMR-validated 150-case OpenFOAM (`simpleFoam`, Spalart-Allmaras) NACA0012 dataset ($\Delta C_l$ MAE $< 10^{-3}$, $0.26\%\text{--}0.88\%$ $C_p$ rel. $L_2$).
- Quantified physical consistency (Bernoulli bound, stagnation point, Kutta condition, discrete $\nabla \cdot \mathbf{u}$), extrapolation behavior ($\alpha > 10^\circ$, $Re = 1\text{--}6\times 10^6$), and the GPU/CPU kernel-fragmentation latency paradox.

---

### Independent v2 Engineering & Research Extensions (`fno_project_v2`)

- **Physics & Surface-Conforming Upgrades:** Engineered a PyTorch package (`sarod-fno-v2`) resolving the paper's key limitations by adding a 512-face `DualHeadSurfaceDecoder` + 1D `SkinFrictionHead` ($C_d = C_{d,p}+C_{d,f}$) and an exact divergence-free `StreamfunctionHead` ($\psi \to u, v$), cutting discrete continuity residuals from `12–25%` to **`< 1e-5`** (`[FILL FROM COLAB LOG: exact v2 Cl MAE / peak error]`).
- **Scientific Rigor & Ablations:** Built equal-budget shrunk Dense FNOs, POD-GP/RBF ROM baselines, Sobolev spectral-smoothness regularization for SPARK, Deep-Ensemble $\pm 2\sigma$ UQ calibration, and OpenFOAM-vs-SU2 cross-solver evaluation (`[FILL FROM COLAB LOG: POD-GP vs SPARK vs Hybrid-Tucker Table]`).
- **Closed-Loop Trim & Live CFD Verification:** Implemented an autograd **Newton-Raphson Wing-Tail Trim Solver** ($C_L = C_L^*, C_{M,\text{cg}} = 0$) and differentiable NACA 4-digit shape optimizer (`[FILL FROM COLAB LOG: ms trim time & live OpenFOAM verification error]`), cross-validated against finite-difference & SU2 discrete-adjoint setups.
- **Edge Deployment, CI & MCP Tooling:** Solved spectral kernel fragmentation via real-DFT ONNX export ($< 10^{-7}$ numerical parity, **2.4×** local CPU speedup via ONNX Runtime), fused einsum contractions, CUDA Graphs (`[FILL FROM COLAB LOG: T4 GPU ms]`), GitHub Actions CI (`ruff`/`mypy`/`pytest`), an AeroForge MCP server, and a live Gradio Hugging Face Spaces demo.
