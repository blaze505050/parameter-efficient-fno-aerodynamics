# One-Page Technical Executive Brief: SAROD 2026 & v2 Extensions

## Problem Statement
Standard 2D Fourier Neural Operators (FNOs) store an independent $W \times W$ complex weight matrix for every retained Fourier mode, scaling as $O(W^2 M_1 M_2)$ parameters (`1.33M` weights at $W=24, 24\times 12$ modes). Onboard flight-control and edge optimization loops require sub-100 kB memory footprints without sacrificing surface-integrated aerodynamic load accuracy ($C_l, C_d, C_{m,c/4}$) or mass conservation ($\nabla \cdot \mathbf{u} = 0$).

## Key Contributions
1. **SAROD 2026 Parameter-Efficient Spectral Kernels (Paper Baseline):**
   - **Hybrid-Tucker FNO (`56,513` params, 24× smaller):** 4D Tucker kernel with ranks $(8,8,8,6)$ captures smooth global aerodynamics while a bottleneck ($W/2$) $3\times 3$ CNN branch recovers sharp leading/trailing-edge gradients — achieving **0.35% $C_p$ rel. $L_2$** and **$0.95 \times 10^{-3}$ $\Delta C_l$ MAE** (statistically indistinguishable from Dense FNO, Wilcoxon $p=0.50$).
   - **SPARK-FNO (`9,969` params, 134× smaller, 40 kB):** Axis-factorized rank-4 kernels modulated by degree-3 Chebyshev polynomials (`V^H X_hat` contracted first), achieving **0.88% $C_p$ rel. $L_2$** and **$1.97 \times 10^{-3}$ $\Delta C_l$ MAE**.
2. **v2 Research & Engineering Upgrades (`fno_project_v2`):**
   - **Scientific Rigor (Tier 1):** Equal-budget shrunk Dense FNOs, POD-GP/RBF classical ROMs, SPARK rank/degree/Sobolev-smoothing ablations, 10k bootstrap CIs + Holm-Bonferroni Wilcoxon tests, and deterministic `reproduce_all.py`.
   - **Physics & Aerodynamic Depth (Tier 2):** 512-face `DualHeadSurfaceDecoder` + `SkinFrictionHead` ($C_d = C_{d,p}+C_{d,f}$), exact divergence-free `StreamfunctionHead` ($\nabla\cdot\mathbf{u} < 10^{-5}$ vs. 12–25% baseline), Deep-Ensemble UQ, Wing-Tail Newton-Raphson trim, differentiable NACA4 shape optimization, and OpenFOAM-vs-SU2 cross-solver verification.
   - **Edge Deployment & MLOps (Tier 3–4):** Fused kernel contractions, CUDA Graphs, `torch.compile`, real-DFT ONNX export ($<10^{-7}$ numerical parity, **2.4×** ORT CPU speedup locally), GitHub CI, AeroForge MCP server, and Gradio Hugging Face Spaces demo.
