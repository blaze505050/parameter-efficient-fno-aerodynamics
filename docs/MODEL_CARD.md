# Model Card: Parameter-Efficient Fourier Neural Operators (SAROD 2026 & v2)

> **Release Governance Notice:** Public weights and Hugging Face Hub release are **pending co-author / advisor approval** (Dr. Arun Govind Neelan & Pradeep Kumar Seshadri).

## Model Details
- **Architectures:**
  - `DenseFNO` (`1,332,977` params, 5.3 MB): Standard complex spectral kernel over $24 \times 12$ modes ($W=24$, 4 layers, 8-cell zero-padding).
  - `HybridTuckerFNO` (`56,513` params, 226 kB, 24× compression): 4D Tucker spectral kernel with ranks $(8,8,8,6)$ + bottleneck $W/2=12$ $3\times 3$ CNN branch.
  - `SPARKFNO` (`9,969` params, 40 kB, 134× compression): Spectral Per-axis Adaptive Rank Kernel ($r=4$, cubic Chebyshev $P=3$), computing $V^H \hat{X}$ first without materializing $W \times W$ matrices.
  - `SARODFNOv2` extensions: `DualHeadSurfaceDecoder` (512-face wall $C_p$), `SkinFrictionHead` ($C_f \to C_{d,f}$), `StreamfunctionHead` ($\psi \to \nabla\cdot\mathbf{u}=0$), and `DeepEnsembleUQ`.
- **Inputs:** 5-channel $128 \times 128$ tensor $(x, y, d_{\text{wall}}, \alpha/12, Re/6\times 10^6)$ over $x/c \in [-0.5, 1.5], y/c \in [-0.6, 0.6]$.
- **Outputs:** $C_p$ (and $(C_p, u, v)$, 512-face $C_p(s)$, $C_f(s)$ in v2).

## Published SAROD 2026 Baseline Metrics *(Paper Table 2)*
- **Dense FNO:** $C_p$ Rel. $L_2 = 0.26\%$ [0.19, 0.35], $\Delta C_l$ MAE $= 0.98 \times 10^{-3}$, A100 2.4 ms / 1-core CPU 40 ms.
- **Hybrid-Tucker:** $C_p$ Rel. $L_2 = 0.35\%$ [0.29, 0.44], $\Delta C_l$ MAE $= 0.95 \times 10^{-3}$, A100 4.3 ms / 1-core CPU 54 ms.
- **SPARK-FNO:** $C_p$ Rel. $L_2 = 0.88\%$ [0.79, 0.99], $\Delta C_l$ MAE $= 1.97 \times 10^{-3}$, A100 4.5 ms / 1-core CPU 33 ms.

## Intended Use & Limitations
- **Intended Use:** Rapid aerodynamic surrogate evaluation, longitudinal trim design, and embedded/edge deployment research on subsonic incompressible airfoil flows.
- **Limitations:** Baseline SAROD models are trained strictly on NACA0012 ($\alpha \in [0^\circ, 12^\circ]$, $Re \in [1, 6]\times 10^6$); extrapolation beyond $\alpha > 10^\circ$ increases field error ~1.7–2.6×. Multi-airfoil generalization requires training with NACA $(m,p,t)$ / AirfRANS conditioning (supported in Notebook 01 & 03).
