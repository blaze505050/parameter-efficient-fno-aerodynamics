# Dataset Card: SAROD 2026 NACA0012 RANS & v2 Multi-Source Adapter

> **Release Governance Notice:** Zenodo DOI / Hugging Face Dataset publication of the 150-case OpenFOAM C-grid dataset is **pending co-author / advisor approval**.

## Dataset Summary
- **Authoritative SAROD 2026 Dataset:** 150 steady incompressible RANS OpenFOAM (`simpleFoam`, SIMPLEC, Spalart-Allmaras, $\tilde{\nu}_\infty = 3\nu$) simulations of a closed-trailing-edge NACA0012 airfoil ($c=1$, 283,400-cell 6-block AirfRANS C-grid, $y^+_{\max} < 0.94$, farfield $200c$) across $\alpha \in [0^\circ, 12^\circ]$ (step $0.5^\circ$) and $Re \in \{1,2,3,4,5,6\}\times 10^6$.
- **CFD Validation:** Within 0.6% $C_d$ and 0.5% $C_l$ of grid-converged NASA TMR SA reference (CFL3D/FUN3D); 0.012 mean $C_l$ deviation vs. Ladson wind-tunnel data.
- **Canonical Splits:**
  - `sarod_105_45`: 105 train / 45 unseen test ($\alpha \in \{1.5^\circ, 4.5^\circ, 7.5^\circ, 10.5^\circ\}$ across all $Re$, plus all cases at $Re = 4\times 10^6$).
  - `extrapolation`: 84 train ($\alpha \le 10^\circ, Re \in [2,5]\times 10^6$) / 66 test ($\alpha > 10^\circ$ or $Re \in \{1, 6\}\times 10^6$).
- **v2 Adapters:** Supports Drive legacy SU2 `.npz` archives (`dataset_combined`, `FNO_Dataset_100/processed_npz_dataset_128`), AirfRANS multi-airfoil OpenFOAM cases interpolated onto $128\times 128$, and an analytical NACA0012 verification harness.
