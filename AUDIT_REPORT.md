# `My Drive/fno_project` Recursive Audit & SAROD 2026 Gap Analysis

**Audit Date:** 2026-12-04  
**Source Inspected:** Google Drive `My Drive/fno_project` via `gdrive` CLI (`readonly`) + local project workspace  
**Authoritative Reference:** *Parameter-Efficient Fourier Neural Operators for Aerodynamic Flow Field Prediction* (accepted SAROD 2026 paper)

---

## 1. Executive Summary

- **Google Drive Access Method Used:** Connected official Google Drive CLI (`gdrive` plugin) in `readonly` mode. Zero raw multi-GB datasets were downloaded; only folder listings, metadata, scripts, notebooks, configs, and 2 single sample array files (~150–230 KB each) were fetched into temporary scratch storage for schema verification.
- **Key Architectural & Data Finding:** `My Drive/fno_project` preserves the **exploratory and SU2/early-OpenFOAM prototype history** of the project (SU2 sweeps at $Re \in \{3, 5\} \times 10^6$, `dataset_combined` `.npz` grids, `FNO_Dataset_100` SU2 runs, `NACA_Dataset_Structured` OpenFOAM arrays, and 2-layer / width-32 FNO prototypes such as `fno_comparison1.py`, `fno_naca_updated.zip`, `SPARK_FNO_best.pt` [9,169 params], and `Hybrid_Tucker_best.pt` [66,465 params]).
- **Missing Authoritative SAROD 2026 Cluster Artifacts:** The final **150-case OpenFOAM C-grid dataset** ($\alpha \in [0^\circ, 12^\circ]$ step $0.5^\circ$, $Re \in \{1..6\} \times 10^6$, 283,400-cell 6-block AirfRANS C-grid interpolated onto $128\times 128$ over $x/c \in [-0.5, 1.5], y/c \in [-0.6, 0.6]$) and the final A100 training script producing the exact published **1,332,977 / 56,513 / 9,969** parameter counts are **not present** in `My Drive/fno_project` (these ran on eight 96-core cluster nodes and an A100 GPU per the paper).
- **Consequence for `fno_project_v2/`:** `fno_project_v2/` reconstructs the **exact SAROD 2026 paper specification** (verified by exact parameter-count tests: 1,332,977 / 56,513 / 9,969), provides a **universal data loader** supporting both the canonical 5-channel SAROD `.npz` schema and existing Drive `.npz` schemas (`dataset_combined`, `FNO_Dataset_100/processed_npz_dataset_128`), and ships a synthetic NACA0012 aerodynamic verification harness so all unit tests, upgrades, ONNX export, and the Streamlit app run standalone offline.

---

## 2. Recursive Inventory Table (`My Drive/fno_project`)

| Path in Drive (`fno_project/...`) | Items / Size | Verified Contents & Schema | Classification |
| :--- | :--- | :--- | :--- |
| `/` (root files) | 20 files, 1,829.61 MB | `SU2_compiled_backup.zip` (1,733 MB), `naca0012.su2` (21.6 MB), `template.cfg`, `fno_naca.zip`, `fno_naca_updated.zip`, `su2_fno_sweep.zip`, `Case Generator` (`chtMultiRegionFoam` plasma-thermal Colab), 4 `.pt` models (`naca_fno_*.pt`), 8 PNG plots (`sarod_*pareto*.png`, `abstract_*.png`, etc.) | Mixed (`Legacy Prototype` + `Pre-SAROD Plots/Code`) |
| `checkpoints/` | 49 items (3 dirs, 46 files), 2,029.19 MB | `dense/`, `ffno/`, `spark/` subdirs; `best_model.pt` / `last_model.pt` (50.6 MB each), `checkpoint_epoch_5..180.pt`, `norm_stats.json` (in_ch=4, out_ch=4/3, SU2 `x` mean=0.5), `spark_tuned_SPARK_R{16,24,32}_P{8,10,12}.pt` | `Legacy Prototype` (SU2 64/128 FNO runs) |
| `comparison_results/` | 5 items, 4.78 MB | `comparison_summary.json` (`dense`: 2,116,774 params, `ffno`: 150,694 params, `spark`: 27,302 params; winner=`ffno`), `best_overall_model.pt`, 3 PNGs | `Legacy Prototype` |
| `Dataset/` | 5 `.npy`, 6.17 MB | `flow_data_vel_{5,10,15,20,25}.npy`. Sample `vel_10`: `(46222, 7)` `float32` unstructured points | `Legacy Prototype` (Early flat-plate/unstructured) |
| `Dataset_Structured/` | 5 `.npy`, 1.88 MB | `structured_flow_data_vel_{5,10,15,20,25}.npy`. Sample `vel_10`: `(3, 256, 64)` `float64` | `Legacy Prototype` (Flat-plate structured) |
| `dataset_combined/` | 139 items, 30.16 MB | `history.csv` (239 SU2 rows, `Re=3e6/5e6`, `AoA=0..20`, `cd(0)=0.0458`) + 138 `.npz`. Sample `sample_aoa0p0_re3000000.npz`: keys `x, y, pressure, vx, vy, cp` `(128, 128) float32`, $x \in [-1, 2], y \in [-1, 1]$ | `Legacy Prototype` (SU2 2D airfoil dataset; usable for schema/smoke tests) |
| `FlatPlate_Validation/` | 20 items (4 dirs, 16 files), 1.99 MB | OpenFOAM `0/`, `340/`, `constant/`, `fluentInterface/`, `flatplate_SU2.cfg`, `simpleFoam.log`, 9 boundary-layer/Cf validation PNGs | `Legacy Prototype` |
| `FNO_Dataset/` | 4 `.vtk`, 16.95 MB | `run_V{10,20,30,40}.vtk` | `Legacy Prototype` |
| `FNO_Dataset_100/` *(Shortcut -> `1tyuJh...`)* | 123 items (109 dirs, 14 files), 19.31 MB root | 102 `AoA_0.0..20.0` SU2 runs (`flow.vtu`, `history.csv`, `n0012_897-257.su2`), `fno_comparison1.py`, `fno_final_comparison.py`, `Models/`, `Plots/`, `OpenFOAM_Validation/Stall_14deg`, `processed_npz_dataset/` (40 items), `processed_npz_dataset_128/` (21 `.npz` with `x,y` float64 & `pressure,vx,vy` float32 on $x \in [-0.5, 1.5], y \in [-1, 1]$), `Dense_FNO_best.pt` (4.75 MB), `Hybrid_Tucker_best.pt` (369 KB, **66,465 params**), `SPARK_FNO_best.pt` (54 KB, **9,169 params**) | `Legacy Prototype` / `Pre-SAROD Benchmark` |
| `NACA_Airfoil/` | 20 items (15 dirs, 5 files), 0.31 MB | Single OpenFOAM `simpleFoam` (`airfoil2D` tutorial) run, `endTime=500`, `0..500/` time dirs | `Legacy Prototype` |
| `NACA_Dataset_Structured/` | 66 `.npy`, 198.01 MB | `NACA_AoA_-20..20_vel_{20,30,50}.npy`, 3,145,856 bytes each | `Legacy Prototype` |
| `predictions_aoa5/` | 4 `.npy`, 0.25 MB | `cp_pred.npy`, `pressure_pred.npy`, `velocity_pred.npy`, `scalars_pred.npy` | `Legacy Prototype` |
| `processed_npz_dataset/` | 2 CSVs, <0.01 MB | Empty/1-byte `history.csv`, `master_history.csv` | `Duplicate / Empty` |
| `runs/` | 3 TensorBoard files, 0.11 MB | TensorBoard `tfevents` logs | `Legacy Prototype` |
| `su2_debug_configs/` & `su2_debug_results/` | 7 `.cfg`, 2 `.csv`, 0.13 MB | SU2 SST debug sweeps (`aoa12..20`, `aoam6..10`) | `Legacy Prototype` |
| `fno_naca.zip` & `fno_naca_updated.zip` | 12 `.py/.yaml` files each | Modular SU2 FNO package (`dense`/`ffno`/`spark` with GroupNorm + `ScalarHead`, `grid_resolution: 64`) | `Legacy Prototype` (also duplicated locally in `SAROD/fno/fno/`) |
| *(External Colab Reference)* `Colab Notebooks/FNO-1.ipynb` | 203 cells, 9.88 MB | Iterative Colab notebook spanning flat-plate OpenFOAM, SU2, `BenchmarkFNO`, `AirfoilShapeOptimizer` prototype, and AirfRANS download | `Legacy Prototype` |

---

## 3. Code-vs-Paper Reconciliation (Exact Discrepancies)

| Dimension | Drive Legacy Code (`fno_comparison1.py`, `fno_naca_updated.zip`, `.pt` checkpoints) | Authoritative SAROD 2026 Paper | Action in `fno_project_v2/` |
| :--- | :--- | :--- | :--- |
| **CFD Solver & Dataset** | SU2 (`n0012_897-257.su2`, `dataset_combined` 138 `.npz` at $Re \in \{3,5\}\times 10^6$, `cd(0)=0.0458`) or early 500-iter OpenFOAM | 150 OpenFOAM `simpleFoam` (SIMPLEC, SA) runs on 283,400-cell 6-block AirfRANS C-grid, $y^+ < 0.94$, 5000 iters, $\alpha \in [0^\circ, 12^\circ]$ step $0.5^\circ$, $Re \in \{1..6\}\times 10^6$ | Support SAROD 150-case schema + legacy Drive `.npz` fallback + synthetic NACA0012 harness |
| **Grid & Input Channels** | 3 channels $(x, y, \alpha)$ in `fno_comparison1.py` or 4 channels $(x, y, \alpha, Re)$ in `fno_naca_updated`; domain $x \in [-1, 2], y \in [-1, 1]$ | **5 channels**: $(x, y, \text{signed wall distance}, \alpha, Re)$ on uniform $128 \times 128$ grid over $x/c \in [-0.5, 1.5], y/c \in [-0.6, 0.6]$; target $C_p$ (or $C_p, u, v$) | Exact 5-channel input $(x, y, d_{\text{wall}}, \alpha, Re)$ on $128\times 128$ over $[-0.5, 1.5]\times[-0.6, 0.6]$ |
| **Backbone Width, Depth, Padding & Norm** | `fno_comparison1.py`: 2 layers, `width=32`, `modes=12`, no padding. `fno_naca_updated`: 4 layers, `width=32`, `modes=16`, `GroupNorm`, residual `+ x`, `ScalarHead` | **4 layers**, `width=24`, **$24 \times 12$ modes** ($k_x \in \{-12..11\}, k_y \in \{0..11\}$), **8-cell zero-padding**, GELU, $1\times 1$ skip, no GroupNorm, projection `24 -> 128 -> out` | Exact SAROD backbone: $W=24$, 4 layers, $(24, 12)$ modes, 8-cell zero-padding |
| **Dense FNO Params** | 2,116,774 (`comparison_summary.json`) or 4,211,329 / 9,454,209 (`FNO-1.ipynb`) | **1,332,977** ($144 + 4\times(2\cdot 24^2\cdot 24\cdot 12 + 600) + 3329$) | Implemented & asserted: **1,332,977** |
| **SPARK-FNO Math & Params** | `fno_comparison1.py` / `SPARK_FNO_best.pt` (9,169 params): `rank=6, P=6, width=32, 2 layers`; reused same $R_x$ for positive & negative $k_x$ and materialized $W \times W$ matrix `mio` | **9,969 params**: `rank=4, P=3, W=24, 4 layers`. Signed frequency mapping $\xi_m = 2m/(M-1)-1$ across $M_1=24$ modes ($k_x \in \{-12..11\}$) and $M_2=12$ modes; **computes $V^H \hat{X}$ first** without materializing $W \times W$ | Implemented factorized $V^H \hat{X}$ forward pass over signed $24 \times 12$ modes; asserted **9,969** params |
| **Hybrid-Tucker Math & Params** | `fno_comparison1.py` / `Hybrid_Tucker_best.pt` (66,465 params): 2 separate Tucker cores `G1, G2`, full-width $W \to W \to W$ `3x3` CNN, 2 layers | **56,513 params**: Single unified 4D Tucker kernel $\mathcal{G}\times_1 U_{\text{in}}\times_2 U_{\text{out}}\times_3 V_m\times_4 V_k$ with ranks `(8, 8, 8, 6)` + bottleneck $W/2 = 12$ `3x3` CNN `Conv(24->12)->GELU->Conv(12->24)` inside activation, 4 layers | Implemented single unified `(8, 8, 8, 6)` Tucker + `W/2` local branch; asserted **56,513** params |
| **Train / Test Split & Schedule** | Random 70/15/15 or 80/10/10 split, MSE loss, CosineAnnealingLR, 100–200 epochs | **105 train / 45 unseen test** ($\alpha \in \{1.5^\circ, 4.5^\circ, 7.5^\circ, 10.5^\circ\}$ across all $Re$, plus all $Re = 4\times 10^6$), plus extrapolation split ($\alpha \le 10^\circ, Re \in [2,5]\times 10^6$); 1000 epochs, AdamW, OneCycleLR peak $2\times 10^{-3}$, batch 8, relative $L_2$ loss | Exact deterministic `sarod_105_45` and `extrapolation` splits + OneCycleLR + relative $L_2$ |
| **Lift ($C_l$) Calculation** | `ScalarHead` MLP or `build_interior_mask` column-min/max integration + linear calibration | Bilinear sampling of $C_p$ at **512 airfoil wall faces** and surface pressure integration | Vectorized `grid_sample` bilinear sampling & 512-panel integration for $C_l, C_{d,p}, C_{m,c/4}$ |

---

## 4. Data Readiness Matrix

| Dataset Source | Available Fields | Grid / Mesh | Ready for SAROD Baseline ($C_p$)? | Ready for Upgrade A (Surface)? | Ready for Upgrade B ($\psi$ / Physics)? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SAROD 150-Case OpenFOAM Dataset** *(on cluster / user Drive upload)* | $C_p$ (and $(C_p, u, v)$ study) | $128 \times 128$ Cartesian $[-0.5, 1.5] \times [-0.6, 0.6]$ + 283k C-grid | Yes (exact match) | Yes (512 wall faces + C-grid mode) | Yes (velocity + continuity loss) |
| `fno_project/dataset_combined` (Drive, 138 `.npz`) | `x, y, pressure, vx, vy, cp` + `history.csv` (`cl, cd`) | $128 \times 128$ Cartesian $[-1, 2] \times [-1, 1]$ | Adapter supported (`compute_signed_wall_distance` added on-the-fly) | Yes (bilinear sampling at 512 NACA0012 faces) | Yes (`vx, vy, cp` present) |
| `FNO_Dataset_100/processed_npz_dataset_128` (Drive, 20 `.npz`) | `x, y, pressure, vx, vy` | $128 \times 128$ Cartesian $[-0.5, 1.5] \times [-1, 1]$ | Adapter supported ($C_p$ derived if absent) | Yes | Yes (`vx, vy` present) |
| **Synthetic NACA0012 Potential/BL Verification Harness** *(built-in `fno_project_v2`)* | Analytical Hess-Smith / vortex-panel + thin-airfoil NACA0012 $(C_p, u, v)$ + exact 512-face wall values | $128 \times 128$ Cartesian $[-0.5, 1.5] \times [-0.6, 0.6]$ + exact 512-panel surface | Yes (local smoke tests, CI, & interactive demo) | Yes (exact ground-truth surface suction peak) | Yes (divergence-free potential flow outside wake) |
