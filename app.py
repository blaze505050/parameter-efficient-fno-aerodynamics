"""Interactive Portfolio Demo for SAROD 2026 FNO & Tier 1-3 Upgrades.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.aerodynamics import (
    AirfoilSurfaceGeometry,
    WingTailGeometry,
    compute_aero_coefficients_from_field,
    integrate_surface_coefficients,
    naca0012_surface_nodes,
)
from src.config import ExperimentConfig
from src.data.synthetic import generate_synthetic_case
from src.evaluation.uncertainty import DeepEnsembleUQ
from src.models import PODSurrogate, SARODFNOv2, count_parameters
from src.physics.checks import evaluate_physics_consistency
from src.upgrades import DifferentiableTrimOptimizer


st.set_page_config(page_title="SAROD 2026 FNO v2", layout="wide")
st.title("Parameter-Efficient Fourier Neural Operators (SAROD 2026 & v2)")
st.caption(
    "Dense FNO (1.33M) | Hybrid-Tucker (56.5k, 24x) | SPARK-FNO (10.0k, 134x) | "
    "POD-GP ROM | Surface + Cf Drag + Streamfunction + Ensemble UQ + Newton Trim"
)


@st.cache_resource
def load_pod_gp():
    alphas = np.array([0.0, 3.0, 6.0, 9.0, 12.0])
    res = np.array([2.0e6, 4.0e6, 6.0e6])
    conds, fields = [], []
    for r in res:
        for a in alphas:
            c = generate_synthetic_case(float(a), float(r))
            conds.append([a, r])
            fields.append(c["cp"])
    pod = PODSurrogate(n_modes=10, regressor_type="gp")
    pod.fit(np.array(conds), np.stack(fields, axis=0))
    return pod


@st.cache_resource
def load_ensemble(variant: str, use_upgrades: bool, ckpt_dir: str):
    cfg = ExperimentConfig()
    cfg.model.variant = variant
    cfg.data.target_fields = ["cp", "u", "v"] if use_upgrades else ["cp"]
    cfg.upgrades.surface_head.enabled = use_upgrades
    cfg.upgrades.surface_head.skin_friction = use_upgrades
    cfg.upgrades.streamfunction_head.enabled = use_upgrades
    cfg.upgrades.physics_loss.enabled = use_upgrades

    models = []
    loaded_paths = []
    if ckpt_dir and os.path.isdir(ckpt_dir):
        for p in sorted(Path(ckpt_dir).glob(f"*{variant}*.pt"))[:3]:
            m = SARODFNOv2(cfg).eval()
            payload = torch.load(p, map_location="cpu")
            m.load_state_dict(payload.get("model_state_dict", payload.get("model_state", payload)), strict=False)
            models.append(m)
            loaded_paths.append(str(p))

    if not models:
        for seed in (42, 123, 456):
            torch.manual_seed(seed)
            models.append(SARODFNOv2(cfg).eval())
        loaded_paths = ["untrained verification weights (run Notebook 02 for Colab T4 checkpoints)"]

    geom = AirfoilSurfaceGeometry.create(512, device="cpu")
    return models, geom, cfg, loaded_paths


with st.sidebar:
    st.header("Flow & Model Controls")
    alpha_deg = st.slider("Angle of Attack (deg)", min_value=0.0, max_value=12.0, value=10.5, step=0.5)
    re_millions = st.slider("Reynolds Number (x 10^6)", min_value=1.0, max_value=6.0, value=4.0, step=0.5)
    model_choice = st.selectbox(
        "Surrogate Architecture",
        ["hybrid_tucker", "spark", "dense", "pod_gp"],
        format_func=lambda v: {
            "dense": "Dense FNO (1,332,977 params)",
            "hybrid_tucker": "Hybrid-Tucker FNO (56,513 params, 24x)",
            "spark": "SPARK-FNO (9,969 params, 134x)",
            "pod_gp": "POD-GP Classical ROM (10 modes)",
        }[v],
    )
    use_upgrades = st.checkbox("Enable v2 Upgrades (Surface + Cf + Streamfunction)", value=True)
    show_uq = st.checkbox("Show Ensemble UQ (+/- 2 sigma)", value=True)
    compare_cfd = st.checkbox("Side-by-Side Reference Flow Comparison", value=True)
    ckpt_dir = st.text_input("Checkpoints dir (optional)", value=str(ROOT / "results/checkpoints"))

case = generate_synthetic_case(alpha_deg=alpha_deg, re=re_millions * 1.0e6)
geom = AirfoilSurfaceGeometry.create(512, device="cpu")
alpha_t = torch.tensor([alpha_deg], dtype=torch.float32)

if model_choice == "pod_gp":
    pod = load_pod_gp()
    t0 = time.perf_counter()
    cp_mean, cp_std = pod.predict(np.array([[alpha_deg, re_millions * 1.0e6]]), return_std=True)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    cp_pred = torch.from_numpy(cp_mean).unsqueeze(1)
    cp_std_t = torch.from_numpy(cp_std).unsqueeze(1)
    aero = compute_aero_coefficients_from_field(cp_pred, alpha_t, geom)
    cp_surf = aero["cp_surface"][0].numpy()
    cp_surf_std = np.zeros_like(cp_surf)
    cd_total = float(aero["cdp"][0])
    st.info(f"Active model: `POD-GP Classical ROM` | Stored params: **{pod.num_parameters:,}**")
else:
    models, geom, cfg, loaded_paths = load_ensemble(model_choice, use_upgrades, ckpt_dir)
    st.info(f"Weights: `{loaded_paths[0]}` | Params per model: **{count_parameters(models[0]):,}**")
    x_in = torch.from_numpy(
        np.stack([case["x"], case["y"], case["sdf"], case["aoa"] / 12.0, case["re"] / 6.0], axis=0)
    ).unsqueeze(0)

    t0 = time.perf_counter()
    if show_uq:
        uq = DeepEnsembleUQ(models)
        res = uq.predict_with_uncertainty(x_in, alpha_t, geom)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        cp_pred = res["field_mean"][:, 0:1]
        cp_std_t = res["field_std"][:, 0:1]
        cp_surf = res["cp_surface_mean"][0].numpy()
        cp_surf_std = res["cp_surface_std"][0].numpy()
        aero = {"cl": res["cl_mean"], "cdp": res["cdp_mean"], "cm_c4": res["cm_c4_mean"]}
    else:
        with torch.no_grad():
            out = models[0](x_in, geom=geom)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        cp_pred = out["field"][:, 0:1]
        cp_std_t = torch.zeros_like(cp_pred)
        if out["cp_surface"] is not None:
            aero = integrate_surface_coefficients(out["cp_surface"], alpha_t, geom)
            cp_surf = out["cp_surface"][0].numpy()
        else:
            aero = compute_aero_coefficients_from_field(cp_pred, alpha_t, geom)
            cp_surf = aero["cp_surface"][0].numpy()
        cp_surf_std = np.zeros_like(cp_surf)
    cd_total = float(aero["cdp"][0])

m1, m2, m3, m4 = st.columns(4)
m1.metric("Cl", f"{float(aero['cl'][0]):.4f}")
m2.metric("Cd,p", f"{cd_total:.5f}")
m3.metric("Cm,c/4", f"{float(aero['cm_c4'][0]):.5f}")
m4.metric("Inference (CPU)", f"{latency_ms:.2f} ms")

cols = st.columns(3 if compare_cfd else 2)
with cols[0]:
    st.subheader("Surrogate Cp(x, y)")
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    im = ax.contourf(case["x"], case["y"], cp_pred[0, 0].numpy(), levels=35, cmap="RdBu_r")
    xn, yn = naca0012_surface_nodes(512)
    ax.fill(xn, yn, color="white", edgecolor="black", linewidth=1.0, zorder=5)
    ax.set_aspect("equal"); ax.set_xlabel("x/c"); ax.set_ylabel("y/c")
    plt.colorbar(im, ax=ax, label="Cp")
    st.pyplot(fig)

if compare_cfd:
    with cols[1]:
        st.subheader("Reference Cp(x, y)")
        fig_r, ax_r = plt.subplots(figsize=(5.5, 3.8))
        im_r = ax_r.contourf(case["x"], case["y"], case["cp"], levels=35, cmap="RdBu_r")
        ax_r.fill(xn, yn, color="white", edgecolor="black", linewidth=1.0, zorder=5)
        ax_r.set_aspect("equal"); ax_r.set_xlabel("x/c"); ax_r.set_ylabel("y/c")
        plt.colorbar(im_r, ax=ax_r, label="Cp")
        st.pyplot(fig_r)

with cols[-1]:
    st.subheader("Surface -Cp(x/c) + UQ Band")
    fig2, ax2 = plt.subplots(figsize=(5.5, 3.8))
    x_mid = geom.x_mid.numpy()
    ax2.plot(x_mid, -cp_surf, label="Surrogate Mean", lw=1.6)
    if show_uq and np.any(cp_surf_std > 0):
        ax2.fill_between(x_mid, -(cp_surf + 2 * cp_surf_std), -(cp_surf - 2 * cp_surf_std), alpha=0.25, label="+-2 sigma UQ")
    ax2.plot(x_mid, -case["cp_surface"], "--", color="black", alpha=0.7, label="Reference Surface")
    ax2.set_xlabel("x/c"); ax2.set_ylabel("-Cp"); ax2.grid(True, linestyle="--", alpha=0.5); ax2.legend()
    st.pyplot(fig2)

if model_choice != "pod_gp":
    with st.expander("Upgrade C: Newton-Raphson Wing-Tail Trim Solver"):
        target_cl = st.slider("Target Total Trim CL*", 0.1, 1.1, 0.65, 0.05)
        cg_loc = st.slider("CG Position (x_cg / c)", 0.20, 0.35, 0.28, 0.01)
        if st.button("Solve Wing-Tail Trim (Newton-Raphson)"):
            base_spatial = x_in[:, :3]
            opt = DifferentiableTrimOptimizer(models[0], base_spatial, geom)
            res = opt.optimize_wing_tail_newton(
                target_cl_total=target_cl, re_millions=re_millions, tail_cfg=WingTailGeometry(x_cg_over_c=cg_loc)
            )
            st.json({k: v for k, v in res.items() if k != "history"})
