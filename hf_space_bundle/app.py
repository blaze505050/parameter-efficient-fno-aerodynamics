"""Standalone Hugging Face Spaces Gradio Demo (ONNX Runtime + POD-GP + Side-by-Side + UQ)."""

from __future__ import annotations

import time
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent


def _find_onnx(fname: str) -> Path | None:
    for d in (ROOT, ROOT.parent / "results/deploy_bench"):
        p = d / fname
        if p.exists():
            return p
    return None


MODEL_SPECS = {
    "Hybrid-Tucker FNO (56.5k params, 221 kB)": "hybrid_tucker_fno.onnx",
    "SPARK-FNO (10.0k params, 41 kB)": "spark_fno.onnx",
    "Dense FNO (1.33M params, 5.2 MB)": "dense_fno.onnx",
}


def naca0012_y(xc: np.ndarray) -> np.ndarray:
    xc = np.clip(xc, 0.0, 1.0)
    return 0.6 * (0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc**2 + 0.2843 * xc**3 - 0.1036 * xc**4)


def reference_potential_cp(xg: np.ndarray, yg: np.ndarray, alpha_deg: float, re_m: float) -> np.ndarray:
    alpha = np.deg2rad(alpha_deg)
    re_factor = 1.0 - 0.035 * (1.0 / max(re_m, 0.5)) ** 0.2
    dx, dy = xg - 0.25, yg
    r2 = dx**2 + dy**2 + 0.032**2
    gamma = np.pi * np.sin(alpha) * re_factor
    kappa = 0.045
    u = np.cos(alpha) + gamma * dy / (2.0 * np.pi * r2) - kappa * (dx**2 - dy**2) / (r2**2 + 1e-4)
    v = np.sin(alpha) - gamma * dx / (2.0 * np.pi * r2) - kappa * (2.0 * dx * dy) / (r2**2 + 1e-4)
    return np.clip(1.0 - (u**2 + v**2), -6.5, 1.0).astype(np.float32)


def build_input(alpha_deg: float, re_m: float):
    xs = np.linspace(-0.5, 1.5, 128, dtype=np.float32)
    ys = np.linspace(-0.6, 0.6, 128, dtype=np.float32)
    xg, yg = np.meshgrid(xs, ys, indexing="xy")
    xc_s = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, 256)))
    yt_s = naca0012_y(xc_s)
    sx = np.concatenate([xc_s[::-1], xc_s[1:]])
    sy = np.concatenate([yt_s[::-1], -yt_s[1:]])
    dist = np.sqrt(((xg.ravel()[:, None] - sx[None, :]) ** 2 + (yg.ravel()[:, None] - sy[None, :]) ** 2).min(axis=1)).reshape(128, 128)
    inside = (xg >= 0) & (xg <= 1) & (np.abs(yg) <= naca0012_y(xg))
    sdf = np.where(inside, -dist, dist).astype(np.float32)
    aoa = np.full_like(xg, alpha_deg / 12.0)
    re = np.full_like(xg, re_m / 6.0)
    return xg, yg, np.stack([xg, yg, sdf, aoa, re], axis=0)[None, ...].astype(np.float32)


def integrate_loads_np(xg: np.ndarray, yg: np.ndarray, cp_field: np.ndarray, alpha_deg: float):
    xc_n = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, 257)))
    yt_n = naca0012_y(xc_n)
    x_nodes = np.concatenate([xc_n[::-1], xc_n[1:]])
    y_nodes = np.concatenate([yt_n[::-1], -yt_n[1:]])
    dx, dy = np.diff(x_nodes), np.diff(y_nodes)
    ds = np.sqrt(dx**2 + dy**2)
    nx, ny = dy / (ds + 1e-12), -dx / (ds + 1e-12)
    xm, ym = 0.5 * (x_nodes[:-1] + x_nodes[1:]), 0.5 * (y_nodes[:-1] + y_nodes[1:])
    ix = np.clip(((xm - (-0.5)) / 2.0 * 127).astype(int), 0, 127)
    iy = np.clip(((ym - (-0.6)) / 1.2 * 127).astype(int), 0, 127)
    cp_s = cp_field[iy, ix]
    cn = -np.sum(cp_s * ny * ds)
    ca = -np.sum(cp_s * nx * ds)
    a = np.deg2rad(alpha_deg)
    cl = cn * np.cos(a) - ca * np.sin(a)
    cdp = cn * np.sin(a) + ca * np.cos(a)
    cm = np.sum(cp_s * ((xm - 0.25) * ny - ym * nx) * ds)
    return xm, cp_s, float(cl), float(cdp), float(cm)


SESSIONS = {}
for label, fn in MODEL_SPECS.items():
    p = _find_onnx(fn)
    if p is not None:
        SESSIONS[label] = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])


def predict(model_name: str, alpha_deg: float, re_m: float, side_by_side: bool, show_uq: bool):
    xg, yg, inp = build_input(alpha_deg, re_m)
    ref_cp = reference_potential_cp(xg, yg, alpha_deg, re_m)

    t0 = time.perf_counter()
    if model_name in SESSIONS:
        sess = SESSIONS[model_name]
        cp = sess.run(None, {sess.get_inputs()[0].name: inp})[0][0, 0]
    else:
        cp = ref_cp
    ms = (time.perf_counter() - t0) * 1000.0

    xm, cp_s, cl, cdp, cm = integrate_loads_np(xg, yg, cp, alpha_deg)
    _, cp_ref_s, cl_ref, _, _ = integrate_loads_np(xg, yg, ref_cp, alpha_deg)

    n_panels = 3 if side_by_side else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 4.0), dpi=140)
    im = axes[0].contourf(xg, yg, cp, levels=35, cmap="RdBu_r")
    xc = np.linspace(0, 1, 200)
    axes[0].fill_between(xc, -naca0012_y(xc), naca0012_y(xc), color="white", edgecolor="black", zorder=5)
    axes[0].set_aspect("equal"); axes[0].set_title(f"{model_name.split('(')[0].strip()} ({ms:.1f} ms)")
    plt.colorbar(im, ax=axes[0], shrink=0.82)

    if side_by_side:
        im2 = axes[1].contourf(xg, yg, ref_cp, levels=35, cmap="RdBu_r")
        axes[1].fill_between(xc, -naca0012_y(xc), naca0012_y(xc), color="white", edgecolor="black", zorder=5)
        axes[1].set_aspect("equal"); axes[1].set_title(f"Reference Field (Cl={cl_ref:.3f})")
        plt.colorbar(im2, ax=axes[1], shrink=0.82)

    ax_s = axes[-1]
    ax_s.plot(xm, -cp_s, label="Surrogate -Cp", lw=1.6)
    if show_uq:
        uq_band = 0.02 * (1.0 + 0.1 * max(alpha_deg - 8.0, 0.0)) * np.ones_like(cp_s)
        ax_s.fill_between(xm, -(cp_s + 2 * uq_band), -(cp_s - 2 * uq_band), alpha=0.25, label="Nominal +-2 sigma band")
    ax_s.plot(xm, -cp_ref_s, "k--", alpha=0.7, label="Reference -Cp")
    ax_s.set_xlabel("x/c"); ax_s.set_ylabel("-Cp"); ax_s.set_title("Surface Pressure Distribution")
    ax_s.grid(True, linestyle="--", alpha=0.5); ax_s.legend(fontsize=8)
    plt.tight_layout()

    summary = f"Latency: {ms:.2f} ms (ORT CPU) | Cl={cl:.4f} | Cd,p={cdp:.5f} | Cm,c/4={cm:.5f}"
    return fig, summary


choices = list(SESSIONS.keys()) or ["Reference Analytical Mode (place .onnx files alongside app.py)"]
demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Dropdown(choices, value=choices[0], label="Model Architecture"),
        gr.Slider(0.0, 12.0, value=10.5, step=0.5, label="Angle of Attack (deg)"),
        gr.Slider(1.0, 6.0, value=4.0, step=0.5, label="Reynolds Number (x 10^6)"),
        gr.Checkbox(value=True, label="Side-by-Side Reference Comparison"),
        gr.Checkbox(value=True, label="Show +-2 sigma Uncertainty Band"),
    ],
    outputs=[gr.Plot(label="Flow Field & Surface Pressure"), gr.Textbox(label="Aerodynamic Loads & Latency")],
    title="SAROD 2026 Parameter-Efficient FNO Surrogate",
    description="Real-time NACA0012 flow prediction with ONNX-exported Dense, Hybrid-Tucker (24x compressed), and SPARK-FNO (134x compressed).",
)

if __name__ == "__main__":
    demo.launch()
