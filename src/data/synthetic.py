"""Analytical NACA0012 aerodynamic field generator for offline testing & demos.

Generates physically consistent (Cp, u, v) fields on the exact SAROD 2026
128x128 Cartesian grid (x/c in [-0.5, 1.5], y/c in [-0.6, 0.6]) plus exact
512-face surface Cp values (preserving the sharp leading-edge suction peak
that 128x128 grid interpolation clips).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from src.aerodynamics.geometry import (
    compute_signed_wall_distance,
    naca0012_half_thickness,
    naca0012_surface_nodes,
)


def make_sarod_cartesian_grid(
    nx: int = 128,
    ny: int = 128,
    x_bounds: Tuple[float, float] = (-0.5, 1.5),
    y_bounds: Tuple[float, float] = (-0.6, 0.6),
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (X, Y) meshgrid with shape (ny, nx) matching image/FNO H x W layout."""
    xs = np.linspace(x_bounds[0], x_bounds[1], nx, dtype=np.float32)
    ys = np.linspace(y_bounds[0], y_bounds[1], ny, dtype=np.float32)
    return np.meshgrid(xs, ys, indexing="xy")


def _potential_flow_uv_cp(
    x: np.ndarray, y: np.ndarray, alpha_deg: float, re: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth, divergence-free potential-like flow around NACA0012 + Re BL effect."""
    alpha = np.deg2rad(alpha_deg)
    # Effective viscous decambering factor from Reynolds number
    re_factor = 1.0 - 0.035 * (1.0e6 / max(re, 5.0e5)) ** 0.2
    xc_center = 0.25
    dx = x - xc_center
    dy = y
    r2 = dx ** 2 + dy ** 2 + 0.032 ** 2

    # Circulation Gamma ~ pi * c * U_inf * sin(alpha) * re_factor
    gamma = np.pi * np.sin(alpha) * re_factor
    # Doublet strength representing thickness (~0.12c)
    kappa = 0.045

    cos_a = np.cos(alpha)
    sin_a = np.sin(alpha)

    # Streamfunction psi = U_inf (y cos a - x sin a) - kappa * y_rot / r2 + (gamma / 2pi) ln(r)
    # Using analytic derivatives for exact divergence-free flow outside core:
    u_pot = cos_a + gamma * dy / (2.0 * np.pi * r2) - kappa * (dx ** 2 - dy ** 2) / (r2 ** 2 + 1e-4)
    v_pot = sin_a - gamma * dx / (2.0 * np.pi * r2) - kappa * (2.0 * dx * dy) / (r2 ** 2 + 1e-4)

    cp = 1.0 - (u_pot ** 2 + v_pot ** 2)
    cp = np.clip(cp, -6.5, 1.0).astype(np.float32)
    return cp, u_pot.astype(np.float32), v_pot.astype(np.float32)


def generate_synthetic_case(
    alpha_deg: float,
    re: float,
    nx: int = 128,
    ny: int = 128,
    x_bounds: Tuple[float, float] = (-0.5, 1.5),
    y_bounds: Tuple[float, float] = (-0.6, 0.6),
    n_surface_faces: int = 512,
    sdf_cache: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    """Generate a single synthetic SAROD-schema sample with grid & exact surface Cp."""
    x_grid, y_grid = make_sarod_cartesian_grid(nx, ny, x_bounds, y_bounds)
    sdf = sdf_cache if sdf_cache is not None else compute_signed_wall_distance(x_grid, y_grid)

    cp, u, v = _potential_flow_uv_cp(x_grid, y_grid, alpha_deg, re)

    # Inside the airfoil: zero velocity and nearest-wall Cp (matching SAROD paper Section 3)
    inside = sdf < 0.0
    u_grid = np.where(inside, 0.0, u).astype(np.float32)
    v_grid = np.where(inside, 0.0, v).astype(np.float32)

    # Compute exact surface Cp on 512 wall faces (with sharp LE suction peak)
    x_nodes, y_nodes = naca0012_surface_nodes(n_surface_faces)
    x_mid = 0.5 * (x_nodes[:-1] + x_nodes[1:])
    y_mid = 0.5 * (y_nodes[:-1] + y_nodes[1:])
    # Thin-airfoil / Theodorsen surface velocity with smooth Riegels LE correction
    alpha = np.deg2rad(alpha_deg)
    re_factor = 1.0 - 0.035 * (1.0e6 / max(re, 5.0e5)) ** 0.2
    x_safe = np.clip(x_mid, 1e-4, 0.9999)
    sign_upper = np.where(y_mid >= 0.0, 1.0, -1.0)
    # Analytic Riegels factor near LE prevents singular LE spike
    riegels = 1.0 / np.sqrt(1.0 + 0.0144 / np.maximum(x_safe, 1e-3))
    vt_circ = sign_upper * np.sin(alpha) * re_factor * np.sqrt((1.0 - x_safe) / x_safe) * riegels
    vt_thick = np.cos(alpha) * (1.0 + 0.16 * (1.0 - x_safe)) * riegels
    vt = vt_thick + vt_circ
    cp_surface = (1.0 - vt ** 2).astype(np.float32)

    # Grid Cp keeps nearest-wall pressure inside airfoil and smooth Cartesian values outside
    cp_grid = cp.copy()
    if np.any(inside):
        ix = np.clip(np.searchsorted(x_mid[: n_surface_faces // 2][::-1], x_grid[inside]), 0, n_surface_faces // 2 - 1)
        cp_grid[inside] = cp_surface[ix]

    aoa_chan = np.full_like(x_grid, float(alpha_deg), dtype=np.float32)
    re_chan = np.full_like(x_grid, float(re) / 1.0e6, dtype=np.float32)

    return {
        "x": x_grid,
        "y": y_grid,
        "sdf": sdf,
        "aoa": aoa_chan,
        "re": re_chan,
        "cp": cp_grid,
        "u": u_grid,
        "v": v_grid,
        "cp_surface": cp_surface,
        "alpha_deg": np.float32(alpha_deg),
        "re_val": np.float32(re),
    }
