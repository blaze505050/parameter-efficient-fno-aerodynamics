"""Automated physics-consistency suite matching SAROD 2026 Table 4."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch

from src.aerodynamics.geometry import (
    AirfoilSurfaceGeometry,
    compute_aero_coefficients_from_field,
)


def compute_discrete_divergence(
    u: torch.Tensor,
    v: torch.Tensor,
    dx: float,
    dy: float,
    sdf: Optional[torch.Tensor] = None,
    wall_margin: float = 0.05,
) -> Dict[str, torch.Tensor]:
    """Compute discrete continuity residual nabla . u = du/dx + dv/dy away from the wall."""
    # Central finite differences on interior points
    du_dx = (u[..., 1:-1, 2:] - u[..., 1:-1, :-2]) / (2.0 * dx)
    dv_dy = (v[..., 2:, 1:-1] - v[..., :-2, 1:-1]) / (2.0 * dy)
    div = du_dx + dv_dy

    if sdf is not None:
        if sdf.dim() == 3 and div.dim() == 4:
            sdf_m = sdf.unsqueeze(1)
        else:
            sdf_m = sdf
        mask = (sdf_m[..., 1:-1, 1:-1] > wall_margin).float()
    else:
        mask = torch.ones_like(div)

    denom = mask.sum(dim=(-2, -1)).clamp(min=1.0)
    div_rms = torch.sqrt((div ** 2 * mask).sum(dim=(-2, -1)) / denom)
    grad_rms = torch.sqrt(((du_dx ** 2 + dv_dy ** 2) * mask).sum(dim=(-2, -1)) / denom).clamp(min=1e-8)
    rel_residual = div_rms / grad_rms
    return {"div": div, "div_rms": div_rms, "rel_continuity_residual": rel_residual}


def evaluate_physics_consistency(
    cp_pred: torch.Tensor,
    alpha_deg: torch.Tensor,
    geom: AirfoilSurfaceGeometry,
    sdf: Optional[torch.Tensor] = None,
    u_pred: Optional[torch.Tensor] = None,
    v_pred: Optional[torch.Tensor] = None,
    x_bounds: Tuple[float, float] = (-0.5, 1.5),
    y_bounds: Tuple[float, float] = (-0.6, 0.6),
) -> Dict[str, float]:
    """Compute SAROD 2026 Table 4 physics checks across a batch of predictions."""
    if cp_pred.dim() == 3:
        cp_pred = cp_pred.unsqueeze(1)
    _b, _, ny, nx = cp_pred.shape
    dx = (x_bounds[1] - x_bounds[0]) / float(nx - 1)
    dy = (y_bounds[1] - y_bounds[0]) / float(ny - 1)

    # 1. Bernoulli bound: max Cp in fluid <= 1.0
    if sdf is not None:
        sdf_3d = sdf[:, 0] if sdf.dim() == 4 else sdf
        fluid_mask = sdf_3d > 0.0
        max_cp = float(cp_pred[:, 0][fluid_mask].max().item()) if fluid_mask.any() else float(cp_pred.max().item())
    else:
        max_cp = float(cp_pred.max().item())

    # 2. Aerodynamic forces + surface Cp
    aero = compute_aero_coefficients_from_field(cp_pred, alpha_deg, geom, x_bounds, y_bounds)
    cp_surf = aero["cp_surface"]  # (B, N_faces)

    # 3. Stagnation-point x/c location (where surface Cp is maximum)
    stag_idx = torch.argmax(cp_surf, dim=-1)
    stag_x = geom.x_mid[stag_idx]

    # 4. Kutta trailing-edge pressure jump |Cp^u - Cp^l|_{x=0.98c}
    upper_mask = geom.is_upper
    lower_mask = ~geom.is_upper
    idx_u = torch.argmin(torch.abs(geom.x_mid[upper_mask] - 0.98))
    idx_l = torch.argmin(torch.abs(geom.x_mid[lower_mask] - 0.98))
    cp_u_te = cp_surf[:, upper_mask][:, idx_u]
    cp_l_te = cp_surf[:, lower_mask][:, idx_l]
    kutta_jump = float(torch.abs(cp_u_te - cp_l_te).mean().item())

    # 5. Symmetry check at alpha == 0 (if any alpha=0 cases in batch)
    alpha0_mask = torch.abs(alpha_deg) < 1e-3
    sym_err_pct = float("nan")
    cl_alpha0 = float("nan")
    if alpha0_mask.any():
        cp0 = cp_pred[alpha0_mask, 0]
        cp0_flip = torch.flip(cp0, dims=[-2])
        rel_sym = torch.norm((cp0 - cp0_flip).reshape(cp0.shape[0], -1), dim=1) / (
            torch.norm(cp0.reshape(cp0.shape[0], -1), dim=1) + 1e-8
        )
        sym_err_pct = float(rel_sym.mean().item() * 100.0)
        cl_alpha0 = float(torch.abs(aero["cl"][alpha0_mask]).mean().item())

    # 6. Lift curve slope dCl/dalpha (if >= 2 distinct alphas)
    dcl_dalpha = float("nan")
    a_np = alpha_deg.detach().cpu().numpy()
    cl_np = aero["cl"].detach().cpu().numpy()
    if len(np.unique(np.round(a_np, 3))) >= 2:
        slope, _ = np.polyfit(a_np, cl_np, 1)
        dcl_dalpha = float(slope)

    results = {
        "max_cp_fluid": max_cp,
        "stagnation_x_mean": float(stag_x.mean().item()),
        "kutta_te_jump": kutta_jump,
        "symmetry_err_alpha0_pct": sym_err_pct,
        "cl_alpha0": cl_alpha0,
        "dcl_dalpha_per_deg": dcl_dalpha,
    }

    if u_pred is not None and v_pred is not None:
        div_stats = compute_discrete_divergence(u_pred, v_pred, dx=dx, dy=dy, sdf=sdf)
        results["continuity_residual_rel"] = float(div_stats["rel_continuity_residual"].mean().item())

    return results
