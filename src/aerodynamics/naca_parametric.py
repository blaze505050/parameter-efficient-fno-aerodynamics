"""Parametric NACA 4-digit (m, p, t) airfoil geometry, curvature, and differentiable SDF."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch

from src.aerodynamics.geometry import AirfoilSurfaceGeometry


def naca4_surface_nodes_np(
    m: float = 0.0,
    p: float = 0.4,
    t: float = 0.12,
    n_faces: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate closed-TE NACA 4-digit (m, p, t) contour nodes & arc-length curvature.

    Returns (x_nodes, y_nodes, curvature_at_midpoints).
    """
    n_half = n_faces // 2
    theta = np.linspace(0.0, np.pi, n_half + 1)
    xc = 0.5 * (1.0 - np.cos(theta))
    yt = 5.0 * t * (
        0.2969 * np.sqrt(np.clip(xc, 0.0, 1.0))
        - 0.1260 * xc
        - 0.3516 * (xc ** 2)
        + 0.2843 * (xc ** 3)
        - 0.1036 * (xc ** 4)
    )

    if abs(m) > 1e-8 and 0.0 < p < 1.0:
        yc = np.where(
            xc < p,
            (m / (p ** 2)) * (2.0 * p * xc - xc ** 2),
            (m / ((1.0 - p) ** 2)) * ((1.0 - 2.0 * p) + 2.0 * p * xc - xc ** 2),
        )
        dyc_dx = np.where(
            xc < p,
            (2.0 * m / (p ** 2)) * (p - xc),
            (2.0 * m / ((1.0 - p) ** 2)) * (p - xc),
        )
        ang = np.arctan(dyc_dx)
    else:
        yc = np.zeros_like(xc)
        ang = np.zeros_like(xc)

    xu = xc - yt * np.sin(ang)
    yu = yc + yt * np.cos(ang)
    xl = xc + yt * np.sin(ang)
    yl = yc - yt * np.cos(ang)

    x_nodes = np.concatenate([xu[::-1], xl[1:]]).astype(np.float32)
    y_nodes = np.concatenate([yu[::-1], yl[1:]]).astype(np.float32)

    # Discrete curvature kappa at midpoints
    dx = np.gradient(x_nodes)
    dy = np.gradient(y_nodes)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    kappa_nodes = (dx * ddy - dy * ddx) / np.maximum((dx ** 2 + dy ** 2) ** 1.5, 1e-8)
    kappa_mid = 0.5 * (kappa_nodes[:-1] + kappa_nodes[1:])
    return x_nodes, y_nodes, kappa_mid.astype(np.float32)


def build_naca4_surface_geometry(
    m: float = 0.0,
    p: float = 0.4,
    t: float = 0.12,
    n_faces: int = 512,
    device: str | torch.device = "cpu",
) -> Tuple[AirfoilSurfaceGeometry, torch.Tensor]:
    """Build AirfoilSurfaceGeometry and curvature tensor for arbitrary NACA 4-digit (m, p, t)."""
    x_nodes, y_nodes, kappa = naca4_surface_nodes_np(m=m, p=p, t=t, n_faces=n_faces)
    dx = x_nodes[1:] - x_nodes[:-1]
    dy = y_nodes[1:] - y_nodes[:-1]
    ds = np.sqrt(dx ** 2 + dy ** 2)
    nx = dy / (ds + 1e-12)
    ny = -dx / (ds + 1e-12)
    x_mid = 0.5 * (x_nodes[:-1] + x_nodes[1:])
    y_mid = 0.5 * (y_nodes[:-1] + y_nodes[1:])
    is_upper = y_mid >= 0.0

    dev = torch.device(device)
    geom = AirfoilSurfaceGeometry(
        x_mid=torch.tensor(x_mid, dtype=torch.float32, device=dev),
        y_mid=torch.tensor(y_mid, dtype=torch.float32, device=dev),
        ds=torch.tensor(ds, dtype=torch.float32, device=dev),
        nx=torch.tensor(nx, dtype=torch.float32, device=dev),
        ny=torch.tensor(ny, dtype=torch.float32, device=dev),
        is_upper=torch.tensor(is_upper, dtype=torch.bool, device=dev),
    )
    return geom, torch.tensor(kappa, dtype=torch.float32, device=dev)


def compute_naca4_sdf_torch(
    x_grid: torch.Tensor,
    y_grid: torch.Tensor,
    m: torch.Tensor,
    p: torch.Tensor,
    t: torch.Tensor,
    n_surf: int = 128,
) -> torch.Tensor:
    """Differentiable signed wall distance field on (H, W) grid w.r.t. NACA (m, p, t).

    Used by DifferentiableShapeOptimizer to backpropagate gradients from FNO
    flow predictions straight to NACA 4-digit camber & thickness parameters.
    """
    device = x_grid.device
    theta = torch.linspace(0.0, torch.pi, n_surf // 2 + 1, device=device, dtype=torch.float32)
    xc = 0.5 * (1.0 - torch.cos(theta))
    yt = 5.0 * t * (
        0.2969 * torch.sqrt(torch.clamp(xc, min=1e-6))
        - 0.1260 * xc
        - 0.3516 * (xc ** 2)
        + 0.2843 * (xc ** 3)
        - 0.1036 * (xc ** 4)
    )

    p_clamped = torch.clamp(p, 0.15, 0.75)
    yc = torch.where(
        xc < p_clamped,
        (m / (p_clamped ** 2)) * (2.0 * p_clamped * xc - xc ** 2),
        (m / ((1.0 - p_clamped) ** 2)) * ((1.0 - 2.0 * p_clamped) + 2.0 * p_clamped * xc - xc ** 2),
    )

    sx = torch.cat([xc.flip(0), xc[1:]])
    sy = torch.cat([(yc + yt).flip(0), (yc - yt)[1:]])

    pts_x = x_grid.reshape(-1, 1)
    pts_y = y_grid.reshape(-1, 1)
    dist2 = (pts_x - sx.view(1, -1)) ** 2 + (pts_y - sy.view(1, -1)) ** 2
    # Smooth soft-min distance for clean differentiability near corners
    min_dist = torch.sqrt(torch.clamp(dist2.min(dim=1).values, min=1e-10)).reshape(x_grid.shape)

    # Inside indicator (non-differentiable sign, smooth magnitude gradient)
    xc_g = torch.clamp(x_grid, 0.0, 1.0)
    yt_g = 5.0 * t * (
        0.2969 * torch.sqrt(torch.clamp(xc_g, min=1e-6))
        - 0.1260 * xc_g
        - 0.3516 * (xc_g ** 2)
        + 0.2843 * (xc_g ** 3)
        - 0.1036 * (xc_g ** 4)
    )
    yc_g = torch.where(
        xc_g < p_clamped,
        (m / (p_clamped ** 2)) * (2.0 * p_clamped * xc_g - xc_g ** 2),
        (m / ((1.0 - p_clamped) ** 2)) * ((1.0 - 2.0 * p_clamped) + 2.0 * p_clamped * xc_g - xc_g ** 2),
    )
    inside = (x_grid >= 0.0) & (x_grid <= 1.0) & (torch.abs(y_grid - yc_g) <= yt_g)
    sign = torch.where(inside, -1.0, 1.0).detach()
    return sign * min_dist
