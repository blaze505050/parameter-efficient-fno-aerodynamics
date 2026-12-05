"""NACA0012 geometry, signed wall distance, and 512-face aerodynamic integration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def naca0012_half_thickness(x: np.ndarray) -> np.ndarray:
    """Closed-trailing-edge NACA0012 half-thickness distribution for x in [0, 1]."""
    xc = np.clip(x, 0.0, 1.0)
    return 0.6 * (
        0.2969 * np.sqrt(xc)
        - 0.1260 * xc
        - 0.3516 * (xc ** 2)
        + 0.2843 * (xc ** 3)
        - 0.1036 * (xc ** 4)
    )


def naca0012_surface_nodes(n_faces: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    """Generate cosine-clustered closed NACA0012 contour nodes (n_faces + 1 points).

    Walks clockwise or counter-clockwise around the closed airfoil:
    TE (1, 0) -> upper surface -> LE (0, 0) -> lower surface -> TE (1, 0).
    """
    n_half = n_faces // 2
    theta = np.linspace(0.0, np.pi, n_half + 1)
    xc = 0.5 * (1.0 - np.cos(theta))  # 0 (LE) -> 1 (TE)
    yt = naca0012_half_thickness(xc)

    # Counter-clockwise loop: TE -> upper (TE->LE) -> lower (LE->TE)
    x_upper = xc[::-1]
    y_upper = yt[::-1]
    x_lower = xc[1:]
    y_lower = -yt[1:]

    x_nodes = np.concatenate([x_upper, x_lower]).astype(np.float32)
    y_nodes = np.concatenate([y_upper, y_lower]).astype(np.float32)
    return x_nodes, y_nodes


@dataclass
class AirfoilSurfaceGeometry:
    """512-face NACA0012 surface discretization for vectorized force/moment integration."""

    x_mid: torch.Tensor      # (N,)
    y_mid: torch.Tensor      # (N,)
    ds: torch.Tensor         # (N,)
    nx: torch.Tensor         # (N,) outward unit normal x
    ny: torch.Tensor         # (N,) outward unit normal y
    is_upper: torch.Tensor   # (N,) bool

    @classmethod
    def create(cls, n_faces: int = 512, device: str | torch.device = "cpu") -> "AirfoilSurfaceGeometry":
        x_nodes, y_nodes = naca0012_surface_nodes(n_faces)
        dx = x_nodes[1:] - x_nodes[:-1]
        dy = y_nodes[1:] - y_nodes[:-1]
        ds = np.sqrt(dx ** 2 + dy ** 2)

        # For CCW contour (TE->upper->LE->lower->TE), outward normal is (-dy, dx)/ds?
        # Check upper surface: going TE->LE, dx < 0, dy > 0 near TE. (-dy, dx) points inward!
        # So outward normal for CCW contour is (dy, -dx)/ds:
        # Upper TE->LE: dx < 0 -> -dx > 0 (upward ny > 0). Lower LE->TE: dx > 0 -> -dx < 0 (downward ny < 0).
        nx = dy / (ds + 1e-12)
        ny = -dx / (ds + 1e-12)
        x_mid = 0.5 * (x_nodes[:-1] + x_nodes[1:])
        y_mid = 0.5 * (y_nodes[:-1] + y_nodes[1:])
        is_upper = y_mid >= 0.0

        dev = torch.device(device)
        return cls(
            x_mid=torch.tensor(x_mid, dtype=torch.float32, device=dev),
            y_mid=torch.tensor(y_mid, dtype=torch.float32, device=dev),
            ds=torch.tensor(ds, dtype=torch.float32, device=dev),
            nx=torch.tensor(nx, dtype=torch.float32, device=dev),
            ny=torch.tensor(ny, dtype=torch.float32, device=dev),
            is_upper=torch.tensor(is_upper, dtype=torch.bool, device=dev),
        )

    def to(self, device: str | torch.device) -> "AirfoilSurfaceGeometry":
        dev = torch.device(device)
        return AirfoilSurfaceGeometry(
            x_mid=self.x_mid.to(dev),
            y_mid=self.y_mid.to(dev),
            ds=self.ds.to(dev),
            nx=self.nx.to(dev),
            ny=self.ny.to(dev),
            is_upper=self.is_upper.to(dev),
        )


def compute_signed_wall_distance(x_grid: np.ndarray, y_grid: np.ndarray, n_samples: int = 512) -> np.ndarray:
    """Compute exact signed Euclidean distance to the closed NACA0012 surface.

    Negative inside the airfoil, positive outside.
    """
    x_surf, y_surf = naca0012_surface_nodes(n_samples)
    pts_x = x_grid.ravel()[:, None]
    pts_y = y_grid.ravel()[:, None]
    dist2 = (pts_x - x_surf[None, :]) ** 2 + (pts_y - y_surf[None, :]) ** 2
    min_dist = np.sqrt(dist2.min(axis=1)).reshape(x_grid.shape)

    inside = (x_grid >= 0.0) & (x_grid <= 1.0) & (np.abs(y_grid) <= naca0012_half_thickness(x_grid))
    sdf = np.where(inside, -min_dist, min_dist)
    return sdf.astype(np.float32)


def sample_surface_from_grid(
    field: torch.Tensor,
    geom: AirfoilSurfaceGeometry,
    x_bounds: Tuple[float, float] = (-0.5, 1.5),
    y_bounds: Tuple[float, float] = (-0.6, 0.6),
) -> torch.Tensor:
    """Bilinearly sample a grid field (B, C, H, W) at the 512 airfoil wall faces.

    Grid convention: dim -2 (H) corresponds to y, dim -1 (W) corresponds to x,
    or if meshgrid('xy'), H=ny, W=nx. Returns tensor of shape (B, C, N_faces).
    """
    b = field.shape[0]
    x_min, x_max = x_bounds
    y_min, y_max = y_bounds
    gx = 2.0 * (geom.x_mid - x_min) / (x_max - x_min) - 1.0
    gy = 2.0 * (geom.y_mid - y_min) / (y_max - y_min) - 1.0
    grid = torch.stack([gx, gy], dim=-1).view(1, 1, -1, 2).expand(b, -1, -1, -1)
    sampled = F.grid_sample(field, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return sampled.squeeze(2)  # (B, C, N_faces)


def integrate_surface_coefficients(
    cp_surface: torch.Tensor,
    alpha_deg: torch.Tensor,
    geom: AirfoilSurfaceGeometry,
    x_ref: float = 0.25,
) -> Dict[str, torch.Tensor]:
    """Integrate surface Cp over 512 wall faces into Cl, Cdp, and Cm_{c/4}.

    Args:
        cp_surface: (B, N_faces) pressure coefficient on wall faces.
        alpha_deg: (B,) angle of attack in degrees.
        geom: AirfoilSurfaceGeometry on matching device.
        x_ref: Moment reference chordwise location (0.25 = quarter-chord).
    """
    if cp_surface.dim() == 3:
        cp_surface = cp_surface.squeeze(1)

    # Force per unit span: F = - \oint Cp n ds
    cn = -torch.sum(cp_surface * geom.ny.unsqueeze(0) * geom.ds.unsqueeze(0), dim=-1)
    ca = -torch.sum(cp_surface * geom.nx.unsqueeze(0) * geom.ds.unsqueeze(0), dim=-1)

    alpha_rad = alpha_deg * (torch.pi / 180.0)
    cos_a = torch.cos(alpha_rad)
    sin_a = torch.sin(alpha_rad)

    cl = cn * cos_a - ca * sin_a
    cdp = cn * sin_a + ca * cos_a

    # Pitching moment about (x_ref, 0), nose-up positive:
    # dM = -(x - x_ref) * dFy + y * dFx = Cp * [(x - x_ref) * ny - y * nx] ds
    arm = (geom.x_mid - x_ref) * geom.ny - geom.y_mid * geom.nx
    cm_c4 = torch.sum(cp_surface * arm.unsqueeze(0) * geom.ds.unsqueeze(0), dim=-1)

    return {"cl": cl, "cdp": cdp, "cm_c4": cm_c4, "cn": cn, "ca": ca}


def compute_aero_coefficients_from_field(
    cp_field: torch.Tensor,
    alpha_deg: torch.Tensor,
    geom: AirfoilSurfaceGeometry,
    x_bounds: Tuple[float, float] = (-0.5, 1.5),
    y_bounds: Tuple[float, float] = (-0.6, 0.6),
) -> Dict[str, torch.Tensor]:
    """Sample gridded Cp field at 512 wall faces and integrate Cl, Cdp, Cm_{c/4}."""
    if cp_field.dim() == 3:
        cp_field = cp_field.unsqueeze(1)
    cp_surf = sample_surface_from_grid(cp_field, geom, x_bounds=x_bounds, y_bounds=y_bounds)
    out = integrate_surface_coefficients(cp_surf[:, 0, :], alpha_deg, geom)
    out["cp_surface"] = cp_surf[:, 0, :]
    return out
