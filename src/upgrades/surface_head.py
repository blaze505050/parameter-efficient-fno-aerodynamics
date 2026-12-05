"""Upgrade A: Dual-Head Surface Decoder for wall suction-peak recovery."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.aerodynamics.geometry import AirfoilSurfaceGeometry


class DualHeadSurfaceDecoder(nn.Module):
    """Samples latent FNO features at exact 512 airfoil wall coordinates and refines Cp.

    Addresses SAROD 2026 Limitation #1: the 128x128 Cartesian grid (dx ~ 0.016c)
    clips the leading-edge suction peak and causes a ~0.010 Cl offset vs. wall CFD.
    """

    def __init__(
        self,
        latent_dim: int = 24,
        hidden_dim: int = 64,
        n_surface_points: int = 512,
        cgrid_mode: bool = False,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.n_surface_points = n_surface_points
        self.cgrid_mode = cgrid_mode

        # Inputs per surface point: latent_dim + (x, y, nx, ny, alpha_norm, re_norm) + 4 LE Fourier features
        in_features = latent_dim + 6 + 4
        self.mlp = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def sample_surface_features(
        self,
        latent_feat: torch.Tensor,
        geom: AirfoilSurfaceGeometry,
        x_bounds: Tuple[float, float] = (-0.5, 1.5),
        y_bounds: Tuple[float, float] = (-0.6, 0.6),
    ) -> torch.Tensor:
        """Sample latent FNO features at the 512 airfoil surface coordinates -> (B, N, W)."""
        b = latent_feat.shape[0]
        if self.cgrid_mode and latent_feat.shape[-1] == self.n_surface_points:
            return latent_feat[:, :, 0, :].transpose(1, 2)
        x_min, x_max = x_bounds
        y_min, y_max = y_bounds
        gx = 2.0 * (geom.x_mid - x_min) / (x_max - x_min) - 1.0
        gy = 2.0 * (geom.y_mid - y_min) / (y_max - y_min) - 1.0
        grid = torch.stack([gx, gy], dim=-1).view(1, 1, -1, 2).expand(b, -1, -1, -1)
        return F.grid_sample(latent_feat, grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(2).transpose(1, 2)

    @staticmethod
    def build_curvilinear_bl_grid(
        geom: AirfoilSurfaceGeometry, n_eta: int = 32, bl_thickness: float = 0.08, beta: float = 3.5
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate boundary-layer-stretched normal coordinates (X_bl, Y_bl) of shape (n_eta, N_surf)."""
        eta = torch.linspace(0.0, 1.0, n_eta, device=geom.x_mid.device, dtype=geom.x_mid.dtype)
        dist = bl_thickness * (torch.exp(beta * eta) - 1.0) / (torch.exp(torch.tensor(beta, device=eta.device)) - 1.0)
        x_bl = geom.x_mid.unsqueeze(0) + dist.unsqueeze(1) * geom.nx.unsqueeze(0)
        y_bl = geom.y_mid.unsqueeze(0) + dist.unsqueeze(1) * geom.ny.unsqueeze(0)
        return x_bl, y_bl

    def forward(
        self,
        latent_feat: torch.Tensor,
        grid_cp: torch.Tensor,
        alpha_norm: torch.Tensor,
        re_norm: torch.Tensor,
        geom: AirfoilSurfaceGeometry,
        x_bounds: Tuple[float, float] = (-0.5, 1.5),
        y_bounds: Tuple[float, float] = (-0.6, 0.6),
    ) -> torch.Tensor:
        """Predict refined surface Cp of shape (B, N_surface_points)."""
        b = latent_feat.shape[0]
        if self.cgrid_mode and latent_feat.shape[-1] == self.n_surface_points:
            # Direct wall slice j=0 in structured C-grid mode
            sampled_feat = latent_feat[:, :, 0, :]  # (B, W, N)
            base_cp = grid_cp[:, 0, 0, :]           # (B, N)
        else:
            x_min, x_max = x_bounds
            y_min, y_max = y_bounds
            gx = 2.0 * (geom.x_mid - x_min) / (x_max - x_min) - 1.0
            gy = 2.0 * (geom.y_mid - y_min) / (y_max - y_min) - 1.0
            grid = torch.stack([gx, gy], dim=-1).view(1, 1, -1, 2).expand(b, -1, -1, -1)
            sampled_feat = F.grid_sample(latent_feat, grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(2)
            base_cp = F.grid_sample(grid_cp, grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(2).squeeze(1)

        # (B, N, W)
        feat_bnw = sampled_feat.transpose(1, 2)
        n_pts = feat_bnw.shape[1]

        # Surface geometric & condition encoding
        x_m = geom.x_mid.view(1, n_pts, 1).expand(b, -1, -1)
        y_m = geom.y_mid.view(1, n_pts, 1).expand(b, -1, -1)
        nx_m = geom.nx.view(1, n_pts, 1).expand(b, -1, -1)
        ny_m = geom.ny.view(1, n_pts, 1).expand(b, -1, -1)
        a_m = alpha_norm.view(b, 1, 1).expand(-1, n_pts, -1)
        r_m = re_norm.view(b, 1, 1).expand(-1, n_pts, -1)

        # Leading-edge sqrt/log-like multi-scale coordinate features to resolve suction peak
        le_feats = torch.cat(
            [
                torch.sin(torch.pi * x_m),
                torch.cos(torch.pi * x_m),
                torch.sin(4.0 * torch.pi * x_m),
                torch.sqrt(torch.clamp(x_m, min=1e-5)),
            ],
            dim=-1,
        )

        mlp_in = torch.cat([feat_bnw, x_m, y_m, nx_m, ny_m, a_m, r_m, le_feats], dim=-1)
        delta_cp = self.mlp(mlp_in).squeeze(-1)
        return base_cp + delta_cp
