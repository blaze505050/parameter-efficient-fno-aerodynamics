"""Upgrade A: 1D Surface Skin-Friction Head (Cf) & Total Drag (Cd = Cd,p + Cd,f)."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from src.aerodynamics.geometry import AirfoilSurfaceGeometry


class SkinFrictionHead(nn.Module):
    """Predicts wall skin-friction coefficient Cf(s) along 512 airfoil faces.

    Uses boundary-layer-aware surface inputs:
      [s_norm, x_mid, y_mid, curvature, cp_surf, dcp_ds, re_norm]
    combined with sampled latent FNO features to predict Cf(s) and integrate
    viscous drag Cd,f = sum_f Cf_f * t_x,f * ds_f (along chordwise tangent),
    rotated by angle of attack alpha.
    """

    def __init__(self, latent_dim: int = 24, hidden_dim: int = 64) -> None:
        super().__init__()
        in_dim = latent_dim + 7
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        latent_surf: torch.Tensor,
        cp_surf: torch.Tensor,
        geom: AirfoilSurfaceGeometry,
        re_norm: torch.Tensor,
        alpha_deg: torch.Tensor,
        curvature: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute Cf(s) and integrated skin-friction drag Cd,f.

        Args:
            latent_surf: (B, N_faces, W) latent features at airfoil surface.
            cp_surf: (B, N_faces) surface pressure coefficient.
            geom: AirfoilSurfaceGeometry.
            re_norm: (B,) Re / 6e6.
            alpha_deg: (B,) angle of attack in degrees.
        """
        b, n_pts, _ = latent_surf.shape
        ds = geom.ds.clamp(min=1e-6)
        s_cum = torch.cumsum(ds, dim=0)
        s_norm = (s_cum / s_cum[-1]).view(1, n_pts, 1).expand(b, -1, -1)

        x_m = geom.x_mid.view(1, n_pts, 1).expand(b, -1, -1)
        y_m = geom.y_mid.view(1, n_pts, 1).expand(b, -1, -1)
        kap = (
            curvature.view(1, n_pts, 1).expand(b, -1, -1)
            if curvature is not None
            else torch.zeros_like(x_m)
        )
        cp_m = cp_surf.unsqueeze(-1)
        # Central arc-length pressure gradient dCp / ds
        cp_pad = torch.cat([cp_surf[:, -1:], cp_surf, cp_surf[:, :1]], dim=-1)
        dcp_ds = ((cp_pad[:, 2:] - cp_pad[:, :-2]) / (2.0 * ds.view(1, n_pts))).unsqueeze(-1)
        re_m = re_norm.view(b, 1, 1).expand(-1, n_pts, -1)

        inp = torch.cat([latent_surf, s_norm, x_m, y_m, kap, cp_m, dcp_ds, re_m], dim=-1)
        # Softplus keeps Cf physically non-negative over attached boundary layers (with small sign slack if needed)
        cf_surf = torch.nn.functional.softplus(self.mlp(inp).squeeze(-1)) * 0.02

        # Wall shear tangent vector points downstream:
        # Upper (y >= 0): downstream is +x; Lower (y < 0): downstream is +x.
        # Outward normal (nx, ny): tangent pointing +x has tx = |ny|, ty = -sign(ny)*nx
        tx = torch.abs(geom.ny)
        ty = -torch.sign(geom.ny) * geom.nx

        ca_f = torch.sum(cf_surf * tx.unsqueeze(0) * geom.ds.unsqueeze(0), dim=-1)
        cn_f = torch.sum(cf_surf * ty.unsqueeze(0) * geom.ds.unsqueeze(0), dim=-1)
        a_rad = alpha_deg * (torch.pi / 180.0)
        cd_f = ca_f * torch.cos(a_rad) + cn_f * torch.sin(a_rad)
        cl_f = cn_f * torch.cos(a_rad) - ca_f * torch.sin(a_rad)
        return {"cf_surface": cf_surf, "cd_f": cd_f, "cl_f": cl_f}
