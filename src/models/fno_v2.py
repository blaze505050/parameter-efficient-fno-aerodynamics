"""Unified SAROD 2026 v2 model composing baseline FNO + toggleable Upgrades A & B."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from src.aerodynamics.geometry import AirfoilSurfaceGeometry
from src.config import ExperimentConfig
from src.models.fno import SARODFNO
from src.upgrades.skin_friction_head import SkinFrictionHead
from src.upgrades.streamfunction import StreamfunctionHead
from src.upgrades.surface_head import DualHeadSurfaceDecoder


class SARODFNOv2(nn.Module):
    """Modular v2 surrogate supporting Upgrade A (surface + Cf head) and Upgrade B (streamfunction)."""

    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_surface = cfg.upgrades.surface_head.enabled
        self.use_skin_friction = cfg.upgrades.surface_head.skin_friction
        self.use_streamfunction = cfg.upgrades.streamfunction_head.enabled

        # If streamfunction is enabled, main projection predicts Cp only (1 channel),
        # while StreamfunctionHead derives exact divergence-free (u, v).
        out_ch = 1 if self.use_streamfunction else len(cfg.data.target_fields)
        self.backbone = SARODFNO(
            variant=cfg.model.variant,
            in_channels=cfg.data.in_channels,
            out_channels=out_ch,
            width=cfg.model.width,
            depth=cfg.model.depth,
            modes1=cfg.model.modes1,
            modes2=cfg.model.modes2,
            padding=cfg.model.padding,
            proj_hidden=cfg.model.proj_hidden,
            tucker_ranks=cfg.model.tucker_ranks,
            spark_rank=cfg.model.spark_rank,
            spark_poly_degree=cfg.model.spark_poly_degree,
        )

        self.surface_head: Optional[DualHeadSurfaceDecoder] = None
        self.skin_friction_head: Optional[SkinFrictionHead] = None
        if self.use_surface:
            self.surface_head = DualHeadSurfaceDecoder(
                latent_dim=cfg.model.width,
                hidden_dim=cfg.upgrades.surface_head.hidden_dim,
                n_surface_points=cfg.upgrades.surface_head.n_surface_points,
                cgrid_mode=cfg.upgrades.surface_head.cgrid_mode,
            )
            if self.use_skin_friction:
                self.skin_friction_head = SkinFrictionHead(
                    latent_dim=cfg.model.width,
                    hidden_dim=cfg.upgrades.surface_head.hidden_dim,
                )

        self.stream_head: Optional[StreamfunctionHead] = None
        if self.use_streamfunction:
            self.stream_head = StreamfunctionHead(
                latent_dim=cfg.model.width,
                hidden_dim=cfg.upgrades.streamfunction_head.hidden_dim,
                x_bounds=cfg.data.x_bounds,
                y_bounds=cfg.data.y_bounds,
            )

        self._geom: Optional[AirfoilSurfaceGeometry] = None

    def _get_geom(self, device: torch.device) -> AirfoilSurfaceGeometry:
        if self._geom is None or self._geom.x_mid.device != device:
            self._geom = AirfoilSurfaceGeometry.create(
                n_faces=self.cfg.upgrades.surface_head.n_surface_points,
                device=device,
            )
        return self._geom

    def forward(
        self,
        x: torch.Tensor,
        geom: Optional[AirfoilSurfaceGeometry] = None,
        onnx_safe: bool = False,
        mask_body_velocity: bool = False,
    ) -> Dict[str, Optional[torch.Tensor]]:
        feat = self.backbone.forward_features(x, onnx_safe=onnx_safe)
        main_out = self.backbone.proj(feat)

        cp_grid = main_out[:, 0:1]
        psi = None
        if self.stream_head is not None:
            sdf = x[:, 2:3] if mask_body_velocity else None
            u, v, psi = self.stream_head(feat, sdf=sdf)
            field = torch.cat([cp_grid, u, v], dim=1)
        else:
            field = main_out

        cp_surface = None
        cf_surface = None
        cd_f = None
        if self.surface_head is not None:
            g = geom or self._get_geom(x.device)
            alpha_norm = x[:, 3, 0, 0]
            re_norm = x[:, 4, 0, 0]
            cp_surface = self.surface_head(
                feat,
                cp_grid,
                alpha_norm=alpha_norm,
                re_norm=re_norm,
                geom=g,
                x_bounds=self.cfg.data.x_bounds,
                y_bounds=self.cfg.data.y_bounds,
            )
            if self.skin_friction_head is not None:
                latent_surf = self.surface_head.sample_surface_features(
                    feat, g, x_bounds=self.cfg.data.x_bounds, y_bounds=self.cfg.data.y_bounds
                )
                cf_out = self.skin_friction_head(
                    latent_surf,
                    cp_surface,
                    geom=g,
                    re_norm=re_norm,
                    alpha_deg=alpha_norm * 12.0,
                )
                cf_surface = cf_out["cf_surface"]
                cd_f = cf_out["cd_f"]

        return {
            "field": field,
            "cp_surface": cp_surface,
            "cf_surface": cf_surface,
            "cd_f": cd_f,
            "psi": psi,
        }
