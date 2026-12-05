"""Upgrade B: Physics-Informed Loss combining Rel-L2, continuity, Bernoulli, Kutta, and surface Cp."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.aerodynamics.geometry import AirfoilSurfaceGeometry, sample_surface_from_grid
from src.physics.checks import compute_discrete_divergence


def relative_l2_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    b = pred.shape[0]
    diff = torch.norm((pred - target).reshape(b, -1), p=2, dim=1)
    norm = torch.norm(target.reshape(b, -1), p=2, dim=1) + eps
    return torch.mean(diff / norm)


class PhysicsInformedLoss(nn.Module):
    """Combined data + aerodynamic physics loss."""

    def __init__(
        self,
        lambda_rel_l2: float = 1.0,
        lambda_continuity: float = 0.1,
        lambda_bernoulli: float = 0.05,
        lambda_kutta: float = 0.05,
        lambda_surface: float = 0.5,
        x_bounds: Tuple[float, float] = (-0.5, 1.5),
        y_bounds: Tuple[float, float] = (-0.6, 0.6),
    ) -> None:
        super().__init__()
        self.lambda_rel_l2 = lambda_rel_l2
        self.lambda_continuity = lambda_continuity
        self.lambda_bernoulli = lambda_bernoulli
        self.lambda_kutta = lambda_kutta
        self.lambda_surface = lambda_surface
        self.x_bounds = x_bounds
        self.y_bounds = y_bounds

    def forward(
        self,
        pred_field: torch.Tensor,
        target_field: torch.Tensor,
        geom: AirfoilSurfaceGeometry,
        sdf: Optional[torch.Tensor] = None,
        pred_surface_cp: Optional[torch.Tensor] = None,
        target_surface_cp: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_rel_l2 = relative_l2_loss(pred_field, target_field)
        total = self.lambda_rel_l2 * loss_rel_l2
        logs: Dict[str, float] = {"rel_l2": float(loss_rel_l2.detach().item())}

        cp_pred = pred_field[:, 0:1]

        # 1. Bernoulli upper bound penalty: max Cp <= 1.0 in fluid
        if self.lambda_bernoulli > 0.0:
            excess = F.relu(cp_pred - 1.0)
            if sdf is not None:
                fluid = (sdf > 0.0).float()
                if fluid.dim() == 3:
                    fluid = fluid.unsqueeze(1)
                loss_bern = (excess ** 2 * fluid).sum() / fluid.sum().clamp(min=1.0)
            else:
                loss_bern = torch.mean(excess ** 2)
            total = total + self.lambda_bernoulli * loss_bern
            logs["bernoulli"] = float(loss_bern.detach().item())

        # 2. Kutta trailing-edge pressure continuity at x = 0.98c
        if self.lambda_kutta > 0.0:
            cp_surf = (
                pred_surface_cp
                if pred_surface_cp is not None
                else sample_surface_from_grid(cp_pred, geom, self.x_bounds, self.y_bounds).squeeze(1)
            )
            upper_mask = geom.is_upper
            lower_mask = ~geom.is_upper
            idx_u = torch.argmin(torch.abs(geom.x_mid[upper_mask] - 0.98))
            idx_l = torch.argmin(torch.abs(geom.x_mid[lower_mask] - 0.98))
            loss_kutta = torch.mean((cp_surf[:, upper_mask][:, idx_u] - cp_surf[:, lower_mask][:, idx_l]) ** 2)
            total = total + self.lambda_kutta * loss_kutta
            logs["kutta"] = float(loss_kutta.detach().item())

        # 3. Continuity residual (if velocity channels u, v are present)
        if self.lambda_continuity > 0.0 and pred_field.shape[1] >= 3:
            _, _, ny, nx = pred_field.shape
            dx = (self.x_bounds[1] - self.x_bounds[0]) / float(nx - 1)
            dy = (self.y_bounds[1] - self.y_bounds[0]) / float(ny - 1)
            div_stats = compute_discrete_divergence(
                pred_field[:, 1:2], pred_field[:, 2:3], dx=dx, dy=dy, sdf=sdf
            )
            loss_cont = torch.mean(div_stats["rel_continuity_residual"] ** 2)
            total = total + self.lambda_continuity * loss_cont
            logs["continuity"] = float(loss_cont.detach().item())

        # 4. Surface Cp supervision (Upgrade A)
        if self.lambda_surface > 0.0 and pred_surface_cp is not None and target_surface_cp is not None:
            loss_surf = relative_l2_loss(pred_surface_cp, target_surface_cp)
            total = total + self.lambda_surface * loss_surf
            logs["surface_rel_l2"] = float(loss_surf.detach().item())

        logs["total"] = float(total.detach().item())
        return total, logs
