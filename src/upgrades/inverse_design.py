"""Upgrade C: Differentiable Inverse Design, Newton-Raphson Trim, FD Validation & Shape Optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from src.aerodynamics.geometry import (
    AirfoilSurfaceGeometry,
    compute_aero_coefficients_from_field,
    integrate_surface_coefficients,
)
from src.aerodynamics.naca_parametric import compute_naca4_sdf_torch
from src.aerodynamics.wing_tail import WingTailGeometry, compute_wing_tail_loads


@dataclass
class TailPlaneConfig(WingTailGeometry):
    """Alias preserving backward compatibility while inheriting full WingTailGeometry."""


class DifferentiableTrimOptimizer:
    """Solves inverse aerodynamic & longitudinal trim queries via PyTorch autograd & Newton-Raphson."""

    def __init__(
        self,
        model: nn.Module,
        base_spatial_channels: torch.Tensor,
        geom: AirfoilSurfaceGeometry,
        x_bounds: Tuple[float, float] = (-0.5, 1.5),
        y_bounds: Tuple[float, float] = (-0.6, 0.6),
    ) -> None:
        self.model = model
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.base_spatial = base_spatial_channels
        self.geom = geom
        self.x_bounds = x_bounds
        self.y_bounds = y_bounds

    def _build_input(self, alpha_deg: torch.Tensor, re_millions: torch.Tensor) -> torch.Tensor:
        b = alpha_deg.shape[0]
        _, _, h, w = self.base_spatial.shape
        spatial = self.base_spatial.expand(b, -1, -1, -1)
        aoa_chan = (alpha_deg / 12.0).view(b, 1, 1, 1).expand(b, 1, h, w)
        re_chan = (re_millions / 6.0).view(b, 1, 1, 1).expand(b, 1, h, w)
        return torch.cat([spatial, aoa_chan, re_chan], dim=1)

    def evaluate_wing_aero(
        self, alpha_deg: torch.Tensor, re_millions: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Differentiable forward pass returning wing Cl, Cdp, Cm_{c/4}."""
        x_in = self._build_input(alpha_deg, re_millions)
        out = self.model(x_in)
        if isinstance(out, dict):
            cp_field = out["field"][:, 0:1]
            if "cp_surface" in out and out["cp_surface"] is not None:
                aero = integrate_surface_coefficients(out["cp_surface"], alpha_deg, self.geom)
                aero["cp_field"] = cp_field
                return aero
        else:
            cp_field = out[:, 0:1]
        aero = compute_aero_coefficients_from_field(
            cp_field, alpha_deg, self.geom, x_bounds=self.x_bounds, y_bounds=self.y_bounds
        )
        aero["cp_field"] = cp_field
        return aero

    def compare_autograd_vs_fd_gradients(
        self, alpha_val: float = 5.0, re_millions: float = 4.0, eps: float = 1e-3
    ) -> Dict[str, float]:
        """Validate PyTorch autograd (dCl/dalpha, dCm/dalpha) against central finite differences."""
        alpha_t = torch.tensor([alpha_val], dtype=torch.float32, device=self.base_spatial.device, requires_grad=True)
        re_t = torch.tensor([re_millions], dtype=torch.float32, device=self.base_spatial.device)
        aero = self.evaluate_wing_aero(alpha_t, re_t)
        dcl_ad = float(torch.autograd.grad(aero["cl"][0], alpha_t, retain_graph=True)[0].item())
        dcm_ad = float(torch.autograd.grad(aero["cm_c4"][0], alpha_t)[0].item())

        with torch.no_grad():
            ap = self.evaluate_wing_aero(torch.tensor([alpha_val + eps], device=self.base_spatial.device), re_t)
            am = self.evaluate_wing_aero(torch.tensor([alpha_val - eps], device=self.base_spatial.device), re_t)
        dcl_fd = float((ap["cl"][0] - am["cl"][0]).item() / (2.0 * eps))
        dcm_fd = float((ap["cm_c4"][0] - am["cm_c4"][0]).item() / (2.0 * eps))
        return {
            "dcl_dalpha_autograd": dcl_ad,
            "dcl_dalpha_fd": dcl_fd,
            "dcl_abs_diff": abs(dcl_ad - dcl_fd),
            "dcm_dalpha_autograd": dcm_ad,
            "dcm_dalpha_fd": dcm_fd,
            "dcm_abs_diff": abs(dcm_ad - dcm_fd),
        }

    def optimize_single_airfoil_trim(
        self,
        target_cl: float,
        target_cm_c4: float | None = None,
        init_alpha_deg: float = 4.0,
        init_re_millions: float = 3.0,
        steps: int = 50,
        lr: float = 0.25,
        optimize_re: bool = False,
    ) -> Dict[str, object]:
        device = self.base_spatial.device
        alpha = torch.tensor([init_alpha_deg], dtype=torch.float32, device=device, requires_grad=True)
        re_m = torch.tensor([init_re_millions], dtype=torch.float32, device=device, requires_grad=optimize_re)
        params = [alpha] + ([re_m] if optimize_re else [])
        opt = torch.optim.Adam(params, lr=lr)
        history: List[Dict[str, float]] = []

        for step in range(steps):
            opt.zero_grad()
            aero = self.evaluate_wing_aero(alpha, re_m)
            loss = (aero["cl"][0] - target_cl) ** 2
            if target_cm_c4 is not None:
                loss = loss + (aero["cm_c4"][0] - target_cm_c4) ** 2
            loss.backward()
            opt.step()
            with torch.no_grad():
                alpha.clamp_(0.0, 12.0)
                if optimize_re:
                    re_m.clamp_(1.0, 6.0)
            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach().item()),
                    "alpha_deg": float(alpha.detach().item()),
                    "re_millions": float(re_m.detach().item()),
                    "cl": float(aero["cl"][0].detach().item()),
                    "cm_c4": float(aero["cm_c4"][0].detach().item()),
                }
            )
        return {
            "alpha_deg": float(alpha.detach().item()),
            "re_millions": float(re_m.detach().item()),
            "cl": history[-1]["cl"],
            "cm_c4": history[-1]["cm_c4"],
            "final_loss": history[-1]["loss"],
            "history": history,
        }

    def optimize_tailplane_trim(
        self,
        target_cl_total: float,
        re_millions: float = 4.0,
        tail_cfg: WingTailGeometry | None = None,
        init_alpha_deg: float = 5.0,
        init_tail_inc_deg: float = -1.5,
        steps: int = 60,
        lr: float = 0.2,
    ) -> Dict[str, object]:
        tcfg = tail_cfg or WingTailGeometry()
        device = self.base_spatial.device
        alpha = torch.tensor([init_alpha_deg], dtype=torch.float32, device=device, requires_grad=True)
        i_tail = torch.tensor([init_tail_inc_deg], dtype=torch.float32, device=device, requires_grad=True)
        re_t = torch.tensor([re_millions], dtype=torch.float32, device=device)
        opt = torch.optim.Adam([alpha, i_tail], lr=lr)
        history: List[Dict[str, float]] = []

        for step in range(steps):
            opt.zero_grad()
            wing = self.evaluate_wing_aero(alpha, re_t)
            alpha_tail = alpha * (1.0 - tcfg.downwash_deps_dalpha) - tcfg.epsilon_0_deg + i_tail
            tail = self.evaluate_wing_aero(alpha_tail, re_t)
            loads = compute_wing_tail_loads(
                wing["cl"][0], wing["cdp"][0], wing["cm_c4"][0], tail["cl"][0], tail["cdp"][0], tcfg
            )
            loss = (loads["cl_total"] - target_cl_total) ** 2 + 2.0 * (loads["cm_cg"] ** 2)
            loss.backward()
            opt.step()
            with torch.no_grad():
                alpha.clamp_(0.0, 12.0)
                i_tail.clamp_(-10.0, 10.0)
            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach().item()),
                    "alpha_deg": float(alpha.detach().item()),
                    "tail_incidence_deg": float(i_tail.detach().item()),
                    "cl_total": float(loads["cl_total"].detach().item()),
                    "cm_cg": float(loads["cm_cg"].detach().item()),
                }
            )
        return {
            "alpha_deg": float(alpha.detach().item()),
            "tail_incidence_deg": float(i_tail.detach().item()),
            "cl_total": history[-1]["cl_total"],
            "cm_cg": history[-1]["cm_cg"],
            "final_loss": history[-1]["loss"],
            "history": history,
        }

    def optimize_wing_tail_newton(
        self,
        target_cl_total: float,
        re_millions: float = 4.0,
        tail_cfg: WingTailGeometry | None = None,
        init_alpha_deg: float = 5.0,
        init_tail_inc_deg: float = -1.5,
        max_iter: int = 12,
        tol: float = 1e-5,
        damping: float = 0.8,
    ) -> Dict[str, object]:
        """Exact Newton-Raphson solver for (alpha*, delta_t*) using PyTorch autograd Jacobians."""
        tcfg = tail_cfg or WingTailGeometry()
        device = self.base_spatial.device
        x_vec = torch.tensor([init_alpha_deg, init_tail_inc_deg], dtype=torch.float32, device=device)
        re_t = torch.tensor([re_millions], dtype=torch.float32, device=device)
        history: List[Dict[str, float]] = []

        for it in range(max_iter):
            x_var = x_vec.clone().detach().requires_grad_(True)
            alpha = x_var[0:1]
            delta_t = x_var[1:2]
            wing = self.evaluate_wing_aero(alpha, re_t)
            alpha_tail = alpha * (1.0 - tcfg.downwash_deps_dalpha) - tcfg.epsilon_0_deg + delta_t
            tail = self.evaluate_wing_aero(alpha_tail, re_t)
            loads = compute_wing_tail_loads(
                wing["cl"][0], wing["cdp"][0], wing["cm_c4"][0], tail["cl"][0], tail["cdp"][0], tcfg
            )
            r = torch.stack([loads["cl_total"] - target_cl_total, loads["cm_cg"]])
            res_norm = float(torch.norm(r).detach().item())
            history.append(
                {
                    "iter": it,
                    "residual_norm": res_norm,
                    "alpha_deg": float(x_var[0].detach().item()),
                    "tail_incidence_deg": float(x_var[1].detach().item()),
                    "cl_total": float(loads["cl_total"].detach().item()),
                    "cm_cg": float(loads["cm_cg"].detach().item()),
                }
            )
            if res_norm < tol:
                break

            j0 = torch.autograd.grad(r[0], x_var, retain_graph=True)[0]
            j1 = torch.autograd.grad(r[1], x_var)[0]
            jac = torch.stack([j0, j1], dim=0)
            # Tikhonov damping if Jacobian is nearly singular
            jac_reg = jac + 1e-6 * torch.eye(2, device=device)
            delta = torch.linalg.solve(jac_reg, -r.detach())
            with torch.no_grad():
                x_vec = x_vec + damping * torch.clamp(delta, -2.5, 2.5)
                x_vec[0].clamp_(-2.0, 12.0)
                x_vec[1].clamp_(-12.0, 12.0)

        return {
            "alpha_deg": float(x_vec[0].item()),
            "tail_incidence_deg": float(x_vec[1].item()),
            "cl_total": history[-1]["cl_total"],
            "cm_cg": history[-1]["cm_cg"],
            "final_residual": history[-1]["residual_norm"],
            "iterations": len(history),
            "history": history,
        }


class DifferentiableShapeOptimizer:
    """Optimizes NACA 4-digit (m, p, t) and alpha through frozen SDF-conditioned FNO."""

    def __init__(
        self,
        model: nn.Module,
        x_grid: torch.Tensor,
        y_grid: torch.Tensor,
        geom: AirfoilSurfaceGeometry,
        x_bounds: Tuple[float, float] = (-0.5, 1.5),
        y_bounds: Tuple[float, float] = (-0.6, 0.6),
    ) -> None:
        self.model = model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.x_grid = x_grid
        self.y_grid = y_grid
        self.geom = geom
        self.x_bounds = x_bounds
        self.y_bounds = y_bounds

    def optimize_shape(
        self,
        target_cl: float = 0.65,
        re_millions: float = 4.0,
        init_m: float = 0.02,
        init_p: float = 0.40,
        init_t: float = 0.12,
        init_alpha_deg: float = 4.0,
        steps: int = 25,
        lr: float = 0.005,
    ) -> Dict[str, object]:
        device = self.x_grid.device
        m_var = torch.tensor(init_m, dtype=torch.float32, device=device, requires_grad=True)
        p_var = torch.tensor(init_p, dtype=torch.float32, device=device, requires_grad=True)
        t_var = torch.tensor(init_t, dtype=torch.float32, device=device, requires_grad=True)
        a_var = torch.tensor([init_alpha_deg], dtype=torch.float32, device=device, requires_grad=True)

        opt = torch.optim.Adam([m_var, p_var, t_var, a_var], lr=lr)
        history: List[Dict[str, float]] = []
        h, w = self.x_grid.shape

        for step in range(steps):
            opt.zero_grad()
            sdf = compute_naca4_sdf_torch(self.x_grid, self.y_grid, m_var, p_var, t_var)
            aoa_c = (a_var / 12.0).view(1, 1, 1).expand(1, h, w)
            re_c = torch.full((1, h, w), re_millions / 6.0, dtype=torch.float32, device=device)
            x_in = torch.stack([self.x_grid, self.y_grid, sdf, aoa_c[0], re_c[0]], dim=0).unsqueeze(0)

            out = self.model(x_in)
            cp_field = out["field"][:, 0:1] if isinstance(out, dict) else out[:, 0:1]
            aero = compute_aero_coefficients_from_field(cp_field, a_var, self.geom, self.x_bounds, self.y_bounds)
            loss = (aero["cl"][0] - target_cl) ** 2 + 0.1 * (aero["cdp"][0] ** 2) + 0.05 * (aero["cm_c4"][0] ** 2)
            loss.backward()
            opt.step()

            with torch.no_grad():
                m_var.clamp_(0.0, 0.06)
                p_var.clamp_(0.2, 0.6)
                t_var.clamp_(0.08, 0.18)
                a_var.clamp_(0.0, 12.0)

            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach().item()),
                    "m": float(m_var.detach().item()),
                    "p": float(p_var.detach().item()),
                    "t": float(t_var.detach().item()),
                    "alpha_deg": float(a_var.detach().item()),
                    "cl": float(aero["cl"][0].detach().item()),
                    "cdp": float(aero["cdp"][0].detach().item()),
                }
            )

        return {
            "m": float(m_var.detach().item()),
            "p": float(p_var.detach().item()),
            "t": float(t_var.detach().item()),
            "alpha_deg": float(a_var.detach().item()),
            "cl": history[-1]["cl"],
            "cdp": history[-1]["cdp"],
            "history": history,
        }
