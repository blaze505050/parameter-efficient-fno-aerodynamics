"""Tier 2 Uncertainty Quantification: Deep Ensemble Wrapper & Calibration Metrics."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn

from src.aerodynamics.geometry import (
    AirfoilSurfaceGeometry,
    compute_aero_coefficients_from_field,
    integrate_surface_coefficients,
)


class DeepEnsembleUQ:
    """Multi-seed ensemble wrapper emitting mean & calibrated +-2 sigma UQ bands."""

    def __init__(self, models: Sequence[nn.Module]) -> None:
        assert len(models) >= 1
        self.models = [m.eval() for m in models]

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        alpha_deg: torch.Tensor,
        geom: AirfoilSurfaceGeometry,
    ) -> Dict[str, torch.Tensor]:
        fields: List[torch.Tensor] = []
        surf_cps: List[torch.Tensor] = []
        cls, cdps, cms = [], [], []

        for m in self.models:
            out = m(x, geom=geom) if "geom" in m.forward.__code__.co_varnames else m(x)
            if isinstance(out, dict):
                fld = out["field"]
                cp_surf = out.get("cp_surface")
            else:
                fld = out
                cp_surf = None
            fields.append(fld)

            if cp_surf is not None:
                aero = integrate_surface_coefficients(cp_surf, alpha_deg, geom)
                surf_cps.append(cp_surf)
            else:
                aero = compute_aero_coefficients_from_field(fld[:, 0:1], alpha_deg, geom)
                surf_cps.append(aero["cp_surface"])
            cls.append(aero["cl"])
            cdps.append(aero["cdp"])
            cms.append(aero["cm_c4"])

        fld_stack = torch.stack(fields, dim=0)  # (M, B, C, H, W)
        surf_stack = torch.stack(surf_cps, dim=0)
        cl_stack = torch.stack(cls, dim=0)
        cdp_stack = torch.stack(cdps, dim=0)
        cm_stack = torch.stack(cms, dim=0)

        ddof = 1 if len(self.models) > 1 else 0
        return {
            "field_mean": fld_stack.mean(dim=0),
            "field_std": fld_stack.std(dim=0, unbiased=(ddof == 1)),
            "cp_surface_mean": surf_stack.mean(dim=0),
            "cp_surface_std": surf_stack.std(dim=0, unbiased=(ddof == 1)),
            "cl_mean": cl_stack.mean(dim=0),
            "cl_std": cl_stack.std(dim=0, unbiased=(ddof == 1)),
            "cdp_mean": cdp_stack.mean(dim=0),
            "cdp_std": cdp_stack.std(dim=0, unbiased=(ddof == 1)),
            "cm_c4_mean": cm_stack.mean(dim=0),
            "cm_c4_std": cm_stack.std(dim=0, unbiased=(ddof == 1)),
        }


def evaluate_uq_calibration(
    mean: np.ndarray, std: np.ndarray, target: np.ndarray, eps: float = 1e-6
) -> Dict[str, float]:
    """Compute empirical 95% (+-1.96 sigma) coverage, Gaussian NLL, and sigma-error correlation."""
    err = np.abs(mean - target).ravel()
    sig = np.maximum(std.ravel(), eps)
    coverage_95 = float(np.mean(err <= 1.96 * sig))
    nll = float(np.mean(0.5 * np.log(2.0 * np.pi * sig ** 2) + 0.5 * ((err / sig) ** 2)))
    if np.std(sig) > 1e-12 and np.std(err) > 1e-12:
        corr = float(np.corrcoef(sig, err)[0, 1])
    else:
        corr = 0.0
    return {
        "empirical_95_coverage": coverage_95,
        "gaussian_nll": nll,
        "sigma_error_corr": corr,
        "mean_std": float(sig.mean()),
        "mean_abs_error": float(err.mean()),
    }
