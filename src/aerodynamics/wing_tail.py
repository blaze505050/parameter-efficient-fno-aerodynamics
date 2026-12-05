"""Wing + Horizontal Tail-Plane longitudinal aerodynamic interaction & static stability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch


@dataclass
class WingTailGeometry:
    """Longitudinal configuration parameters for wing + horizontal stabilizer coupling."""

    area_ratio: float = 0.22            # S_tail / S_wing
    tail_volume_coeff: float = 0.45     # V_H = (l_t * S_t) / (c * S)
    x_cg_over_c: float = 0.28           # CG location aft of wing leading edge
    downwash_deps_dalpha: float = 0.35  # d(epsilon)/d(alpha)
    epsilon_0_deg: float = 0.0          # zero-lift downwash offset (deg)
    tail_efficiency: float = 0.90       # eta_t = q_tail / q_inf


def compute_wing_tail_loads(
    cl_wing: torch.Tensor,
    cdp_wing: torch.Tensor,
    cm_c4_wing: torch.Tensor,
    cl_tail: torch.Tensor,
    cdp_tail: torch.Tensor,
    geom: WingTailGeometry,
) -> Dict[str, torch.Tensor]:
    """Couple wing and horizontal tail aerodynamic loads about aircraft CG."""
    eta_sr = geom.tail_efficiency * geom.area_ratio
    cl_total = cl_wing + eta_sr * cl_tail
    cd_total = cdp_wing + eta_sr * cdp_tail
    cm_cg = (
        cm_c4_wing
        + cl_wing * (geom.x_cg_over_c - 0.25)
        - geom.tail_efficiency * geom.tail_volume_coeff * cl_tail
    )
    return {
        "cl_total": cl_total,
        "cd_total": cd_total,
        "cm_cg": cm_cg,
    }


def compute_static_margin(
    cl_alpha_wing: float,
    cl_alpha_tail: float,
    geom: WingTailGeometry,
    cm_alpha_wing: float = 0.0,
) -> float:
    """Compute longitudinal static margin (-dCm_cg / dCL) > 0 for static stability."""
    dcl_total = cl_alpha_wing + geom.tail_efficiency * geom.area_ratio * cl_alpha_tail * (
        1.0 - geom.downwash_deps_dalpha
    )
    dcm_dalpha = (
        cm_alpha_wing
        + cl_alpha_wing * (geom.x_cg_over_c - 0.25)
        - geom.tail_efficiency * geom.tail_volume_coeff * cl_alpha_tail * (1.0 - geom.downwash_deps_dalpha)
    )
    return float(-dcm_dalpha / max(dcl_total, 1e-8))
