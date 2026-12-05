"""Tier 2 Cross-Solver Validation: Align SU2 Drive datasets onto SAROD 128x128 grid & evaluate."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.aerodynamics.geometry import compute_signed_wall_distance
from src.data.synthetic import make_sarod_cartesian_grid


def resample_su2_field_to_sarod_grid(
    x_src: np.ndarray,
    y_src: np.ndarray,
    cp_src: np.ndarray,
    u_src: np.ndarray | None = None,
    v_src: np.ndarray | None = None,
    target_bounds_x: Tuple[float, float] = (-0.5, 1.5),
    target_bounds_y: Tuple[float, float] = (-0.6, 0.6),
    target_size: Tuple[int, int] = (128, 128),
) -> Dict[str, np.ndarray]:
    """Bilinearly align a Drive SU2 Cartesian grid (e.g. [-1, 2] x [-1, 1]) onto SAROD [-0.5, 1.5] x [-0.6, 0.6]."""
    x_min, x_max = float(x_src.min()), float(x_src.max())
    y_min, y_max = float(y_src.min()), float(y_src.max())

    xg, yg = make_sarod_cartesian_grid(target_size[1], target_size[0], target_bounds_x, target_bounds_y)
    gx = 2.0 * (xg - x_min) / max(x_max - x_min, 1e-8) - 1.0
    gy = 2.0 * (yg - y_min) / max(y_max - y_min, 1e-8) - 1.0
    grid = torch.from_numpy(np.stack([gx, gy], axis=-1)).unsqueeze(0).float()

    channels = [cp_src.astype(np.float32)]
    if u_src is not None:
        channels.append(u_src.astype(np.float32))
    if v_src is not None:
        channels.append(v_src.astype(np.float32))
    src_t = torch.from_numpy(np.stack(channels, axis=0)).unsqueeze(0)

    aligned = F.grid_sample(src_t, grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(0).numpy()
    sdf = compute_signed_wall_distance(xg, yg)
    out = {"x": xg, "y": yg, "sdf": sdf, "cp": aligned[0]}
    if u_src is not None:
        out["u"] = aligned[1]
    if v_src is not None:
        out["v"] = aligned[2 if u_src is not None else 1]
    return out


def compute_cross_solver_discrepancy(
    pred_cp: np.ndarray, su2_cp: np.ndarray, openfoam_cp: np.ndarray | None = None
) -> Dict[str, float]:
    """Quantify surrogate error on SU2 truth vs. OpenFOAM-to-SU2 solver discrepancy."""
    def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
        num = float(np.linalg.norm(a - b))
        den = max(float(np.linalg.norm(b)), 1e-8)
        return float((num / den) * 100.0)

    res = {"surrogate_vs_su2_rel_l2_pct": _rel_l2(pred_cp, su2_cp)}
    if openfoam_cp is not None:
        res["openfoam_vs_su2_rel_l2_pct"] = _rel_l2(openfoam_cp, su2_cp)
    return res
