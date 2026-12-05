"""Memory-efficient lazy dataset and authoritative SAROD 2026 train/test splits."""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from src.aerodynamics.geometry import compute_signed_wall_distance
from .synthetic import generate_synthetic_case, make_sarod_cartesian_grid


SAROD_ALPHAS = [round(0.5 * i, 1) for i in range(25)]  # 0.0 .. 12.0 step 0.5 (25 values)
SAROD_RES = [1.0e6, 2.0e6, 3.0e6, 4.0e6, 5.0e6, 6.0e6]
SAROD_TEST_ALPHAS = {1.5, 4.5, 7.5, 10.5}
SAROD_TEST_RE = 4.0e6


@dataclass
class CaseSpec:
    alpha_deg: float
    re: float
    path: Optional[str] = None


def parse_case_metadata(filepath: str) -> Tuple[float, float]:
    """Parse AoA and Re from SAROD or Drive legacy .npz filenames."""
    name = Path(filepath).stem.lower()
    m_aoa = re.search(r"aoa([m]?\d+(?:p\d+|\.\d+)?)", name)
    m_re = re.search(r"re(\d+(?:p\d+|\.\d+)?(?:e[+-]?\d+)?)", name)

    def _to_float(tok: str) -> float:
        neg = tok.startswith("m")
        if neg:
            tok = tok[1:]
        tok = tok.replace("p", ".")
        val = float(tok)
        return -val if neg else val

    aoa = _to_float(m_aoa.group(1)) if m_aoa else 0.0
    re_val = _to_float(m_re.group(1)) if m_re else 3.0e6
    return aoa, re_val


def build_sarod_150_specs() -> List[CaseSpec]:
    """Enumerate the 150 (alpha, Re) combinations from the SAROD 2026 dataset."""
    return [CaseSpec(alpha_deg=a, re=r) for r in SAROD_RES for a in SAROD_ALPHAS]


def split_sarod_105_45(specs: Sequence[CaseSpec]) -> Tuple[List[CaseSpec], List[CaseSpec]]:
    """Exact SAROD 2026 105-train / 45-test split.

    Test set: alpha in {1.5, 4.5, 7.5, 10.5} across all Re, plus all cases at Re = 4e6.
    """
    train, test = [], []
    for s in specs:
        is_test_aoa = any(abs(s.alpha_deg - a) < 1e-4 for a in SAROD_TEST_ALPHAS)
        is_test_re = abs(s.re - SAROD_TEST_RE) < 1.0
        if is_test_aoa or is_test_re:
            test.append(s)
        else:
            train.append(s)
    return train, test


def split_sarod_extrapolation(specs: Sequence[CaseSpec]) -> Tuple[List[CaseSpec], List[CaseSpec]]:
    """Exact SAROD 2026 extrapolation split (84 train / 66 test).

    Train: alpha <= 10.0 deg and Re in [2e6, 5e6].
    Test: alpha > 10.0 deg or Re in {1e6, 6e6}.
    """
    train, test = [], []
    for s in specs:
        if s.alpha_deg <= 10.0 + 1e-4 and (2.0e6 - 1.0 <= s.re <= 5.0e6 + 1.0):
            train.append(s)
        else:
            test.append(s)
    return train, test


class SARODFlowDataset(Dataset):
    """Lazy/chunked PyTorch Dataset supporting SAROD .npz, legacy Drive .npz, and synthetic cases."""

    def __init__(
        self,
        specs: Sequence[CaseSpec],
        target_fields: Sequence[str] = ("cp",),
        grid_size: Tuple[int, int] = (128, 128),
        x_bounds: Tuple[float, float] = (-0.5, 1.5),
        y_bounds: Tuple[float, float] = (-0.6, 0.6),
        synthetic_fallback: bool = True,
        cache_in_memory: bool = False,
    ) -> None:
        self.specs = list(specs)
        self.target_fields = list(target_fields)
        self.grid_size = grid_size
        self.x_bounds = x_bounds
        self.y_bounds = y_bounds
        self.synthetic_fallback = synthetic_fallback
        self.cache_in_memory = cache_in_memory
        self._cache: Dict[int, Dict[str, torch.Tensor]] = {}

        xg, yg = make_sarod_cartesian_grid(grid_size[1], grid_size[0], x_bounds, y_bounds)
        self._base_x = xg
        self._base_y = yg
        self._base_sdf = compute_signed_wall_distance(xg, yg)

    def __len__(self) -> int:
        return len(self.specs)

    def _load_npz(self, spec: CaseSpec) -> Dict[str, np.ndarray]:
        assert spec.path is not None
        with np.load(spec.path) as d:
            x = d["x"].astype(np.float32) if "x" in d else self._base_x
            y = d["y"].astype(np.float32) if "y" in d else self._base_y
            if "sdf" in d:
                sdf = d["sdf"].astype(np.float32)
            elif "wall_dist" in d:
                sdf = d["wall_dist"].astype(np.float32)
            else:
                sdf = compute_signed_wall_distance(x, y)

            if "cp" in d:
                cp = d["cp"].astype(np.float32)
            elif "pressure" in d:
                p = d["pressure"].astype(np.float32)
                # Convert gauge pressure p / (0.5 * rho * U^2) if dynamic pressure not already normalized
                cp = (2.0 * p).astype(np.float32)
            else:
                raise KeyError(f"Neither 'cp' nor 'pressure' found in {spec.path}")

            u = d["u"].astype(np.float32) if "u" in d else d["vx"].astype(np.float32) if "vx" in d else np.zeros_like(cp)
            v = d["v"].astype(np.float32) if "v" in d else d["vy"].astype(np.float32) if "vy" in d else np.zeros_like(cp)
            cp_surface = d["cp_surface"].astype(np.float32) if "cp_surface" in d else None
            alpha_val = float(d["alpha_deg"]) if "alpha_deg" in d else spec.alpha_deg
            re_val = float(d["re"]) if "re" in d and np.ndim(d["re"]) == 0 else spec.re

        aoa_chan = np.full_like(x, alpha_val, dtype=np.float32)
        re_chan = np.full_like(x, re_val / 1.0e6, dtype=np.float32)
        out = {
            "x": x, "y": y, "sdf": sdf, "aoa": aoa_chan, "re": re_chan,
            "cp": cp, "u": u, "v": v,
            "alpha_val": alpha_val, "re_val": re_val,
        }
        if cp_surface is not None:
            out["cp_surface"] = cp_surface
        return out

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.cache_in_memory and idx in self._cache:
            return self._cache[idx]

        spec = self.specs[idx]
        if spec.path is not None and os.path.isfile(spec.path):
            raw = self._load_npz(spec)
        elif self.synthetic_fallback:
            raw = generate_synthetic_case(
                alpha_deg=spec.alpha_deg,
                re=spec.re,
                nx=self.grid_size[1],
                ny=self.grid_size[0],
                x_bounds=self.x_bounds,
                y_bounds=self.y_bounds,
                sdf_cache=self._base_sdf,
            )
        else:
            raise FileNotFoundError(f"Missing dataset file for case alpha={spec.alpha_deg}, Re={spec.re}")

        # 5-channel SAROD input: (x, y, signed_wall_distance, alpha_deg/12, Re/6e6)
        inputs = np.stack(
            [
                raw["x"],
                raw["y"],
                raw["sdf"],
                raw["aoa"] / 12.0,
                raw["re"] / 6.0,
            ],
            axis=0,
        ).astype(np.float32)

        targets = np.stack([raw[k] for k in self.target_fields], axis=0).astype(np.float32)

        item: Dict[str, torch.Tensor] = {
            "inputs": torch.from_numpy(inputs),
            "targets": torch.from_numpy(targets),
            "alpha_deg": torch.tensor(raw.get("alpha_val", spec.alpha_deg), dtype=torch.float32),
            "re": torch.tensor(raw.get("re_val", spec.re), dtype=torch.float32),
        }
        if "cp_surface" in raw:
            item["cp_surface"] = torch.from_numpy(raw["cp_surface"].astype(np.float32))

        if self.cache_in_memory:
            self._cache[idx] = item
        return item


def discover_case_specs(data_root: str) -> List[CaseSpec]:
    """Discover .npz cases in data_root, falling back to canonical 150 specs if absent."""
    if os.path.isdir(data_root):
        files = sorted(glob.glob(os.path.join(data_root, "**", "*.npz"), recursive=True))
        if files:
            specs = []
            for fp in files:
                aoa, re_val = parse_case_metadata(fp)
                specs.append(CaseSpec(alpha_deg=aoa, re=re_val, path=fp))
            return specs
    return build_sarod_150_specs()
