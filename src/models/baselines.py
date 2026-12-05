"""Equal-budget baselines and classical ROM surrogates for SAROD 2026 Tier 1 rigor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.interpolate import RBFInterpolator
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from src.models.fno import SARODFNO, count_parameters
from src.models.spectral_layers import HybridTuckerSpectralConv2d


def build_shrunk_dense_fno(
    target_params: int,
    in_channels: int = 5,
    out_channels: int = 1,
    depth: int = 4,
    padding: int = 8,
) -> Tuple[SARODFNO, Dict[str, int]]:
    """Find (width, modes1, modes2, proj_hidden) giving a DenseFNO closest to target_params.

    Used to test whether SPARK-FNO (9,969) and Hybrid-Tucker (56,513) beat
    simply shrinking a plain Dense FNO to the exact same parameter budget.
    """
    best_cfg: Optional[Dict[str, int]] = None
    best_diff = float("inf")

    for width in range(4, 25, 2):
        for modes2 in range(2, 13, 2):
            modes1 = 2 * modes2
            for proj_hidden in (32, 64, 128):
                # Analytic parameter count avoids allocating large tensors during search
                lift_p = in_channels * width + width
                proj_p = (width * proj_hidden + proj_hidden) + (proj_hidden * out_channels + out_channels)
                skip_p = depth * (width * width + width)
                spec_p = depth * (2 * width * width * modes1 * modes2)
                total = lift_p + proj_p + skip_p + spec_p
                diff = abs(total - target_params)
                if diff < best_diff:
                    best_diff = diff
                    best_cfg = {
                        "width": width,
                        "modes1": modes1,
                        "modes2": modes2,
                        "proj_hidden": proj_hidden,
                        "analytic_params": total,
                    }

    assert best_cfg is not None
    model = SARODFNO(
        variant="dense",
        in_channels=in_channels,
        out_channels=out_channels,
        width=best_cfg["width"],
        depth=depth,
        modes1=best_cfg["modes1"],
        modes2=best_cfg["modes2"],
        padding=padding,
        proj_hidden=best_cfg["proj_hidden"],
    )
    best_cfg["actual_params"] = count_parameters(model)
    return model, best_cfg


class _PureTuckerLayer(nn.Module):
    def __init__(
        self,
        width: int = 24,
        modes1: int = 24,
        modes2: int = 12,
        tucker_ranks: Tuple[int, int, int, int] = (8, 8, 8, 6),
    ) -> None:
        super().__init__()
        self.spectral = HybridTuckerSpectralConv2d(width, width, modes1, modes2, tucker_ranks)
        self.skip = nn.Conv2d(width, width, kernel_size=1)

    def forward(self, x: torch.Tensor, onnx_safe: bool = False) -> torch.Tensor:
        return F.gelu(self.spectral(x, onnx_safe=onnx_safe) + self.skip(x))


class _PureLocalConvLayer(nn.Module):
    def __init__(self, width: int = 24) -> None:
        super().__init__()
        bottleneck = width // 2
        self.local_branch = nn.Sequential(
            nn.Conv2d(width, bottleneck, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(bottleneck, width, kernel_size=3, padding=1),
        )
        self.skip = nn.Conv2d(width, width, kernel_size=1)

    def forward(self, x: torch.Tensor, onnx_safe: bool = False) -> torch.Tensor:
        return F.gelu(self.local_branch(x) + self.skip(x))


class PureTuckerFNO(nn.Module):
    """Ablation baseline: Hybrid-Tucker WITHOUT the 3x3 local CNN branch."""

    def __init__(
        self,
        in_channels: int = 5,
        out_channels: int = 1,
        width: int = 24,
        depth: int = 4,
        modes1: int = 24,
        modes2: int = 12,
        padding: int = 8,
        proj_hidden: int = 128,
        tucker_ranks: Tuple[int, int, int, int] = (8, 8, 8, 6),
    ) -> None:
        super().__init__()
        self.padding = padding
        self.lift = nn.Conv2d(in_channels, width, kernel_size=1)
        self.layers = nn.ModuleList(
            [_PureTuckerLayer(width, modes1, modes2, tucker_ranks) for _ in range(depth)]
        )
        self.proj = nn.Sequential(
            nn.Conv2d(width, proj_hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(proj_hidden, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, onnx_safe: bool = False) -> torch.Tensor:
        feat = self.lift(x)
        if self.padding > 0:
            feat = F.pad(feat, (0, self.padding, 0, self.padding))
        for layer in self.layers:
            feat = layer(feat, onnx_safe=onnx_safe)
        if self.padding > 0:
            feat = feat[..., : -self.padding, : -self.padding]
        return self.proj(feat)


class PureLocalConvFNO(nn.Module):
    """Ablation baseline: 3x3 bottleneck CNN + 1x1 skip WITHOUT spectral convolution."""

    def __init__(
        self,
        in_channels: int = 5,
        out_channels: int = 1,
        width: int = 24,
        depth: int = 4,
        proj_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.lift = nn.Conv2d(in_channels, width, kernel_size=1)
        self.layers = nn.ModuleList([_PureLocalConvLayer(width) for _ in range(depth)])
        self.proj = nn.Sequential(
            nn.Conv2d(width, proj_hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(proj_hidden, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, onnx_safe: bool = False) -> torch.Tensor:
        feat = self.lift(x)
        for layer in self.layers:
            feat = layer(feat)
        return self.proj(feat)


@dataclass
class PODSurrogate:
    """Classical Proper Orthogonal Decomposition (truncated SVD) + GP / RBF surrogate.

    Maps (alpha_deg, Re) -> POD modal coefficients -> 2D flow field.
    """

    n_modes: int = 24
    regressor_type: str = "gp"  # "gp" | "rbf"
    field_shape: Tuple[int, int] = (128, 128)

    def __post_init__(self) -> None:
        self.mean_field: Optional[np.ndarray] = None
        self.basis: Optional[np.ndarray] = None  # (r, H*W)
        self.cond_mean: Optional[np.ndarray] = None
        self.cond_std: Optional[np.ndarray] = None
        self.gp_models: List[GaussianProcessRegressor] = []
        self.rbf_model: Optional[RBFInterpolator] = None

    def fit(self, params_alpha_re: np.ndarray, fields: np.ndarray) -> "PODSurrogate":
        """Fit POD basis via SVD and regress modal coordinates from (alpha, Re).

        Args:
            params_alpha_re: (N, 2) array of [alpha_deg, Re].
            fields: (N, H, W) array of target Cp (or scalar field).
        """
        n_samples = fields.shape[0]
        self.field_shape = (fields.shape[1], fields.shape[2])
        flat = fields.reshape(n_samples, -1).astype(np.float64)

        self.mean_field = flat.mean(axis=0)
        centered = flat - self.mean_field[None, :]
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        r = min(self.n_modes, vt.shape[0])
        self.basis = vt[:r]  # (r, D)
        coeffs = centered @ self.basis.T  # (N, r)

        cond = params_alpha_re.astype(np.float64).copy()
        cond[:, 1] = cond[:, 1] / 1.0e6  # scale Re to millions
        self.cond_mean = cond.mean(axis=0)
        self.cond_std = np.maximum(cond.std(axis=0), 1e-6)
        cond_n = (cond - self.cond_mean) / self.cond_std

        if self.regressor_type == "gp":
            self.gp_models = []
            for m in range(r):
                kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=1e-5)
                gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=1, random_state=42)
                gp.fit(cond_n, coeffs[:, m])
                self.gp_models.append(gp)
        elif self.regressor_type == "rbf":
            self.rbf_model = RBFInterpolator(cond_n, coeffs, kernel="thin_plate_spline", smoothing=1e-4)
        else:
            raise ValueError(f"Unknown regressor_type: {self.regressor_type!r}")
        return self

    def predict(
        self, params_alpha_re: np.ndarray, return_std: bool = False
    ) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
        assert self.mean_field is not None and self.basis is not None
        assert self.cond_mean is not None and self.cond_std is not None

        cond = params_alpha_re.astype(np.float64).copy()
        cond[:, 1] = cond[:, 1] / 1.0e6
        cond_n = (cond - self.cond_mean) / self.cond_std

        n = cond_n.shape[0]
        r = self.basis.shape[0]
        if self.regressor_type == "gp":
            coeffs = np.zeros((n, r), dtype=np.float64)
            stds = np.zeros((n, r), dtype=np.float64)
            for m, gp in enumerate(self.gp_models):
                mu, sd = gp.predict(cond_n, return_std=True)
                coeffs[:, m] = mu
                stds[:, m] = sd
            pred_flat = self.mean_field[None, :] + coeffs @ self.basis
            pred = pred_flat.reshape(n, *self.field_shape).astype(np.float32)
            if return_std:
                var_flat = (stds ** 2) @ (self.basis ** 2)
                return pred, np.sqrt(np.maximum(var_flat, 0.0)).reshape(n, *self.field_shape).astype(np.float32)
            return pred

        assert self.rbf_model is not None
        coeffs = self.rbf_model(cond_n)
        pred_flat = self.mean_field[None, :] + coeffs @ self.basis
        pred = pred_flat.reshape(n, *self.field_shape).astype(np.float32)
        if return_std:
            return pred, np.zeros_like(pred)
        return pred

    @property
    def num_parameters(self) -> int:
        assert self.mean_field is not None and self.basis is not None
        return int(self.mean_field.size + self.basis.size)
