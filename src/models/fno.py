"""Authoritative SAROD 2026 FNO backbone and model constructors."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ExperimentConfig
from .spectral_layers import (
    DenseSpectralConv2d,
    HybridTuckerSpectralConv2d,
    SPARKSpectralConv2d,
)


def count_parameters(model: nn.Module) -> int:
    """Count total trainable real scalar parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class FourierLayer(nn.Module):
    """Single FNO block: GELU(SpectralConv(x) + Conv1x1(x) [+ LocalCNN(x)])."""

    def __init__(
        self,
        width: int,
        variant: str,
        modes1: int = 24,
        modes2: int = 12,
        tucker_ranks: Tuple[int, int, int, int] = (8, 8, 8, 6),
        spark_rank: int = 4,
        spark_poly_degree: int = 3,
    ) -> None:
        super().__init__()
        self.variant = variant
        if variant == "dense":
            self.spectral = DenseSpectralConv2d(width, width, modes1, modes2)
            self.local_branch = None
        elif variant == "hybrid_tucker":
            self.spectral = HybridTuckerSpectralConv2d(width, width, modes1, modes2, tucker_ranks)
            bottleneck = width // 2
            self.local_branch = nn.Sequential(
                nn.Conv2d(width, bottleneck, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(bottleneck, width, kernel_size=3, padding=1),
            )
        elif variant == "spark":
            self.spectral = SPARKSpectralConv2d(
                width, width, modes1, modes2, rank=spark_rank, poly_degree=spark_poly_degree
            )
            self.local_branch = None
        else:
            raise ValueError(f"Unknown FNO variant: {variant!r}")

        self.skip = nn.Conv2d(width, width, kernel_size=1)

    def forward(self, x: torch.Tensor, onnx_safe: bool = False) -> torch.Tensor:
        out = self.spectral(x, onnx_safe=onnx_safe) + self.skip(x)
        if self.local_branch is not None:
            out = out + self.local_branch(x)
        return F.gelu(out)


class SARODFNO(nn.Module):
    """Exact SAROD 2026 FNO backbone.

    Architecture:
      - Pointwise lift: in_channels (5) -> width (24)
      - 8-cell zero-padding before Fourier layers, cropped back after layer 4
      - 4 Fourier layers (24 x 12 modes, GELU, 1x1 skip)
      - Pointwise projection: 24 -> 128 -> out_channels
    """

    def __init__(
        self,
        variant: str = "hybrid_tucker",
        in_channels: int = 5,
        out_channels: int = 1,
        width: int = 24,
        depth: int = 4,
        modes1: int = 24,
        modes2: int = 12,
        padding: int = 8,
        proj_hidden: int = 128,
        tucker_ranks: Tuple[int, int, int, int] = (8, 8, 8, 6),
        spark_rank: int = 4,
        spark_poly_degree: int = 3,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.padding = padding
        self.width = width

        self.lift = nn.Conv2d(in_channels, width, kernel_size=1)
        self.layers = nn.ModuleList(
            [
                FourierLayer(
                    width=width,
                    variant=variant,
                    modes1=modes1,
                    modes2=modes2,
                    tucker_ranks=tucker_ranks,
                    spark_rank=spark_rank,
                    spark_poly_degree=spark_poly_degree,
                )
                for _ in range(depth)
            ]
        )
        self.proj = nn.Sequential(
            nn.Conv2d(width, proj_hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(proj_hidden, out_channels, kernel_size=1),
        )

    def forward_features(self, x: torch.Tensor, onnx_safe: bool = False) -> torch.Tensor:
        """Compute latent feature map of shape (B, width, H, W) before projection."""
        feat = self.lift(x)
        if self.padding > 0:
            feat = F.pad(feat, (0, self.padding, 0, self.padding))
        for layer in self.layers:
            feat = layer(feat, onnx_safe=onnx_safe)
        if self.padding > 0:
            feat = feat[..., : -self.padding, : -self.padding]
        return feat

    def forward(self, x: torch.Tensor, onnx_safe: bool = False) -> torch.Tensor:
        feat = self.forward_features(x, onnx_safe=onnx_safe)
        return self.proj(feat)


class DenseFNO(SARODFNO):
    """SAROD 2026 Dense FNO (1,332,977 parameters for Cp)."""

    def __init__(self, in_channels: int = 5, out_channels: int = 1, **kwargs) -> None:
        super().__init__(variant="dense", in_channels=in_channels, out_channels=out_channels, **kwargs)


class HybridTuckerFNO(SARODFNO):
    """SAROD 2026 Hybrid-Tucker FNO (56,513 parameters for Cp)."""

    def __init__(self, in_channels: int = 5, out_channels: int = 1, **kwargs) -> None:
        super().__init__(variant="hybrid_tucker", in_channels=in_channels, out_channels=out_channels, **kwargs)


class SPARKFNO(SARODFNO):
    """SAROD 2026 SPARK-FNO (9,969 parameters for Cp)."""

    def __init__(self, in_channels: int = 5, out_channels: int = 1, **kwargs) -> None:
        super().__init__(variant="spark", in_channels=in_channels, out_channels=out_channels, **kwargs)


def build_sarod_model(cfg: ExperimentConfig) -> SARODFNO:
    """Instantiate a SAROD 2026 baseline model from ExperimentConfig."""
    out_channels = len(cfg.data.target_fields)
    return SARODFNO(
        variant=cfg.model.variant,
        in_channels=cfg.data.in_channels,
        out_channels=out_channels,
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
