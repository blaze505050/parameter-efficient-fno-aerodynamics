"""Spectral smoothness & Sobolev (H1) regularization to suppress SPARK spatial ripples."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from src.upgrades.physics_loss import relative_l2_loss


class SobolevSpectralLoss(nn.Module):
    """Combines Relative L2 with Sobolev H1 spatial gradient matching and spectral roll-off.

    Directly targets SPARK-FNO's rank-4 high-frequency ripple artifacts by:
    1. Penalizing gradient mismatch ||grad(pred) - grad(target)||_2 / ||grad(target)||_2.
    2. Penalizing high-wavenumber residual energy weighted by (kx^2 + ky^2)^order.
    """

    def __init__(
        self,
        lambda_rel_l2: float = 1.0,
        lambda_h1: float = 0.25,
        lambda_spectral_hf: float = 0.05,
        spectral_order: float = 1.0,
    ) -> None:
        super().__init__()
        self.lambda_rel_l2 = lambda_rel_l2
        self.lambda_h1 = lambda_h1
        self.lambda_spectral_hf = lambda_spectral_hf
        self.spectral_order = spectral_order

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        l2_loss = relative_l2_loss(pred, target)
        total = self.lambda_rel_l2 * l2_loss
        logs: Dict[str, float] = {"rel_l2": float(l2_loss.detach().item())}

        if self.lambda_h1 > 0.0:
            dx_p = pred[..., :, 1:] - pred[..., :, :-1]
            dx_t = target[..., :, 1:] - target[..., :, :-1]
            dy_p = pred[..., 1:, :] - pred[..., :-1, :]
            dy_t = target[..., 1:, :] - target[..., :-1, :]
            h1_loss = 0.5 * (relative_l2_loss(dx_p, dx_t) + relative_l2_loss(dy_p, dy_t))
            total = total + self.lambda_h1 * h1_loss
            logs["h1_grad"] = float(h1_loss.detach().item())

        if self.lambda_spectral_hf > 0.0:
            with torch.amp.autocast(device_type=pred.device.type, enabled=False):
                diff_ft = torch.fft.rfft2((pred - target).float(), norm="ortho")
                h, w_half = diff_ft.shape[-2], diff_ft.shape[-1]
                ky = torch.fft.fftfreq(h, device=pred.device, dtype=torch.float32)[:, None]
                kx = torch.fft.rfftfreq(pred.shape[-1], device=pred.device, dtype=torch.float32)[None, :]
                k2 = (ky ** 2 + kx ** 2) ** self.spectral_order
                spec_pen = torch.mean((diff_ft.abs() ** 2) * k2[None, None, :, :])
            total = total + self.lambda_spectral_hf * spec_pen
            logs["spectral_hf"] = float(spec_pen.detach().item())

        logs["total"] = float(total.detach().item())
        return total, logs
