"""Spectral convolution kernels for Dense FNO, Hybrid-Tucker FNO, and SPARK-FNO.

All complex weights are stored as explicit float32 (..., 2) [real, imag] tensors so that:
1. Standard PyTorch ``sum(p.numel() for p in model.parameters())`` yields the exact
   real-parameter counts reported in SAROD 2026 (1,332,977 / 56,513 / 9,969).
2. Models export cleanly to ONNX (without complex dtypes or torch.fft ops when
   ``onnx_safe=True``) and support FP16 / dynamic INT8 quantization.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn


def _complex_mul_ri(
    a_re: torch.Tensor, a_im: torch.Tensor, b_re: torch.Tensor, b_im: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    return a_re * b_re - a_im * b_im, a_re * b_im + a_im * b_re


def _build_chebyshev_basis(poly_degree: int, modes: int, device: torch.device) -> torch.Tensor:
    """Compute Chebyshev polynomials T_0..T_P on xi_m = 2m/(M-1) - 1 in [-1, 1]."""
    k = torch.arange(modes, dtype=torch.float32, device=device)
    denom = float(modes - 1) if modes > 1 else 1.0
    xi = (2.0 * k / denom) - 1.0
    basis = torch.zeros(poly_degree + 1, modes, dtype=torch.float32, device=device)
    basis[0] = 1.0
    if poly_degree >= 1:
        basis[1] = xi
    for p in range(2, poly_degree + 1):
        basis[p] = 2.0 * xi * basis[p - 1] - basis[p - 2]
    return basis


class _RealDFT2dMixin(nn.Module):
    """Provides exact torch.fft rfft2/irfft2 and an ONNX-safe real DFT fallback."""

    def __init__(self, modes1: int, modes2: int) -> None:
        super().__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self._dft_cache: Dict[Tuple[int, int, str], Tuple[torch.Tensor, ...]] = {}

    def _get_dft_mats(
        self, h: int, w: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (h, w, str(device))
        if key in self._dft_cache:
            return self._dft_cache[key]

        half1 = self.modes1 // 2
        kx = torch.cat(
            [
                torch.arange(h - half1, h, dtype=torch.float32, device=device),
                torch.arange(0, self.modes1 - half1, dtype=torch.float32, device=device),
            ]
        )
        ky = torch.arange(0, self.modes2, dtype=torch.float32, device=device)

        nx = torch.arange(h, dtype=torch.float32, device=device)
        ny = torch.arange(w, dtype=torch.float32, device=device)

        ang_x = 2.0 * math.pi * nx[:, None] * kx[None, :] / float(h)
        ang_y = 2.0 * math.pi * ny[:, None] * ky[None, :] / float(w)

        scale_x = 1.0 / math.sqrt(float(h))
        scale_y = 1.0 / math.sqrt(float(w))

        cx_re = torch.cos(ang_x) * scale_x
        cx_im = -torch.sin(ang_x) * scale_x
        cy_re = torch.cos(ang_y) * scale_y
        cy_im = -torch.sin(ang_y) * scale_y

        # Hermitian multiplicity weights for rfft2 inverse along ky:
        # k_y = 0 (and Nyquist if w is even and included) appear once; interior k_y > 0 appear twice.
        mult_y = torch.full((self.modes2,), 2.0, dtype=torch.float32, device=device)
        mult_y[0] = 1.0
        if w % 2 == 0 and self.modes2 > w // 2:
            mult_y[w // 2] = 1.0

        mats = (cx_re, cx_im, cy_re, cy_im, mult_y)
        self._dft_cache[key] = mats
        return mats

    def _extract_signed_modes(
        self, x: torch.Tensor, onnx_safe: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (re, im) of shape (B, C, M1, M2) with kx ordered {-M1/2..M1/2-1}."""
        h, w = x.shape[-2], x.shape[-1]
        if x.dtype != torch.float32:
            x = x.float()
        if onnx_safe or torch.onnx.is_in_onnx_export():
            cx_re, cx_im, cy_re, cy_im, _ = self._get_dft_mats(h, w, x.device)
            # X_x = X @ DFT_x  -> shape (B, C, M1, W)
            t_re = torch.einsum("bchw,hm->bcmw", x, cx_re)
            t_im = torch.einsum("bchw,hm->bcmw", x, cx_im)
            # X_xy = X_x @ DFT_y -> shape (B, C, M1, M2)
            m_re = torch.einsum("bcmw,wk->bcmk", t_re, cy_re) - torch.einsum("bcmw,wk->bcmk", t_im, cy_im)
            m_im = torch.einsum("bcmw,wk->bcmk", t_re, cy_im) + torch.einsum("bcmw,wk->bcmk", t_im, cy_re)
            return m_re, m_im

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_ft = torch.fft.rfft2(x.float(), norm="ortho")
        half1 = self.modes1 // 2
        pos1 = self.modes1 - half1
        neg_band = x_ft[:, :, -half1:, : self.modes2] if half1 > 0 else x_ft[:, :, :0, : self.modes2]
        pos_band = x_ft[:, :, :pos1, : self.modes2]
        band = torch.cat([neg_band, pos_band], dim=-2)
        return band.real, band.imag

    def _reconstruct_spatial(
        self, out_re: torch.Tensor, out_im: torch.Tensor, h: int, w: int, onnx_safe: bool
    ) -> torch.Tensor:
        """Inverse 2D RFFT from signed mode block (B, C, M1, M2) to real (B, C, H, W)."""
        if out_re.dtype != torch.float32:
            out_re = out_re.float()
            out_im = out_im.float()
        if onnx_safe or torch.onnx.is_in_onnx_export():
            cx_re, cx_im, cy_re, cy_im, mult_y = self._get_dft_mats(h, w, out_re.device)
            # Step 1: IDFT along x (conjugate transpose of DFT_x):
            # u_re = out_re * cx_re^T + out_im * cx_im^T  (since conj(e^{-i theta}) = e^{+i theta})
            # Wait: DFT_x has (cx_re + i cx_im) = (cos - i sin). Conjugate is (cos + i sin) = (cx_re - i cx_im).
            # (out_re + i out_im) * (cx_re - i cx_im) = (out_re*cx_re + out_im*cx_im) + i (out_im*cx_re - out_re*cx_im)
            u_re = torch.einsum("bcmk,hm->bchk", out_re, cx_re) + torch.einsum("bcmk,hm->bchk", out_im, cx_im)
            u_im = torch.einsum("bcmk,hm->bchk", out_im, cx_re) - torch.einsum("bcmk,hm->bchk", out_re, cx_im)
            # Step 2: IDFT along y, taking real part with Hermitian multiplicity:
            # Re[(u_re + i u_im) * (cy_re - i cy_im)] = u_re * cy_re + u_im * cy_im
            u_re_w = u_re * mult_y.view(1, 1, 1, -1)
            u_im_w = u_im * mult_y.view(1, 1, 1, -1)
            return torch.einsum("bchk,wk->bchw", u_re_w, cy_re) + torch.einsum("bchk,wk->bchw", u_im_w, cy_im)

        with torch.amp.autocast(device_type=out_re.device.type, enabled=False):
            out_ft = torch.zeros(
                out_re.shape[0],
                out_re.shape[1],
                h,
                w // 2 + 1,
                dtype=torch.cfloat,
                device=out_re.device,
            )
            half1 = self.modes1 // 2
            out_c = torch.complex(out_re.float(), out_im.float())
            if half1 > 0:
                out_ft[:, :, -half1:, : self.modes2] = out_c[:, :, :half1, :]
            out_ft[:, :, : self.modes1 - half1, : self.modes2] = out_c[:, :, half1:, :]
            return torch.fft.irfft2(out_ft, s=(h, w), norm="ortho")


class DenseSpectralConv2d(_RealDFT2dMixin):
    """Standard FNO dense complex spectral kernel over 24 x 12 modes.

    Parameters per layer (W=24, M1=24, M2=12): 2 * 24 * 24 * 24 * 12 = 331,776.
    """

    def __init__(self, in_channels: int, out_channels: int, modes1: int = 24, modes2: int = 12) -> None:
        super().__init__(modes1=modes1, modes2=modes2)
        self.in_channels = in_channels
        self.out_channels = out_channels
        scale = 1.0 / (in_channels * out_channels)
        self.weights = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, 2, dtype=torch.float32)
        )

    def forward(self, x: torch.Tensor, onnx_safe: bool = False) -> torch.Tensor:
        h, w = x.shape[-2], x.shape[-1]
        x_re, x_im = self._extract_signed_modes(x, onnx_safe=onnx_safe)
        w_re = self.weights[..., 0]
        w_im = self.weights[..., 1]
        out_re = torch.einsum("bimk,iomk->bomk", x_re, w_re) - torch.einsum("bimk,iomk->bomk", x_im, w_im)
        out_im = torch.einsum("bimk,iomk->bomk", x_re, w_im) + torch.einsum("bimk,iomk->bomk", x_im, w_re)
        return self._reconstruct_spatial(out_re, out_im, h, w, onnx_safe=onnx_safe)


class HybridTuckerSpectralConv2d(_RealDFT2dMixin):
    """4D Tucker-decomposed spectral kernel with ranks (r_in, r_out, r_m, r_k) = (8, 8, 8, 6).

    R = G x1 U_in x2 U_out x3 V_m x4 V_k, contracted factor-by-factor without
    materializing the full (W, W, M1, M2) weight tensor.
    Parameters per layer (W=24, M1=24, M2=12, ranks=(8,8,8,6)):
      2 * (8*8*8*6 + 24*8 + 24*8 + 24*8 + 12*6) = 2 * 3,720 = 7,440.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes1: int = 24,
        modes2: int = 12,
        ranks: Tuple[int, int, int, int] = (8, 8, 8, 6),
    ) -> None:
        super().__init__(modes1=modes1, modes2=modes2)
        r_in, r_out, r_m, r_k = ranks
        scale = 1.0 / math.sqrt(in_channels)
        self.G = nn.Parameter(scale * torch.randn(r_in, r_out, r_m, r_k, 2, dtype=torch.float32))
        self.U_in = nn.Parameter(scale * torch.randn(in_channels, r_in, 2, dtype=torch.float32))
        self.U_out = nn.Parameter(scale * torch.randn(out_channels, r_out, 2, dtype=torch.float32))
        self.V_m = nn.Parameter(scale * torch.randn(modes1, r_m, 2, dtype=torch.float32))
        self.V_k = nn.Parameter(scale * torch.randn(modes2, r_k, 2, dtype=torch.float32))

    def forward(self, x: torch.Tensor, onnx_safe: bool = False) -> torch.Tensor:
        h, w = x.shape[-2], x.shape[-1]
        x_re, x_im = self._extract_signed_modes(x, onnx_safe=onnx_safe)

        # 1. Project input channels: X_r = U_in^T X -> (B, r_in, M1, M2)
        ui_re, ui_im = self.U_in[..., 0], self.U_in[..., 1]
        xr_re = torch.einsum("bimk,ia->bamk", x_re, ui_re) - torch.einsum("bimk,ia->bamk", x_im, ui_im)
        xr_im = torch.einsum("bimk,ia->bamk", x_re, ui_im) + torch.einsum("bimk,ia->bamk", x_im, ui_re)

        # 2. Contract core along mode factors V_m and V_k: (a, b, c, d) -> (a, b, M1, M2)
        g_re, g_im = self.G[..., 0], self.G[..., 1]
        vm_re, vm_im = self.V_m[..., 0], self.V_m[..., 1]
        vk_re, vk_im = self.V_k[..., 0], self.V_k[..., 1]

        gm_re = torch.einsum("abcd,mc->abmd", g_re, vm_re) - torch.einsum("abcd,mc->abmd", g_im, vm_im)
        gm_im = torch.einsum("abcd,mc->abmd", g_re, vm_im) + torch.einsum("abcd,mc->abmd", g_im, vm_re)

        core_re = torch.einsum("abmd,kd->abmk", gm_re, vk_re) - torch.einsum("abmd,kd->abmk", gm_im, vk_im)
        core_im = torch.einsum("abmd,kd->abmk", gm_re, vk_im) + torch.einsum("abmd,kd->abmk", gm_im, vk_re)

        # 3. Mix reduced channels: (B, a, M1, M2) x (a, r, M1, M2) -> (B, r, M1, M2)
        yr_re = torch.einsum("bamk,armk->brmk", xr_re, core_re) - torch.einsum("bamk,armk->brmk", xr_im, core_im)
        yr_im = torch.einsum("bamk,armk->brmk", xr_re, core_im) + torch.einsum("bamk,armk->brmk", xr_im, core_re)

        # 4. Project output channels: Y = U_out @ Y_r -> (B, O, M1, M2)
        uo_re, uo_im = self.U_out[..., 0], self.U_out[..., 1]
        out_re = torch.einsum("brmk,or->bomk", yr_re, uo_re) - torch.einsum("brmk,or->bomk", yr_im, uo_im)
        out_im = torch.einsum("brmk,or->bomk", yr_re, uo_im) + torch.einsum("brmk,or->bomk", yr_im, uo_re)

        return self._reconstruct_spatial(out_re, out_im, h, w, onnx_safe=onnx_safe)


class SPARKSpectralConv2d(_RealDFT2dMixin):
    """SPARK-FNO: Spectral Per-axis Adaptive Rank Kernel (SAROD 2026 Eq. 1).

    Y_hat(m, k) = [R_x(m) + R_y(k)] X_hat(m, k),
    R_x(m) = U_x (sum_{p=0}^P T_p(xi_m) C_x^{(p)}) V_x^H.

    Computes V^H X_hat first so no W x W matrix is ever materialized.
    Parameters per layer (W=24, r=4, P=3): 2 * 2 * [2*24*4 + (3+1)*4^2] = 1,024.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes1: int = 24,
        modes2: int = 12,
        rank: int = 4,
        poly_degree: int = 3,
    ) -> None:
        super().__init__(modes1=modes1, modes2=modes2)
        self.rank = rank
        self.poly_degree = poly_degree
        scale = 0.1

        self.U_x = nn.Parameter(torch.randn(out_channels, rank, 2, dtype=torch.float32) * scale)
        self.V_x = nn.Parameter(torch.randn(in_channels, rank, 2, dtype=torch.float32) * scale)
        self.C_x = nn.Parameter(torch.randn(poly_degree + 1, rank, rank, 2, dtype=torch.float32) * scale)

        self.U_y = nn.Parameter(torch.randn(out_channels, rank, 2, dtype=torch.float32) * scale)
        self.V_y = nn.Parameter(torch.randn(in_channels, rank, 2, dtype=torch.float32) * scale)
        self.C_y = nn.Parameter(torch.randn(poly_degree + 1, rank, rank, 2, dtype=torch.float32) * scale)

        self.register_buffer("cheb_x", _build_chebyshev_basis(poly_degree, modes1, torch.device("cpu")))
        self.register_buffer("cheb_y", _build_chebyshev_basis(poly_degree, modes2, torch.device("cpu")))

    def _apply_axis(
        self,
        x_re: torch.Tensor,
        x_im: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        c: torch.Tensor,
        cheb: torch.Tensor,
        axis: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. V^H @ X_hat (Hermitian conjugate: V^H = conj(V)^T)
        v_re, v_im = v[..., 0], v[..., 1]
        # conj(v) = (v_re, -v_im)
        z_re = torch.einsum("bimk,ir->brmk", x_re, v_re) + torch.einsum("bimk,ir->brmk", x_im, v_im)
        z_im = torch.einsum("bimk,ir->brmk", x_im, v_re) - torch.einsum("bimk,ir->brmk", x_re, v_im)

        # 2. Modulate rank core by Chebyshev basis: S(mode) = sum_p T_p(xi) C^{(p)}
        c_re, c_im = c[..., 0], c[..., 1]
        s_re = torch.einsum("pm,pqr->mqr", cheb, c_re)
        s_im = torch.einsum("pm,pqr->mqr", cheb, c_im)

        if axis == "x":
            w_re = torch.einsum("mqr,brmk->bqmk", s_re, z_re) - torch.einsum("mqr,brmk->bqmk", s_im, z_im)
            w_im = torch.einsum("mqr,brmk->bqmk", s_re, z_im) + torch.einsum("mqr,brmk->bqmk", s_im, z_re)
        else:
            w_re = torch.einsum("kqr,brmk->bqmk", s_re, z_re) - torch.einsum("kqr,brmk->bqmk", s_im, z_im)
            w_im = torch.einsum("kqr,brmk->bqmk", s_re, z_im) + torch.einsum("kqr,brmk->bqmk", s_im, z_re)

        # 3. Project back via U: Y = U @ W
        u_re, u_im = u[..., 0], u[..., 1]
        y_re = torch.einsum("oq,bqmk->bomk", u_re, w_re) - torch.einsum("oq,bqmk->bomk", u_im, w_im)
        y_im = torch.einsum("oq,bqmk->bomk", u_re, w_im) + torch.einsum("oq,bqmk->bomk", u_im, w_re)
        return y_re, y_im

    def forward(self, x: torch.Tensor, onnx_safe: bool = False) -> torch.Tensor:
        h, w = x.shape[-2], x.shape[-1]
        x_re, x_im = self._extract_signed_modes(x, onnx_safe=onnx_safe)

        yx_re, yx_im = self._apply_axis(x_re, x_im, self.U_x, self.V_x, self.C_x, self.cheb_x, axis="x")
        yy_re, yy_im = self._apply_axis(x_re, x_im, self.U_y, self.V_y, self.C_y, self.cheb_y, axis="y")

        return self._reconstruct_spatial(yx_re + yy_re, yx_im + yy_im, h, w, onnx_safe=onnx_safe)
