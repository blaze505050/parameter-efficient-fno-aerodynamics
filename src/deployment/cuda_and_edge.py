"""Tier 3 Latency Recovery: Fused Contractions, CUDA Graphs, TorchScript, torch.compile, and Edge Probes."""

from __future__ import annotations

import copy
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.models.fno import SARODFNO, count_parameters
from src.models.spectral_layers import HybridTuckerSpectralConv2d, SPARKSpectralConv2d


class FusedInferenceWrapper(nn.Module):
    """Pre-contracts static spectral weights for zero-fragmentation inference.

    Addresses SAROD 2026 Limitation #4 ("fewer parameters != faster" due to
    multiple small einsum kernel launches per forward pass):
    - At inference time, weights U, V, C (SPARK) and G, U_in, U_out, V_m, V_k (Tucker)
      are static, so caching fused (W_in, W_out, M1, M2) real/imag tensors
      turns multi-step contractions into a single contiguous batched GEMM.
    """

    def __init__(self, model: SARODFNO, onnx_safe: bool = False) -> None:
        super().__init__()
        self.model = copy.deepcopy(model).eval()
        self.onnx_safe = onnx_safe
        self._fused_kernels: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self._precompute_fused_kernels()

    @torch.no_grad()
    def _precompute_fused_kernels(self) -> None:
        self._fused_kernels.clear()
        for layer in self.model.layers:
            spec = layer.spectral
            if isinstance(spec, SPARKSpectralConv2d):
                # Reconstruct R_x(m) + R_y(k) into contiguous (W_in, W_out, M1, M2) once at load time
                vx_re, vx_im = spec.V_x[..., 0], spec.V_x[..., 1]
                ux_re, ux_im = spec.U_x[..., 0], spec.U_x[..., 1]
                cx_re, cx_im = spec.C_x[..., 0], spec.C_x[..., 1]
                sx_re = torch.einsum("pm,pqr->mqr", spec.cheb_x, cx_re)
                sx_im = torch.einsum("pm,pqr->mqr", spec.cheb_x, cx_im)
                # R_x = U_x @ S_x @ V_x^H -> (in, out, M1)
                t_re = torch.einsum("oq,mqr->mor", ux_re, sx_re) - torch.einsum("oq,mqr->mor", ux_im, sx_im)
                t_im = torch.einsum("oq,mqr->mor", ux_re, sx_im) + torch.einsum("oq,mqr->mor", ux_im, sx_re)
                rx_re = torch.einsum("mor,ir->iom", t_re, vx_re) + torch.einsum("mor,ir->iom", t_im, vx_im)
                rx_im = torch.einsum("mor,ir->iom", t_im, vx_re) - torch.einsum("mor,ir->iom", t_re, vx_im)

                vy_re, vy_im = spec.V_y[..., 0], spec.V_y[..., 1]
                uy_re, uy_im = spec.U_y[..., 0], spec.U_y[..., 1]
                cy_re, cy_im = spec.C_y[..., 0], spec.C_y[..., 1]
                sy_re = torch.einsum("pk,pqr->kqr", spec.cheb_y, cy_re)
                sy_im = torch.einsum("pk,pqr->kqr", spec.cheb_y, cy_im)
                ty_re = torch.einsum("oq,kqr->kor", uy_re, sy_re) - torch.einsum("oq,kqr->kor", uy_im, sy_im)
                ty_im = torch.einsum("oq,kqr->kor", uy_re, sy_im) + torch.einsum("oq,kqr->kor", uy_im, sy_re)
                ry_re = torch.einsum("kor,ir->iok", ty_re, vy_re) + torch.einsum("kor,ir->iok", ty_im, vy_im)
                ry_im = torch.einsum("kor,ir->iok", ty_im, vy_re) - torch.einsum("kor,ir->iok", ty_re, vy_im)

                w_re = (rx_re.unsqueeze(-1) + ry_re.unsqueeze(-2)).contiguous()
                w_im = (rx_im.unsqueeze(-1) + ry_im.unsqueeze(-2)).contiguous()
                self._fused_kernels.append((w_re, w_im))
            elif isinstance(spec, HybridTuckerSpectralConv2d):
                g_re, g_im = spec.G[..., 0], spec.G[..., 1]
                vm_re, vm_im = spec.V_m[..., 0], spec.V_m[..., 1]
                vk_re, vk_im = spec.V_k[..., 0], spec.V_k[..., 1]
                ui_re, ui_im = spec.U_in[..., 0], spec.U_in[..., 1]
                uo_re, uo_im = spec.U_out[..., 0], spec.U_out[..., 1]

                gm_re = torch.einsum("abcd,mc->abmd", g_re, vm_re) - torch.einsum("abcd,mc->abmd", g_im, vm_im)
                gm_im = torch.einsum("abcd,mc->abmd", g_re, vm_im) + torch.einsum("abcd,mc->abmd", g_im, vm_re)
                c_re = torch.einsum("abmd,kd->abmk", gm_re, vk_re) - torch.einsum("abmd,kd->abmk", gm_im, vk_im)
                c_im = torch.einsum("abmd,kd->abmk", gm_re, vk_im) + torch.einsum("abmd,kd->abmk", gm_im, vk_re)
                ti_re = torch.einsum("ia,abmk->ibmk", ui_re, c_re) - torch.einsum("ia,abmk->ibmk", ui_im, c_im)
                ti_im = torch.einsum("ia,abmk->ibmk", ui_re, c_im) + torch.einsum("ia,abmk->ibmk", ui_im, c_re)
                w_re = (torch.einsum("ibmk,ob->iomk", ti_re, uo_re) - torch.einsum("ibmk,ob->iomk", ti_im, uo_im)).contiguous()
                w_im = (torch.einsum("ibmk,ob->iomk", ti_re, uo_im) + torch.einsum("ibmk,ob->iomk", ti_im, uo_re)).contiguous()
                self._fused_kernels.append((w_re, w_im))
            else:
                self._fused_kernels.append((spec.weights[..., 0].contiguous(), spec.weights[..., 1].contiguous()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.model.lift(x)
        pad = self.model.padding
        if pad > 0:
            feat = torch.nn.functional.pad(feat, (0, pad, 0, pad))
        for layer, (w_re, w_im) in zip(self.model.layers, self._fused_kernels):
            h, w = feat.shape[-2], feat.shape[-1]
            x_re, x_im = layer.spectral._extract_signed_modes(feat, onnx_safe=self.onnx_safe)
            out_re = torch.einsum("bimk,iomk->bomk", x_re, w_re.to(x_re.device)) - torch.einsum(
                "bimk,iomk->bomk", x_im, w_im.to(x_im.device)
            )
            out_im = torch.einsum("bimk,iomk->bomk", x_re, w_im.to(x_im.device)) + torch.einsum(
                "bimk,iomk->bomk", x_im, w_re.to(x_re.device)
            )
            spec_out = layer.spectral._reconstruct_spatial(out_re, out_im, h, w, onnx_safe=self.onnx_safe)
            out = spec_out + layer.skip(feat)
            if layer.local_branch is not None:
                out = out + layer.local_branch(feat)
            feat = torch.nn.functional.gelu(out)
        if pad > 0:
            feat = feat[..., :-pad, :-pad]
        return self.model.proj(feat)


def benchmark_cuda_graph(
    model: nn.Module, x_sample: torch.Tensor, warmup: int = 5, runs: int = 100
) -> Dict[str, Any]:
    """Capture and replay a static CUDA Graph to measure zero-launch-overhead GPU latency."""
    if not torch.cuda.is_available():
        return {"cuda_graph_ms": None, "status": "no_cuda"}
    model_g = copy.deepcopy(model).cuda().eval()
    static_x = x_sample.cuda().clone()
    # Warmup on side stream required by CUDA Graph capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            with torch.no_grad():
                _ = model_g(static_x)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        with torch.no_grad():
            static_y = model_g(static_x)

    times: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        g.replay()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "cuda_graph_ms": round(float(np.median(times)), 4),
        "output_shape": tuple(static_y.shape),
        "status": "ok",
    }


def benchmark_torchscript(
    model: SARODFNO, x_sample: torch.Tensor, out_path: str, runs: int = 20
) -> Dict[str, Any]:
    """Trace FusedInferenceWrapper (real-DFT safe) into TorchScript and benchmark."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fused = FusedInferenceWrapper(model, onnx_safe=True).to(x_sample.device).eval()
    with torch.no_grad():
        traced = torch.jit.trace(fused, x_sample)
    traced.save(out_path)

    for _ in range(3):
        with torch.no_grad():
            _ = traced(x_sample)
    if x_sample.is_cuda:
        torch.cuda.synchronize()

    ts: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = traced(x_sample)
        if x_sample.is_cuda:
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return {
        "torchscript_kb": round(os.path.getsize(out_path) / 1024.0, 2),
        "torchscript_ms": round(float(np.median(ts)), 3),
    }


def check_sram_budgets(model: nn.Module) -> Dict[str, Any]:
    """Evaluate parameter & FP16/INT8 footprint against embedded controller SRAM budgets."""
    n_params = count_parameters(model)
    fp32_kb = (n_params * 4) / 1024.0
    fp16_kb = (n_params * 2) / 1024.0
    int8_kb = (n_params * 1) / 1024.0
    return {
        "params": n_params,
        "fp32_kb": round(fp32_kb, 2),
        "fp16_kb": round(fp16_kb, 2),
        "int8_kb": round(int8_kb, 2),
        "fits_stm32f4_192kb_fp32": fp32_kb <= 192.0,
        "fits_stm32h7_512kb_fp32": fp32_kb <= 512.0,
        "fits_64kb_int8": int8_kb <= 64.0,
    }
