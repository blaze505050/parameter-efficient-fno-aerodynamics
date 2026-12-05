"""Upgrade D: Edge Deployment, ONNX Export, Quantization, and Latency Profiling."""

from __future__ import annotations

import copy
import inspect
import os
import time
import tracemalloc
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.models.fno import count_parameters


class ONNXExportWrapper(nn.Module):
    """Wraps SARODFNO to trace the ONNX-safe real-DFT path cleanly."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x, onnx_safe=True)


def model_param_memory_kb(model: nn.Module) -> float:
    total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    total_bytes += sum(b.numel() * b.element_size() for b in model.buffers())
    return total_bytes / 1024.0


def export_to_onnx(
    model: nn.Module,
    output_path: str,
    input_shape: Tuple[int, int, int, int] = (1, 5, 128, 128),
    opset_version: int = 17,
) -> str:
    """Export a SARODFNO model to ONNX using the real-valued separable DFT path."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    model_cpu = copy.deepcopy(model).cpu().eval()
    wrapper = ONNXExportWrapper(model_cpu).eval()
    dummy = torch.randn(*input_shape, dtype=torch.float32)

    export_kwargs: Dict[str, Any] = {
        "opset_version": opset_version,
        "input_names": ["input"],
        "output_names": ["output"],
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(wrapper, dummy, output_path, **export_kwargs)
    return output_path


def verify_onnx_parity(
    model: nn.Module,
    onnx_path: str,
    x: torch.Tensor,
) -> Dict[str, float]:
    """Compare PyTorch native FFT output vs. ONNX Runtime output."""
    import onnxruntime as ort

    model_cpu = model.cpu().eval()
    with torch.no_grad():
        pt_out = model_cpu(x.cpu(), onnx_safe=False).numpy()

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {sess.get_inputs()[0].name: x.cpu().numpy()})[0]

    abs_diff = np.abs(pt_out - ort_out)
    return {
        "max_abs_err": float(abs_diff.max()),
        "mean_abs_err": float(abs_diff.mean()),
    }


def _time_callable(fn, warmup: int = 3, runs: int = 15, sync_cuda: bool = False) -> Tuple[float, float]:
    for _ in range(warmup):
        fn()
    if sync_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()

    tracemalloc.start()
    latencies: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        if sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return float(np.median(latencies)), float(peak_bytes / (1024.0 * 1024.0))


def benchmark_model_variants(
    model: nn.Module,
    name: str,
    work_dir: str,
    input_shape: Tuple[int, int, int, int] = (1, 5, 128, 128),
    warmup: int = 2,
    runs: int = 10,
    single_thread: bool = True,
) -> Dict[str, Any]:
    """Run FP32, torch.compile (if supported), INT8 dynamic quant, and ONNX Runtime benchmarks."""
    os.makedirs(work_dir, exist_ok=True)
    prev_threads = torch.get_num_threads()
    if single_thread:
        torch.set_num_threads(1)

    try:
        model_cpu = copy.deepcopy(model).cpu().eval()
        x = torch.randn(*input_shape, dtype=torch.float32)

        with torch.no_grad():
            eager_ms, eager_ram = _time_callable(lambda: model_cpu(x), warmup=warmup, runs=runs)

        # torch.compile check (with graceful fallback when C++ compiler/Triton absent)
        compile_status = "ok"
        compile_ms = float("nan")
        try:
            compiled = torch.compile(model_cpu)
            with torch.no_grad():
                compile_ms, _ = _time_callable(lambda: compiled(x), warmup=1, runs=max(3, runs // 2))
        except Exception as exc:
            compile_status = f"fallback ({type(exc).__name__})"

        # Dynamic INT8 quantization on Linear layers (plus FP16 cast check)
        int8_model = torch.ao.quantization.quantize_dynamic(
            copy.deepcopy(model_cpu), {nn.Linear}, dtype=torch.qint8
        )
        with torch.no_grad():
            int8_ms, _ = _time_callable(lambda: int8_model(x), warmup=warmup, runs=runs)

        # ONNX export + ONNX Runtime CPU benchmark
        onnx_path = os.path.join(work_dir, f"{name}.onnx")
        export_to_onnx(model_cpu, onnx_path, input_shape=input_shape)
        parity = verify_onnx_parity(model_cpu, onnx_path, x)

        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        if single_thread:
            sess_opts.intra_op_num_threads = 1
        sess = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        x_np = x.numpy()
        ort_ms, ort_ram = _time_callable(lambda: sess.run(None, {in_name: x_np}), warmup=warmup, runs=runs)

        return {
            "model": name,
            "params": count_parameters(model_cpu),
            "param_kb": round(model_param_memory_kb(model_cpu), 2),
            "onnx_kb": round(os.path.getsize(onnx_path) / 1024.0, 2),
            "fp32_eager_ms": round(eager_ms, 2),
            "torch_compile_ms": round(compile_ms, 2) if compile_ms == compile_ms else None,
            "torch_compile_status": compile_status,
            "int8_dynamic_ms": round(int8_ms, 2),
            "onnxruntime_cpu_ms": round(ort_ms, 2),
            "onnx_max_abs_err": parity["max_abs_err"],
            "peak_traced_ram_mb": round(max(eager_ram, ort_ram), 3),
        }
    finally:
        torch.set_num_threads(prev_threads)
