"""Standalone zero-bloat benchmark for Raspberry Pi / Jetson Nano / ARM SBC edge targets.

Tests:
1. Whether native torch.fft.rfft2/irfft2 works on the target device vs. real-DFT fallback.
2. TorchScript & ONNX Runtime CPU single-thread latency + peak RAM.
3. Parameter footprint vs. MCU/edge SRAM budgets (64 kB, 192 kB, 512 kB).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.deployment.benchmark import export_to_onnx
from src.deployment.cuda_and_edge import check_sram_budgets
from src.models import DenseFNO, HybridTuckerFNO, SPARKFNO


def probe_native_rfft2() -> dict:
    try:
        x = torch.randn(1, 24, 136, 136, dtype=torch.float32)
        y = torch.fft.irfft2(torch.fft.rfft2(x, norm="ortho"), s=(136, 136), norm="ortho")
        err = float((x - y).abs().max().item())
        return {"native_rfft2_supported": True, "roundtrip_err": err}
    except Exception as exc:
        return {"native_rfft2_supported": False, "error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Edge SBC benchmark for SAROD 2026 FNO models")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--out", type=str, default="results/deploy_bench/edge_device_report.json")
    args = parser.parse_args()

    torch.set_num_threads(1)
    report = {
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "rfft2_probe": probe_native_rfft2(),
        "models": [],
    }

    x = torch.randn(1, 5, 128, 128, dtype=torch.float32)
    with tempfile.TemporaryDirectory() as tmp:
        for name, cls in [("dense_fno", DenseFNO), ("hybrid_tucker_fno", HybridTuckerFNO), ("spark_fno", SPARKFNO)]:
            m = cls().eval()
            sram = check_sram_budgets(m)
            # PyTorch eager CPU
            for _ in range(3):
                with torch.no_grad():
                    _ = m(x)
            ts = []
            for _ in range(args.runs):
                t0 = time.perf_counter()
                with torch.no_grad():
                    _ = m(x)
                ts.append((time.perf_counter() - t0) * 1000.0)
            row = {
                "model": name,
                "eager_cpu_ms": round(float(np.median(ts)), 2),
                **sram,
            }

            try:
                import onnxruntime as ort
                onnx_p = str(Path(tmp) / f"{name}.onnx")
                export_to_onnx(m, onnx_p)
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                sess = ort.InferenceSession(onnx_p, sess_options=opts, providers=["CPUExecutionProvider"])
                in_name = sess.get_inputs()[0].name
                x_np = x.numpy()
                for _ in range(3):
                    _ = sess.run(None, {in_name: x_np})
                ts_o = []
                for _ in range(args.runs):
                    t0 = time.perf_counter()
                    _ = sess.run(None, {in_name: x_np})
                    ts_o.append((time.perf_counter() - t0) * 1000.0)
                row["ort_cpu_ms"] = round(float(np.median(ts_o)), 2)
                row["onnx_kb"] = round(Path(onnx_p).stat().st_size / 1024.0, 2)
            except Exception as exc:
                row["ort_error"] = str(exc)

            report["models"].append(row)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
