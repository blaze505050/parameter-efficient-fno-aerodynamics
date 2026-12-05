"""Upgrade D CLI benchmark: FP32 eager, torch.compile, INT8 dynamic quant, ONNX Runtime."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.deployment.benchmark import benchmark_model_variants
from src.models import DenseFNO, HybridTuckerFNO, SPARKFNO


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "results" / "deploy_bench"
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for name, cls in [("dense_fno", DenseFNO), ("hybrid_tucker_fno", HybridTuckerFNO), ("spark_fno", SPARKFNO)]:
        m = cls()
        row = benchmark_model_variants(m, name=name, work_dir=str(out_dir), warmup=2, runs=8, single_thread=True)
        rows.append(row)
        print(json.dumps(row))

    with open(out_dir / "cpu_benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
