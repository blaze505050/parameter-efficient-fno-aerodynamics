"""Edge deployment, CUDA Graphs, TorchScript, ONNX export, and latency benchmarking suite."""

from .benchmark import (
    ONNXExportWrapper,
    benchmark_model_variants,
    export_to_onnx,
    model_param_memory_kb,
    verify_onnx_parity,
)
from .cuda_and_edge import (
    FusedInferenceWrapper,
    benchmark_cuda_graph,
    benchmark_torchscript,
    check_sram_budgets,
)

__all__ = [
    "ONNXExportWrapper",
    "FusedInferenceWrapper",
    "benchmark_model_variants",
    "benchmark_cuda_graph",
    "benchmark_torchscript",
    "check_sram_budgets",
    "export_to_onnx",
    "model_param_memory_kb",
    "verify_onnx_parity",
]
