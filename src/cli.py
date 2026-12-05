"""Unified CLI entrypoint (`sarod-fno`) for SAROD 2026 & v2 workflows."""

from __future__ import annotations

import argparse
import json
import sys


def _cmd_info() -> int:
    from src import __version__
    from src.models import DenseFNO, HybridTuckerFNO, SPARKFNO, count_parameters

    info = {
        "package": "sarod-fno-v2",
        "version": __version__,
        "sarod_2026_models": {
            "dense_fno": count_parameters(DenseFNO()),
            "hybrid_tucker_fno": count_parameters(HybridTuckerFNO()),
            "spark_fno": count_parameters(SPARKFNO()),
        },
    }
    print(json.dumps(info, indent=2))
    return 0


def _cmd_verify_params() -> int:
    from src.models import DenseFNO, HybridTuckerFNO, SPARKFNO, count_parameters

    expected = {"dense": 1_332_977, "hybrid_tucker": 56_513, "spark": 9_969}
    actual = {
        "dense": count_parameters(DenseFNO()),
        "hybrid_tucker": count_parameters(HybridTuckerFNO()),
        "spark": count_parameters(SPARKFNO()),
    }
    for k, exp in expected.items():
        if actual[k] != exp:
            print(f"MISMATCH {k}: got {actual[k]}, expected {exp}", file=sys.stderr)
            return 1
    print(json.dumps({"verified": True, "params": actual}, indent=2))
    return 0


def _cmd_reproduce(args: argparse.Namespace) -> int:
    from scripts.reproduce_all import reproduce_from_logs

    out = reproduce_from_logs(args.logs_dir, args.out_dir)
    print(json.dumps(out, indent=2))
    return 0


def _cmd_trim(args: argparse.Namespace) -> int:
    import torch
    from src.aerodynamics import AirfoilSurfaceGeometry, WingTailGeometry
    from src.config import ExperimentConfig
    from src.data.synthetic import generate_synthetic_case
    from src.models import SARODFNOv2
    from src.upgrades import DifferentiableTrimOptimizer

    cfg = ExperimentConfig()
    cfg.model.variant = args.variant
    cfg.upgrades.surface_head.enabled = True
    model = SARODFNOv2(cfg).eval()
    if args.checkpoint:
        payload = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(payload.get("model_state_dict", payload.get("model_state", payload)), strict=False)

    geom = AirfoilSurfaceGeometry.create(512)
    c0 = generate_synthetic_case(0.0, args.re)
    base_spatial = torch.stack(
        [torch.from_numpy(c0["x"]), torch.from_numpy(c0["y"]), torch.from_numpy(c0["sdf"])], dim=0
    ).unsqueeze(0)
    opt = DifferentiableTrimOptimizer(model, base_spatial, geom)
    res = opt.optimize_wing_tail_newton(
        target_cl_total=args.target_cl, re_millions=args.re / 1e6, tail_cfg=WingTailGeometry()
    )
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))
    return 0


def _cmd_export_onnx(args: argparse.Namespace) -> int:
    import torch
    from src.deployment import export_to_onnx
    from src.models import DenseFNO, HybridTuckerFNO, SPARKFNO

    cls_map = {"dense": DenseFNO, "hybrid_tucker": HybridTuckerFNO, "spark": SPARKFNO}
    model = cls_map[args.variant]().eval()
    if args.checkpoint:
        payload = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(payload.get("model_state_dict", payload.get("model_state", payload)), strict=False)
    out_p = export_to_onnx(model, args.out)
    print(json.dumps({"onnx_path": out_p}, indent=2))
    return 0


def _cmd_serve_mcp() -> int:
    from src.mcp_server.server import run_server

    run_server()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sarod-fno", description="SAROD 2026 FNO v2 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Print package and SAROD model parameter summary.")
    sub.add_parser("verify-params", help="Assert exact SAROD 2026 parameter counts.")

    p_rep = sub.add_parser("reproduce", help="Regenerate paper tables & figures from saved JSON logs.")
    p_rep.add_argument("--logs-dir", default="results")
    p_rep.add_argument("--out-dir", default="results/paper_artifacts")

    p_trim = sub.add_parser("trim", help="Solve longitudinal wing-tail Newton trim.")
    p_trim.add_argument("--variant", default="hybrid_tucker", choices=["dense", "hybrid_tucker", "spark"])
    p_trim.add_argument("--target-cl", type=float, default=0.65)
    p_trim.add_argument("--re", type=float, default=4.0e6)
    p_trim.add_argument("--checkpoint", default=None)

    p_onnx = sub.add_parser("export-onnx", help="Export a SAROD FNO model using real-DFT ONNX ops.")
    p_onnx.add_argument("--variant", default="hybrid_tucker", choices=["dense", "hybrid_tucker", "spark"])
    p_onnx.add_argument("--out", default="results/deploy_bench/model.onnx")
    p_onnx.add_argument("--checkpoint", default=None)

    sub.add_parser("serve-mcp", help="Launch AeroForge MCP server on stdio.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "info":
        return _cmd_info()
    if args.command == "verify-params":
        return _cmd_verify_params()
    if args.command == "reproduce":
        return _cmd_reproduce(args)
    if args.command == "trim":
        return _cmd_trim(args)
    if args.command == "export-onnx":
        return _cmd_export_onnx(args)
    if args.command == "serve-mcp":
        return _cmd_serve_mcp()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
