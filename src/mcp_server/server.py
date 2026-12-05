"""AeroForge MCP Server exposing SAROD 2026 FNO aerodynamic surrogate & trim tools."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from src.aerodynamics import AirfoilSurfaceGeometry, WingTailGeometry, compute_aero_coefficients_from_field, integrate_surface_coefficients
from src.config import ExperimentConfig
from src.data.synthetic import generate_synthetic_case
from src.evaluation.uncertainty import DeepEnsembleUQ
from src.models import SARODFNOv2
from src.physics.checks import evaluate_physics_consistency
from src.upgrades import DifferentiableTrimOptimizer


def infer_surrogate(
    model_name: str = "hybrid_tucker",
    alpha_deg: float = 10.5,
    re: float = 4.0e6,
    use_ensemble_uq: bool = False,
    checkpoint_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run aerodynamic flow field prediction and compute Cl, Cdp, Cm_c/4 (with optional UQ)."""
    cfg = ExperimentConfig()
    cfg.model.variant = model_name
    cfg.upgrades.surface_head.enabled = True
    cfg.upgrades.streamfunction_head.enabled = True

    models = []
    if checkpoint_dir and Path(checkpoint_dir).is_dir():
        for ck in sorted(Path(checkpoint_dir).glob("*.pt"))[: (3 if use_ensemble_uq else 1)]:
            m = SARODFNOv2(cfg).eval()
            payload = torch.load(ck, map_location="cpu")
            m.load_state_dict(payload.get("model_state_dict", payload.get("model_state", payload)), strict=False)
            models.append(m)
    if not models:
        n_m = 3 if use_ensemble_uq else 1
        for s in range(n_m):
            torch.manual_seed(42 + s)
            models.append(SARODFNOv2(cfg).eval())

    geom = AirfoilSurfaceGeometry.create(512, device="cpu")
    case = generate_synthetic_case(alpha_deg, re)
    x_in = torch.from_numpy(
        np.stack([case["x"], case["y"], case["sdf"], case["aoa"] / 12.0, case["re"] / 6.0], axis=0)
    ).unsqueeze(0)
    alpha_t = torch.tensor([alpha_deg], dtype=torch.float32)

    t0 = time.perf_counter()
    if use_ensemble_uq:
        uq = DeepEnsembleUQ(models)
        res = uq.predict_with_uncertainty(x_in, alpha_t, geom)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "model": model_name,
            "alpha_deg": alpha_deg,
            "re": re,
            "cl_mean": float(res["cl_mean"][0]),
            "cl_std": float(res["cl_std"][0]),
            "cdp_mean": float(res["cdp_mean"][0]),
            "cm_c4_mean": float(res["cm_c4_mean"][0]),
            "latency_ms": round(latency_ms, 2),
            "weights_mode": "checkpoint" if checkpoint_dir else "untrained_verification",
        }

    with torch.no_grad():
        out = models[0](x_in, geom=geom)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    aero = (
        integrate_surface_coefficients(out["cp_surface"], alpha_t, geom)
        if out["cp_surface"] is not None
        else compute_aero_coefficients_from_field(out["field"][:, 0:1], alpha_t, geom)
    )
    return {
        "model": model_name,
        "alpha_deg": alpha_deg,
        "re": re,
        "cl": float(aero["cl"][0]),
        "cdp": float(aero["cdp"][0]),
        "cm_c4": float(aero["cm_c4"][0]),
        "latency_ms": round(latency_ms, 2),
        "weights_mode": "checkpoint" if checkpoint_dir else "untrained_verification",
    }


def solve_wing_tail_trim(
    target_cl: float = 0.65,
    re: float = 4.0e6,
    cg_offset: float = 0.28,
    model_name: str = "hybrid_tucker",
) -> Dict[str, Any]:
    """Solve longitudinal wing + horizontal tail Newton trim (CL = target_cl, Cm_cg = 0)."""
    cfg = ExperimentConfig()
    cfg.model.variant = model_name
    cfg.upgrades.surface_head.enabled = True
    model = SARODFNOv2(cfg).eval()
    geom = AirfoilSurfaceGeometry.create(512, device="cpu")
    c0 = generate_synthetic_case(0.0, re)
    base_spatial = torch.stack(
        [torch.from_numpy(c0["x"]), torch.from_numpy(c0["y"]), torch.from_numpy(c0["sdf"])], dim=0
    ).unsqueeze(0)
    opt = DifferentiableTrimOptimizer(model, base_spatial, geom)
    tcfg = WingTailGeometry(x_cg_over_c=cg_offset)
    res = opt.optimize_wing_tail_newton(target_cl_total=target_cl, re_millions=re / 1.0e6, tail_cfg=tcfg)
    return {k: v for k, v in res.items() if k != "history"}


def audit_flow_physics(cp_stats_path: str) -> Dict[str, Any]:
    """Evaluate Table 4 physics checks on a saved .npz field file or return JSON summary."""
    p = Path(cp_stats_path)
    if p.suffix == ".json" and p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    if p.suffix == ".npz" and p.exists():
        with np.load(p) as d:
            cp = torch.from_numpy(d["cp"].astype(np.float32)).unsqueeze(0).unsqueeze(0)
            sdf = torch.from_numpy(d["sdf"].astype(np.float32)).unsqueeze(0).unsqueeze(0) if "sdf" in d else None
            u = torch.from_numpy(d["u"].astype(np.float32)).unsqueeze(0).unsqueeze(0) if "u" in d else None
            v = torch.from_numpy(d["v"].astype(np.float32)).unsqueeze(0).unsqueeze(0) if "v" in d else None
            alpha = torch.tensor([float(d["alpha_deg"]) if "alpha_deg" in d else 4.5], dtype=torch.float32)
        geom = AirfoilSurfaceGeometry.create(512, device="cpu")
        return evaluate_physics_consistency(cp, alpha, geom, sdf=sdf, u_pred=u, v_pred=v)
    raise FileNotFoundError(f"Unsupported or missing path: {cp_stats_path}")


def run_server() -> None:
    """Launch MCP server using official `mcp` SDK (FastMCP) or lightweight stdio JSON-RPC fallback."""
    try:
        from mcp.server.fastmcp import FastMCP

        mcp = FastMCP("AeroForge-SAROD-FNO")
        mcp.tool()(infer_surrogate)
        mcp.tool()(solve_wing_tail_trim)
        mcp.tool()(audit_flow_physics)
        mcp.run()
    except ImportError:
        # Lightweight stdio JSON-RPC 2.0 fallback for environments without `mcp` SDK installed
        tools = {
            "infer_surrogate": infer_surrogate,
            "solve_wing_tail_trim": solve_wing_tail_trim,
            "audit_flow_physics": audit_flow_physics,
        }
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            req_id = req.get("id")
            method = req.get("method")
            params = req.get("params", {})
            if method == "tools/list":
                resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": [{"name": k} for k in tools]}}
            elif method == "tools/call":
                tname = params.get("name")
                targs = params.get("arguments", {})
                out = tools[tname](**targs)
                resp = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": json.dumps(out)}]}}
            else:
                resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method {method}"}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    run_server()
