"""Comprehensive verification suite for SAROD 2026 baseline & v2 Future Work upgrades."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest
import torch

from src.aerodynamics.geometry import (
    AirfoilSurfaceGeometry,
    compute_aero_coefficients_from_field,
)
from src.config import ExperimentConfig
from src.data.dataset import (
    SARODFlowDataset,
    build_sarod_150_specs,
    split_sarod_105_45,
    split_sarod_extrapolation,
)
from src.data.synthetic import generate_synthetic_case
from src.deployment.benchmark import export_to_onnx, verify_onnx_parity
from src.deployment.cuda_and_edge import FusedInferenceWrapper, check_sram_budgets
from src.evaluation.cross_solver import compute_cross_solver_discrepancy, resample_su2_field_to_sarod_grid
from src.evaluation.statistics import bootstrap_ci_10k, holm_bonferroni, pairwise_wilcoxon_suite, summarize_seeds
from src.evaluation.uncertainty import DeepEnsembleUQ, evaluate_uq_calibration
from src.models import (
    DenseFNO,
    HybridTuckerFNO,
    PODSurrogate,
    PureLocalConvFNO,
    PureTuckerFNO,
    SARODFNOv2,
    SPARKFNO,
    build_shrunk_dense_fno,
    count_parameters,
)
from src.physics.checks import compute_discrete_divergence, evaluate_physics_consistency
from src.training.trainer import bootstrap_ci, train_and_evaluate, wilcoxon_compare
from src.upgrades import DifferentiableShapeOptimizer, DifferentiableTrimOptimizer, PhysicsInformedLoss, TailPlaneConfig
from src.upgrades.skin_friction_head import SkinFrictionHead
from src.upgrades.spectral_regularization import SobolevSpectralLoss
from src.aerodynamics.naca_parametric import build_naca4_surface_geometry
from src.aerodynamics.wing_tail import WingTailGeometry, compute_static_margin, compute_wing_tail_loads
from src.cli import build_parser
from src.mcp_server.server import audit_flow_physics, infer_surrogate, solve_wing_tail_trim


def test_exact_sarod_parameter_counts() -> None:
    assert count_parameters(DenseFNO()) == 1_332_977
    assert count_parameters(HybridTuckerFNO()) == 56_513
    assert count_parameters(SPARKFNO()) == 9_969


def test_sarod_splits_and_dataset_shapes() -> None:
    specs = build_sarod_150_specs()
    assert len(specs) == 150

    tr105, te45 = split_sarod_105_45(specs)
    assert len(tr105) == 105
    assert len(te45) == 45

    tr84, te66 = split_sarod_extrapolation(specs)
    assert len(tr84) == 84
    assert len(te66) == 66

    ds = SARODFlowDataset(te45[:3], target_fields=("cp", "u", "v"))
    sample = ds[0]
    assert sample["inputs"].shape == (5, 128, 128)
    assert sample["targets"].shape == (3, 128, 128)
    assert sample["cp_surface"].shape == (512,)


def test_aerodynamics_and_physics_suite() -> None:
    geom = AirfoilSurfaceGeometry.create(512)
    c0 = generate_synthetic_case(0.0, 4.0e6)
    c10 = generate_synthetic_case(10.0, 4.0e6)

    cp = torch.stack([torch.from_numpy(c0["cp"]), torch.from_numpy(c10["cp"])]).unsqueeze(1)
    u = torch.stack([torch.from_numpy(c0["u"]), torch.from_numpy(c10["u"])]).unsqueeze(1)
    v = torch.stack([torch.from_numpy(c0["v"]), torch.from_numpy(c10["v"])]).unsqueeze(1)
    sdf = torch.stack([torch.from_numpy(c0["sdf"]), torch.from_numpy(c10["sdf"])]).unsqueeze(1)
    alphas = torch.tensor([0.0, 10.0], dtype=torch.float32)

    aero = compute_aero_coefficients_from_field(cp, alphas, geom)
    assert abs(float(aero["cl"][0].item())) < 1e-2
    assert float(aero["cl"][1].item()) > 0.5

    phys = evaluate_physics_consistency(cp, alphas, geom, sdf=sdf, u_pred=u, v_pred=v)
    assert phys["max_cp_fluid"] <= 1.005
    assert phys["symmetry_err_alpha0_pct"] < 1.0
    assert phys["dcl_dalpha_per_deg"] > 0.05


def test_upgrades_ab_forward_backward_and_divergence_free() -> None:
    cfg = ExperimentConfig()
    cfg.model.variant = "hybrid_tucker"
    cfg.data.target_fields = ["cp", "u", "v"]
    cfg.upgrades.surface_head.enabled = True
    cfg.upgrades.streamfunction_head.enabled = True
    cfg.upgrades.physics_loss.enabled = True

    model = SARODFNOv2(cfg)
    geom = AirfoilSurfaceGeometry.create(512)
    x = torch.randn(2, 5, 128, 128)
    target_field = torch.randn(2, 3, 128, 128)
    target_surf = torch.randn(2, 512)

    out = model(x, geom=geom)
    assert out["field"].shape == (2, 3, 128, 128)
    assert out["cp_surface"].shape == (2, 512)
    assert out["psi"].shape == (2, 1, 128, 128)

    # Exact divergence-free check on StreamfunctionHead (interior nodes)
    dx = (cfg.data.x_bounds[1] - cfg.data.x_bounds[0]) / 127.0
    dy = (cfg.data.y_bounds[1] - cfg.data.y_bounds[0]) / 127.0
    div_stats = compute_discrete_divergence(out["field"][:, 1:2], out["field"][:, 2:3], dx=dx, dy=dy)
    max_div = float(div_stats["div"][..., 2:-2, 2:-2].abs().max().item())
    rel_res = float(div_stats["rel_continuity_residual"].max().item())
    assert max_div < 1e-5, f"Expected < 1e-5 divergence, got {max_div}"
    assert rel_res < 1e-5, f"Expected < 1e-5 relative residual, got {rel_res}"

    # Backward gradient check
    loss_fn = PhysicsInformedLoss(
        lambda_rel_l2=1.0, lambda_continuity=0.1, lambda_bernoulli=0.05, lambda_kutta=0.05, lambda_surface=0.5
    )
    loss, _ = loss_fn(out["field"], target_field, geom=geom, pred_surface_cp=out["cp_surface"], target_surface_cp=target_surf)
    loss.backward()
    grads = [p.grad.abs().sum().item() for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0 and sum(grads) > 0.0


def test_upgrade_c_inverse_trim_and_autograd_vs_fd() -> None:
    cfg = ExperimentConfig()
    cfg.model.variant = "spark"
    cfg.upgrades.surface_head.enabled = True
    model = SARODFNOv2(cfg).eval()
    geom = AirfoilSurfaceGeometry.create(512)

    c0 = generate_synthetic_case(0.0, 4.0e6)
    base_spatial = torch.stack(
        [torch.from_numpy(c0["x"]), torch.from_numpy(c0["y"]), torch.from_numpy(c0["sdf"])], dim=0
    ).unsqueeze(0)

    opt = DifferentiableTrimOptimizer(model, base_spatial, geom)

    # Finite-difference vs autograd check on d(Cl)/d(alpha)
    alpha_val = 4.0
    alpha_t = torch.tensor([alpha_val], dtype=torch.float32, requires_grad=True)
    re_t = torch.tensor([4.0], dtype=torch.float32)
    aero = opt.evaluate_wing_aero(alpha_t, re_t)
    grad_ad = float(torch.autograd.grad(aero["cl"][0], alpha_t)[0].item())

    eps = 1e-3
    with torch.no_grad():
        cl_plus = float(opt.evaluate_wing_aero(torch.tensor([alpha_val + eps]), re_t)["cl"][0].item())
        cl_minus = float(opt.evaluate_wing_aero(torch.tensor([alpha_val - eps]), re_t)["cl"][0].item())
    grad_fd = (cl_plus - cl_minus) / (2.0 * eps)
    assert abs(grad_ad - grad_fd) < 1e-3, f"Autograd {grad_ad} != FD {grad_fd}"

    # Verify single-airfoil & tailplane trim optimization loops run and reduce loss
    res1 = opt.optimize_single_airfoil_trim(target_cl=0.5, steps=8, lr=0.2)
    assert res1["history"][-1]["loss"] <= res1["history"][0]["loss"] + 1e-6

    res2 = opt.optimize_tailplane_trim(target_cl_total=0.6, tail_cfg=TailPlaneConfig(), steps=8, lr=0.2)
    assert len(res2["history"]) == 8


@pytest.mark.parametrize("cls_name,cls", [("dense", DenseFNO), ("hybrid_tucker", HybridTuckerFNO), ("spark", SPARKFNO)])
def test_onnx_export_and_parity(cls_name: str, cls) -> None:
    model = cls().eval()
    x = torch.randn(1, 5, 128, 128, dtype=torch.float32)
    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = os.path.join(tmpdir, f"{cls_name}.onnx")
        export_to_onnx(model, onnx_path, input_shape=(1, 5, 128, 128))
        parity = verify_onnx_parity(model, onnx_path, x)
        assert parity["max_abs_err"] < 1e-4, f"{cls_name} ONNX parity failed: {parity}"


def test_mini_batch_training_smoke_and_stats() -> None:
    cfg = ExperimentConfig()
    cfg.model.variant = "spark"
    cfg.data.batch_size = 2
    cfg.upgrades.surface_head.enabled = True
    cfg.upgrades.streamfunction_head.enabled = True
    cfg.upgrades.physics_loss.enabled = True
    cfg.data.target_fields = ["cp", "u", "v"]
    cfg.train.device = "cpu"

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg.train.output_dir = tmpdir
        res = train_and_evaluate(cfg, seed=42, max_epochs=1, max_batches=2)
        assert os.path.isfile(res["checkpoint"])
        assert len(res["history"]) == 1

    mean, lo, hi = bootstrap_ci([0.1, 0.2, 0.15, 0.12, 0.18])
    assert lo <= mean <= hi
    w_res = wilcoxon_compare([0.3, 0.4, 0.35, 0.31, 0.39], [0.8, 0.9, 0.85, 0.82, 0.88])
    assert 0.0 <= w_res["p_value"] <= 1.0


def test_tier1_baselines_sobolev_and_stats() -> None:
    shrunk_10k, info_10k = build_shrunk_dense_fno(target_params=9_969)
    shrunk_56k, info_56k = build_shrunk_dense_fno(target_params=56_513)
    assert abs(info_10k["actual_params"] - 9_969) < 2500
    assert abs(info_56k["actual_params"] - 56_513) < 5000

    x = torch.randn(1, 5, 128, 128)
    for model in (shrunk_10k.eval(), shrunk_56k.eval(), PureTuckerFNO().eval(), PureLocalConvFNO().eval()):
        with torch.no_grad():
            y = model(x)
        assert y.shape == (1, 1, 128, 128)

    # POD-GP / POD-RBF sanity check on tiny synthetic dataset
    rng = np.random.default_rng(0)
    params = np.array([[0.0, 2.0e6], [4.0, 3.0e6], [8.0, 4.0e6], [10.0, 5.0e6]], dtype=np.float64)
    fields = rng.normal(size=(4, 16, 16)).astype(np.float32)
    pod_gp = PODSurrogate(n_modes=3, regressor_type="gp").fit(params, fields)
    mean_gp, std_gp = pod_gp.predict(params[:2], return_std=True)
    assert mean_gp.shape == (2, 16, 16)
    assert std_gp.shape == (2, 16, 16)

    # Sobolev spectral regularization loss + backward check
    sob = SobolevSpectralLoss()
    pred = torch.randn(2, 1, 128, 128, requires_grad=True)
    tgt = torch.randn(2, 1, 128, 128)
    loss, logs = sob(pred, tgt)
    loss.backward()
    assert pred.grad is not None and "h1_grad" in logs and "spectral_hf" in logs

    # Rigorous statistics checks
    seed_stats = summarize_seeds([0.35, 0.37, 0.33])
    assert seed_stats["n_seeds"] == 3 and seed_stats["std"] > 0.0
    m10k, lo10k, hi10k = bootstrap_ci_10k([0.2, 0.3, 0.25, 0.28, 0.22], n_boot=500)
    assert lo10k <= m10k <= hi10k
    holm = holm_bonferroni({"m1_vs_m2": 0.01, "m1_vs_m3": 0.04})
    assert holm["m1_vs_m2"]["p_holm"] <= 0.02
    pw = pairwise_wilcoxon_suite(
        {"a": [0.1, 0.2, 0.15, 0.11, 0.18, 0.14], "b": [0.5, 0.6, 0.55, 0.52, 0.59, 0.51]},
        pairs=[("a", "b")],
    )
    assert "a__vs__b" in pw


def test_tier2_skin_friction_wing_tail_shape_uq_and_su2() -> None:
    cfg = ExperimentConfig()
    cfg.model.variant = "spark"
    cfg.upgrades.surface_head.enabled = True
    cfg.upgrades.surface_head.skin_friction = True
    model = SARODFNOv2(cfg).eval()

    geom, kappa = build_naca4_surface_geometry(m=0.02, p=0.4, t=0.12, n_faces=512)
    assert kappa.shape == (512,)
    x = torch.randn(1, 5, 128, 128)
    with torch.no_grad():
        out = model(x, geom=geom)
    assert out["cp_surface"] is not None
    assert out["cf_surface"] is not None and out["cf_surface"].shape == (1, 512)
    assert out["cd_f"] is not None

    sf = SkinFrictionHead(latent_dim=24)
    res_sf = sf(torch.randn(1, 512, 24), out["cp_surface"], geom, torch.tensor([4.0 / 6.0]), torch.tensor([5.0]), kappa)
    assert float(res_sf["cf_surface"].min().item()) >= 0.0

    wt = WingTailGeometry()
    loads = compute_wing_tail_loads(
        torch.tensor([0.7]), torch.tensor([0.02]), torch.tensor([0.0]),
        torch.tensor([-0.05]), torch.tensor([0.005]), wt,
    )
    assert "cm_cg" in loads
    assert compute_static_margin(cl_alpha_wing=0.1, cl_alpha_tail=0.09, geom=wt) > 0.0

    # Newton wing-tail trim + differentiable NACA4 shape opt smoke check
    c0 = generate_synthetic_case(0.0, 4.0e6)
    base_spatial = torch.stack(
        [torch.from_numpy(c0["x"]), torch.from_numpy(c0["y"]), torch.from_numpy(c0["sdf"])], dim=0
    ).unsqueeze(0)
    trim_opt = DifferentiableTrimOptimizer(model, base_spatial, geom)
    newton_res = trim_opt.optimize_wing_tail_newton(target_cl_total=0.5, max_iter=3)
    assert "final_residual" in newton_res and len(newton_res["history"]) >= 1

    shape_opt = DifferentiableShapeOptimizer(model, base_spatial[0, 0], base_spatial[0, 1], geom)
    shape_res = shape_opt.optimize_shape(target_cl=0.5, steps=2)
    assert len(shape_res["history"]) == 2

    # Deep Ensemble UQ & Calibration + SU2 grid alignment
    uq = DeepEnsembleUQ([model, SARODFNOv2(cfg).eval()])
    uq_out = uq.predict_with_uncertainty(x, torch.tensor([5.0]), geom)
    assert "cl_std" in uq_out and uq_out["field_mean"].shape == (1, 1, 128, 128)
    cal = evaluate_uq_calibration(uq_out["field_mean"].numpy(), uq_out["field_std"].numpy(), np.zeros((1, 1, 128, 128)))
    assert 0.0 <= cal["empirical_95_coverage"] <= 1.0

    xs, ys = np.meshgrid(np.linspace(-1.0, 2.0, 32), np.linspace(-1.0, 1.0, 32))
    aligned = resample_su2_field_to_sarod_grid(xs, ys, np.zeros_like(xs))
    assert aligned["cp"].shape == (128, 128)
    disc = compute_cross_solver_discrepancy(aligned["cp"], np.ones((128, 128), dtype=np.float32))
    assert "surrogate_vs_su2_rel_l2_pct" in disc


def test_tier3_fused_sram_cli_and_mcp_server() -> None:
    for cls in (DenseFNO, HybridTuckerFNO, SPARKFNO):
        m = cls().eval()
        fused = FusedInferenceWrapper(m, onnx_safe=False).eval()
        x = torch.randn(1, 5, 128, 128)
        with torch.no_grad():
            max_diff = float((m(x) - fused(x)).abs().max().item())
        assert max_diff < 1e-4, f"Fused wrapper parity mismatch: {max_diff}"

    sram = check_sram_budgets(SPARKFNO())
    assert sram["fits_stm32f4_192kb_fp32"] is True
    assert sram["fits_64kb_int8"] is True

    parser = build_parser()
    args = parser.parse_args(["verify-params"])
    assert args.command == "verify-params"

    res_mcp = infer_surrogate(model_name="spark", alpha_deg=4.0, use_ensemble_uq=False)
    assert "cl" in res_mcp and res_mcp["weights_mode"] == "untrained_verification"
    trim_mcp = solve_wing_tail_trim(target_cl=0.5, model_name="spark")
    assert "alpha_deg" in trim_mcp
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
        np.savez(tf.name, cp=np.zeros((128, 128), dtype=np.float32), alpha_deg=np.array(4.0))
        tmp_npz = tf.name
    try:
        phys_mcp = audit_flow_physics(tmp_npz)
        assert "max_cp_fluid" in phys_mcp
    finally:
        os.remove(tmp_npz)
