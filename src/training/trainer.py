"""SAROD 2026 training loop, OneCycleLR schedule, and statistical evaluation."""

from __future__ import annotations

import json
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import wilcoxon
from torch.utils.data import DataLoader

from src.aerodynamics.geometry import AirfoilSurfaceGeometry, compute_aero_coefficients_from_field, integrate_surface_coefficients
from src.config import ExperimentConfig
from src.data.dataset import (
    SARODFlowDataset,
    discover_case_specs,
    split_sarod_105_45,
    split_sarod_extrapolation,
)
from src.models.fno import count_parameters
from src.models.fno_v2 import SARODFNOv2
from src.upgrades.physics_loss import PhysicsInformedLoss, relative_l2_loss


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 42
) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) using percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return float(arr.mean()), lo, hi


def wilcoxon_compare(errors_a: Sequence[float], errors_b: Sequence[float]) -> Dict[str, float]:
    """Paired two-sided Wilcoxon signed-rank test on per-case errors."""
    stat, p_val = wilcoxon(np.asarray(errors_a, dtype=np.float64), np.asarray(errors_b, dtype=np.float64))
    return {"statistic": float(stat), "p_value": float(p_val)}


def build_dataloaders(cfg: ExperimentConfig) -> Tuple[DataLoader, DataLoader]:
    specs = discover_case_specs(cfg.data.data_root)
    if cfg.data.split_mode == "sarod_105_45":
        train_specs, test_specs = split_sarod_105_45(specs)
    elif cfg.data.split_mode == "extrapolation":
        train_specs, test_specs = split_sarod_extrapolation(specs)
    else:
        n_tr = int(0.7 * len(specs))
        train_specs, test_specs = specs[:n_tr], specs[n_tr:]

    train_ds = SARODFlowDataset(
        train_specs,
        target_fields=cfg.data.target_fields,
        grid_size=cfg.data.grid_size,
        x_bounds=cfg.data.x_bounds,
        y_bounds=cfg.data.y_bounds,
        cache_in_memory=cfg.data.cache_in_memory,
    )
    test_ds = SARODFlowDataset(
        test_specs,
        target_fields=cfg.data.target_fields,
        grid_size=cfg.data.grid_size,
        x_bounds=cfg.data.x_bounds,
        y_bounds=cfg.data.y_bounds,
        cache_in_memory=cfg.data.cache_in_memory,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
    )
    return train_loader, test_loader


def train_and_evaluate(
    cfg: ExperimentConfig,
    seed: int = 42,
    max_epochs: Optional[int] = None,
    max_batches: Optional[int] = None,
) -> Dict[str, Any]:
    """Train SARODFNOv2 (or baseline when upgrades disabled) and evaluate on test split."""
    seed_everything(seed)
    device = torch.device(cfg.train.device if (cfg.train.device == "cuda" and torch.cuda.is_available()) else "cpu")

    train_loader, test_loader = build_dataloaders(cfg)
    model = SARODFNOv2(cfg).to(device)
    geom = AirfoilSurfaceGeometry.create(cfg.upgrades.surface_head.n_surface_points, device=device)

    epochs = max_epochs or cfg.train.epochs
    steps_per_epoch = min(len(train_loader), max_batches) if max_batches else max(len(train_loader), 1)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr_max, weight_decay=cfg.train.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg.train.lr_max,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
    )

    use_phys = cfg.upgrades.physics_loss.enabled
    criterion = PhysicsInformedLoss(
        lambda_rel_l2=cfg.upgrades.physics_loss.lambda_rel_l2 if use_phys else 1.0,
        lambda_continuity=cfg.upgrades.physics_loss.lambda_continuity if use_phys else 0.0,
        lambda_bernoulli=cfg.upgrades.physics_loss.lambda_bernoulli if use_phys else 0.0,
        lambda_kutta=cfg.upgrades.physics_loss.lambda_kutta if use_phys else 0.0,
        lambda_surface=cfg.upgrades.physics_loss.lambda_surface if (use_phys or cfg.upgrades.surface_head.enabled) else 0.0,
        x_bounds=cfg.data.x_bounds,
        y_bounds=cfg.data.y_bounds,
    )

    history: List[Dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        for b_idx, batch in enumerate(train_loader):
            if max_batches is not None and b_idx >= max_batches:
                break
            inputs = batch["inputs"].to(device)
            targets = batch["targets"].to(device)
            sdf = inputs[:, 2:3]
            surf_tgt = batch.get("cp_surface")
            if surf_tgt is not None:
                surf_tgt = surf_tgt.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(inputs, geom=geom)
            loss, _ = criterion(
                out["field"], targets, geom=geom, sdf=sdf,
                pred_surface_cp=out["cp_surface"], target_surface_cp=surf_tgt,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            ep_loss += float(loss.detach().item())
            n_batches += 1

        history.append({"epoch": epoch, "train_loss": ep_loss / max(n_batches, 1)})

    # Evaluation
    model.eval()
    case_cp_l2: List[float] = []
    case_cl_err: List[float] = []
    with torch.no_grad():
        for b_idx, batch in enumerate(test_loader):
            if max_batches is not None and b_idx >= max_batches:
                break
            inputs = batch["inputs"].to(device)
            targets = batch["targets"].to(device)
            alpha_deg = batch["alpha_deg"].to(device)

            out = model(inputs, geom=geom)
            pred_cp = out["field"][:, 0:1]
            tgt_cp = targets[:, 0:1]

            # Per-case relative L2
            for i in range(pred_cp.shape[0]):
                l2_i = float(relative_l2_loss(pred_cp[i : i + 1], tgt_cp[i : i + 1]).item())
                case_cp_l2.append(l2_i)

            aero_pred = (
                integrate_surface_coefficients(out["cp_surface"], alpha_deg, geom)
                if out["cp_surface"] is not None
                else compute_aero_coefficients_from_field(pred_cp, alpha_deg, geom, cfg.data.x_bounds, cfg.data.y_bounds)
            )
            aero_true = (
                integrate_surface_coefficients(batch["cp_surface"].to(device), alpha_deg, geom)
                if "cp_surface" in batch
                else compute_aero_coefficients_from_field(tgt_cp, alpha_deg, geom, cfg.data.x_bounds, cfg.data.y_bounds)
            )
            cl_diff = torch.abs(aero_pred["cl"] - aero_true["cl"]).cpu().tolist()
            case_cl_err.extend(cl_diff)

    cp_mean, cp_lo, cp_hi = bootstrap_ci(case_cp_l2) if case_cp_l2 else (0.0, 0.0, 0.0)
    cl_mean, cl_lo, cl_hi = bootstrap_ci(case_cl_err) if case_cl_err else (0.0, 0.0, 0.0)

    os.makedirs(cfg.train.output_dir, exist_ok=True)
    ckpt_path = os.path.join(cfg.train.output_dir, f"{cfg.model.variant}_seed{seed}.pt")
    torch.save({"model_state": model.state_dict(), "config": cfg.to_dict(), "seed": seed}, ckpt_path)

    summary = {
        "variant": cfg.model.variant,
        "seed": seed,
        "params": count_parameters(model),
        "cp_rel_l2_pct": cp_mean * 100.0,
        "cp_rel_l2_ci95_pct": [cp_lo * 100.0, cp_hi * 100.0],
        "cl_mae": cl_mean,
        "cl_mae_ci95": [cl_lo, cl_hi],
        "per_case_cp_l2": case_cp_l2,
        "per_case_cl_err": case_cl_err,
        "checkpoint": ckpt_path,
        "history": history,
    }
    with open(os.path.join(cfg.train.output_dir, f"{cfg.model.variant}_seed{seed}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
