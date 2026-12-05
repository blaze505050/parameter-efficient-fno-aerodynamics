"""CLI entrypoint for training SAROD 2026 baseline and v2 models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ExperimentConfig
from src.training.trainer import train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SAROD 2026 FNO v2")
    parser.add_argument("--config", type=str, default="configs/sarod_baseline.yaml")
    parser.add_argument("--variant", type=str, default=None, choices=["dense", "hybrid_tucker", "spark"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    if args.variant:
        cfg.model.variant = args.variant
    res = train_and_evaluate(cfg, seed=args.seed, max_epochs=args.epochs, max_batches=args.max_batches)
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_case_cp_l2", "per_case_cl_err", "history")}, indent=2))


if __name__ == "__main__":
    main()
