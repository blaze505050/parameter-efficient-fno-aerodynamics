"""Typed configuration dataclasses and YAML serialization."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple
import yaml


@dataclass
class DataConfig:
    data_root: str = "./data/sarod_150"
    format: str = "auto"
    split_mode: str = "sarod_105_45"
    grid_size: Tuple[int, int] = (128, 128)
    x_bounds: Tuple[float, float] = (-0.5, 1.5)
    y_bounds: Tuple[float, float] = (-0.6, 0.6)
    in_channels: int = 5
    target_fields: List[str] = field(default_factory=lambda: ["cp"])
    batch_size: int = 8
    num_workers: int = 0
    cache_in_memory: bool = False


@dataclass
class ModelConfig:
    variant: str = "hybrid_tucker"
    width: int = 24
    depth: int = 4
    modes1: int = 24
    modes2: int = 12
    padding: int = 8
    proj_hidden: int = 128
    tucker_ranks: Tuple[int, int, int, int] = (8, 8, 8, 6)
    spark_rank: int = 4
    spark_poly_degree: int = 3


@dataclass
class SurfaceHeadConfig:
    enabled: bool = False
    n_surface_points: int = 512
    hidden_dim: int = 64
    cgrid_mode: bool = False
    skin_friction: bool = False


@dataclass
class StreamfunctionHeadConfig:
    enabled: bool = False
    hidden_dim: int = 32


@dataclass
class PhysicsLossConfig:
    enabled: bool = False
    lambda_rel_l2: float = 1.0
    lambda_continuity: float = 0.0
    lambda_bernoulli: float = 0.0
    lambda_kutta: float = 0.0
    lambda_surface: float = 0.0


@dataclass
class UpgradesConfig:
    surface_head: SurfaceHeadConfig = field(default_factory=SurfaceHeadConfig)
    streamfunction_head: StreamfunctionHeadConfig = field(default_factory=StreamfunctionHeadConfig)
    physics_loss: PhysicsLossConfig = field(default_factory=PhysicsLossConfig)


@dataclass
class TrainConfig:
    epochs: int = 1000
    lr_max: float = 2e-3
    weight_decay: float = 1e-4
    scheduler: str = "one_cycle"
    seeds: List[int] = field(default_factory=lambda: [42, 123, 456])
    device: str = "cuda"
    output_dir: str = "./results/baseline"


@dataclass
class ExperimentConfig:
    experiment_name: str = "sarod_2026_baseline"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    upgrades: UpgradesConfig = field(default_factory=UpgradesConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw: Dict[str, Any] = yaml.safe_load(f) or {}

        data_raw = raw.get("data", {})
        if "grid_size" in data_raw:
            data_raw["grid_size"] = tuple(data_raw["grid_size"])
        if "x_bounds" in data_raw:
            data_raw["x_bounds"] = tuple(data_raw["x_bounds"])
        if "y_bounds" in data_raw:
            data_raw["y_bounds"] = tuple(data_raw["y_bounds"])

        model_raw = raw.get("model", {})
        if "tucker_ranks" in model_raw:
            model_raw["tucker_ranks"] = tuple(model_raw["tucker_ranks"])

        upg_raw = raw.get("upgrades", {})
        upgrades = UpgradesConfig(
            surface_head=SurfaceHeadConfig(**upg_raw.get("surface_head", {})),
            streamfunction_head=StreamfunctionHeadConfig(**upg_raw.get("streamfunction_head", {})),
            physics_loss=PhysicsLossConfig(**upg_raw.get("physics_loss", {})),
        )

        return cls(
            experiment_name=raw.get("experiment_name", "sarod_2026_baseline"),
            data=DataConfig(**data_raw),
            model=ModelConfig(**model_raw),
            upgrades=upgrades,
            train=TrainConfig(**raw.get("train", {})),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
