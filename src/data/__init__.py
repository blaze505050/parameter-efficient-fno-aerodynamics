"""Datasets, splits, and synthetic verification generator."""

from .dataset import (
    CaseSpec,
    SARODFlowDataset,
    build_sarod_150_specs,
    discover_case_specs,
    parse_case_metadata,
    split_sarod_105_45,
    split_sarod_extrapolation,
)
from .synthetic import generate_synthetic_case, make_sarod_cartesian_grid

__all__ = [
    "CaseSpec",
    "SARODFlowDataset",
    "build_sarod_150_specs",
    "discover_case_specs",
    "generate_synthetic_case",
    "make_sarod_cartesian_grid",
    "parse_case_metadata",
    "split_sarod_105_45",
    "split_sarod_extrapolation",
]
