"""Statistical evaluation, UQ calibration, and cross-solver validation."""

from .statistics import bootstrap_ci_10k, holm_bonferroni, pairwise_wilcoxon_suite, summarize_seeds
from .uncertainty import DeepEnsembleUQ, evaluate_uq_calibration
from .cross_solver import compute_cross_solver_discrepancy, resample_su2_field_to_sarod_grid

__all__ = [
    "bootstrap_ci_10k",
    "holm_bonferroni",
    "pairwise_wilcoxon_suite",
    "summarize_seeds",
    "DeepEnsembleUQ",
    "evaluate_uq_calibration",
    "compute_cross_solver_discrepancy",
    "resample_su2_field_to_sarod_grid",
]
