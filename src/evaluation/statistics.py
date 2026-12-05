"""Rigorous statistical reporting: train+test mean+-std, 10k bootstrap CIs, Holm-Bonferroni."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon


def summarize_seeds(values: Sequence[float]) -> Dict[str, float]:
    """Return mean and sample std across random seeds."""
    arr = np.asarray(values, dtype=np.float64)
    ddof = 1 if len(arr) > 1 else 0
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=ddof)), "n_seeds": int(len(arr))}


def bootstrap_ci_10k(
    per_case_errors: Sequence[float],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Case-level 10,000-resample percentile bootstrap 95% CI over test cases (e.g., N=45)."""
    arr = np.asarray(per_case_errors, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return float(arr.mean()), lo, hi


def holm_bonferroni(p_values: Dict[str, float], alpha: float = 0.05) -> Dict[str, Dict[str, float | bool]]:
    """Apply Holm-Bonferroni step-down family-wise error rate correction."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: Dict[str, Dict[str, float | bool]] = {}
    running_max = 0.0
    for rank, (name, p_raw) in enumerate(items):
        p_adj = min(1.0, max(running_max, p_raw * (m - rank)))
        running_max = p_adj
        adjusted[name] = {
            "p_raw": float(p_raw),
            "p_holm": float(p_adj),
            "significant": bool(p_adj < alpha),
        }
    return adjusted


def pairwise_wilcoxon_suite(
    per_case_dict: Dict[str, Sequence[float]],
    pairs: Sequence[Tuple[str, str]],
    alpha: float = 0.05,
) -> Dict[str, Dict[str, float | bool]]:
    """Run paired Wilcoxon signed-rank tests on matched test cases with Holm correction."""
    raw_p: Dict[str, float] = {}
    stats: Dict[str, float] = {}
    for a, b in pairs:
        ea = np.asarray(per_case_dict[a], dtype=np.float64)
        eb = np.asarray(per_case_dict[b], dtype=np.float64)
        assert len(ea) == len(eb), f"Paired test mismatch: {a}={len(ea)} vs {b}={len(eb)}"
        diff = ea - eb
        if np.allclose(diff, 0.0):
            stat, pval = 0.0, 1.0
        else:
            stat, pval = wilcoxon(ea, eb)
        key = f"{a}__vs__{b}"
        raw_p[key] = float(pval)
        stats[key] = float(stat)

    holm = holm_bonferroni(raw_p, alpha=alpha)
    for key in holm:
        holm[key]["statistic"] = stats[key]
    return holm
