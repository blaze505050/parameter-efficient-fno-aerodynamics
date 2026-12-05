"""Systematic Tier 1 ablation engine & Pareto frontier plotters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np


@dataclass
class AblationGrid:
    """Standard SAROD 2026 Tier 1 ablation sweeps."""

    spark_ranks: Tuple[int, ...] = (2, 4, 6, 8)
    spark_degrees: Tuple[int, ...] = (1, 3, 5, 7)
    mode_configs: Tuple[Tuple[int, int], ...] = ((12, 6), (16, 8), (24, 12), (32, 16))
    padding_values: Tuple[int, ...] = (0, 8, 16)


def plot_pareto_frontiers(
    records: Sequence[Dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Plot publication-ready Params vs Cp Rel. L2 (%) and Params vs Cl MAE Pareto charts.

    Each record requires keys: 'name', 'params', 'cp_l2_pct', 'cl_mae'.
    Optional keys: 'cp_l2_std', 'cl_mae_std', 'category'.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
    palette = {
        "dense": "#1f77b4",
        "shrunk_dense": "#17becf",
        "hybrid_tucker": "#d62728",
        "spark": "#9467bd",
        "rom": "#7f7f7f",
        "ablation": "#ff7f0e",
        "v2": "#2ca02c",
    }

    for r in records:
        cat = r.get("category", "ablation")
        color = palette.get(cat, "#333333")
        marker = "D" if cat == "v2" else ("s" if cat == "rom" else "o")
        p = max(float(r["params"]), 1.0)
        ax1.errorbar(
            p,
            r["cp_l2_pct"],
            yerr=r.get("cp_l2_std"),
            fmt=marker,
            color=color,
            markersize=8,
            capsize=3,
            label=r["name"],
        )
        ax2.errorbar(
            p,
            r["cl_mae"],
            yerr=r.get("cl_mae_std"),
            fmt=marker,
            color=color,
            markersize=8,
            capsize=3,
            label=r["name"],
        )

    for ax, ylabel, title in [
        (ax1, "Test Cp Relative L2 (%)", "Parameter Efficiency vs. Field Accuracy"),
        (ax2, "Lift Coefficient MAE", "Parameter Efficiency vs. Lift Accuracy"),
    ]:
        ax.set_xscale("log")
        ax.set_xlabel("Trainable / Stored Parameters (log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend(fontsize=7.5, loc="best", frameon=True)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path
