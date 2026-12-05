"""Single-command reproducibility script regenerating all paper tables & figures from JSON/CSV logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from src.experiments.ablations import plot_pareto_frontiers


def generate_latex_table(models_dict: Dict[str, Dict[str, Any]]) -> str:
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Model & Params & Train $C_p$ $L_2$ (\%) & Test $C_p$ $L_2$ (\%) [95\% CI] & $\Delta C_l$ MAE \\",
        r"\midrule",
    ]
    for name, m in models_dict.items():
        tr = m.get("train_cp_l2_pct_mean")
        tr_str = f"{tr:.2f}" if isinstance(tr, (int, float)) else "--"
        te_ci = m.get("cp_l2_pct_ci", [0.0, 0.0, 0.0])
        cl_ci = m.get("cl_mae_ci", [0.0, 0.0, 0.0])
        safe_name = name.replace("_", r"\_")
        lines.append(
            f"{safe_name} & {m.get('params', 0):,} & {tr_str} & "
            f"{te_ci[0]:.2f} [{te_ci[1]:.2f}, {te_ci[2]:.2f}] & {cl_ci[0]:.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def reproduce_from_logs(logs_dir: str | Path, out_dir: str | Path) -> Dict[str, str]:
    logs_path = Path(logs_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    artifacts: Dict[str, str] = {}

    cmp_candidates = [
        logs_path / "tables/sarod_v2_comparison.json",
        logs_path / "sarod_v2_comparison.json",
    ]
    for cand in cmp_candidates:
        if cand.exists():
            data = json.loads(cand.read_text(encoding="utf-8"))
            models = data.get("models", {})
            tex_path = out_path / "table_accuracy_reproduced.tex"
            tex_path.write_text(generate_latex_table(models), encoding="utf-8")
            artifacts["latex_accuracy_table"] = str(tex_path)

            pareto_recs: List[Dict[str, Any]] = []
            for k, v in models.items():
                pareto_recs.append(
                    {
                        "name": k,
                        "params": v["params"],
                        "cp_l2_pct": v["cp_l2_pct_ci"][0],
                        "cl_mae": v["cl_mae_ci"][0],
                        "category": "v2" if "v2" in k else ("spark" if "spark" in k else ("hybrid_tucker" if "hybrid" in k else "dense")),
                    }
                )
            if pareto_recs:
                fig_p = plot_pareto_frontiers(pareto_recs, out_path / "pareto_reproduced.png")
                artifacts["pareto_figure"] = str(fig_p)
            break

    manifest_path = out_path / "reproduce_manifest.json"
    manifest_path.write_text(json.dumps(artifacts, indent=2), encoding="utf-8")
    return artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate SAROD v2 tables & figures from saved logs.")
    parser.add_argument("--logs-dir", type=str, default="results")
    parser.add_argument("--out-dir", type=str, default="results/paper_artifacts")
    args = parser.parse_args()
    out = reproduce_from_logs(args.logs_dir, args.out_dir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
