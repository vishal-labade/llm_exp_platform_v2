from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import yaml


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_summary(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite-config", required=True)
    parser.add_argument("--project-root", default=".")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    project_root = Path(args.project_root).resolve()
    suite_cfg = load_yaml(args.suite_config)

    suite_name = str(suite_cfg["suite_name"])
    suite_root_dir = project_root / suite_cfg["output"]["suite_root_dir"]
    suite_dir = suite_root_dir / suite_name

    rows: List[Dict[str, Any]] = []
    for exp in suite_cfg["experiments"]:
        experiment_id = str(exp["experiment_id"])
        summary_path = suite_dir / experiment_id / "results" / "experiment_summary.json"

        if not summary_path.exists():
            rows.append(
                {
                    "suite_name": suite_name,
                    "experiment_id": experiment_id,
                    "status": "missing_summary",
                }
            )
            continue

        summary = load_summary(summary_path)
        rows.append(
            {
                "suite_name": suite_name,
                "experiment_id": experiment_id,
                "status": "ok",
                "experiment_name": summary.get("experiment_name"),
                "n_conversations": summary.get("n_conversations"),
                "ate_rqi": summary.get("ate_rqi"),
                "ci_low_rqi": summary.get("ci_low_rqi"),
                "ci_high_rqi": summary.get("ci_high_rqi"),
                "ate_rqi_cuped": summary.get("ate_rqi_cuped"),
                "ci_low_rqi_cuped": summary.get("ci_low_rqi_cuped"),
                "ci_high_rqi_cuped": summary.get("ci_high_rqi_cuped"),
                "control_mean_rqi": summary.get("control_mean_rqi"),
                "treatment_mean_rqi": summary.get("treatment_mean_rqi"),
                "control_resolution_rate": summary.get("control_resolution_rate"),
                "treatment_resolution_rate": summary.get("treatment_resolution_rate"),
                "control_abandon_rate": summary.get("control_abandon_rate"),
                "treatment_abandon_rate": summary.get("treatment_abandon_rate"),
                "control_retry_rate": summary.get("control_retry_rate"),
                "treatment_retry_rate": summary.get("treatment_retry_rate"),
                "control_avg_turns": summary.get("control_avg_turns"),
                "treatment_avg_turns": summary.get("treatment_avg_turns"),
                "control_avg_latency_ms": summary.get("control_avg_latency_ms"),
                "treatment_avg_latency_ms": summary.get("treatment_avg_latency_ms"),
                "control_avg_tokens_out": summary.get("control_avg_tokens_out"),
                "treatment_avg_tokens_out": summary.get("treatment_avg_tokens_out"),
                "control_avg_answer_score": summary.get("control_avg_answer_score"),
                "treatment_avg_answer_score": summary.get("treatment_avg_answer_score"),
            }
        )

    df = pd.DataFrame(rows)

    sort_col = None
    if "ate_rqi_cuped" in df.columns and df["ate_rqi_cuped"].notna().any():
        sort_col = "ate_rqi_cuped"
    elif "ate_rqi" in df.columns:
        sort_col = "ate_rqi"

    if sort_col is not None:
        df = df.sort_values(
            by=["status", sort_col],
            ascending=[True, False],
            na_position="last",
        )

    leaderboard_path = suite_dir / "leaderboard.csv"
    df.to_csv(leaderboard_path, index=False)

    print(json.dumps(
        {
            "suite_name": suite_name,
            "leaderboard_path": str(leaderboard_path),
            "n_rows": len(df),
            "sort_col": sort_col,
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()