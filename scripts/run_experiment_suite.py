from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import yaml


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_yaml(path: str | Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)


def set_nested_key(obj: Dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cursor = obj
    for part in parts[:-1]:
        if part not in cursor or not isinstance(cursor[part], dict):
            cursor[part] = {}
        cursor = cursor[part]
    cursor[parts[-1]] = value


def apply_overrides(base_cfg: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    for dotted_key, value in overrides.items():
        set_nested_key(cfg, dotted_key, value)
    return cfg


def run_command(cmd: List[str], cwd: Path) -> None:
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def load_summary(summary_path: Path) -> Dict[str, Any]:
    with open(summary_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_leaderboard_rows(
    suite_name: str,
    suite_dir: Path,
    experiments: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for exp in experiments:
        experiment_id = exp["experiment_id"]
        exp_dir = suite_dir / experiment_id
        summary_path = exp_dir / "results" / "experiment_summary.json"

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

        row = {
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

        rows.append(row)

    return rows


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
    base_experiment_config_path = project_root / suite_cfg["base_experiment_config"]
    personas_config_path = project_root / suite_cfg["personas_config"]
    tasks_config_path = project_root / suite_cfg["tasks_config"]

    base_exp_cfg = load_yaml(base_experiment_config_path)

    suite_root_dir = project_root / suite_cfg["output"]["suite_root_dir"]
    suite_dir = suite_root_dir / suite_name
    suite_dir.mkdir(parents=True, exist_ok=True)

    sample_per_arm = int(suite_cfg.get("analysis", {}).get("sample_per_arm", 10))
    experiments = suite_cfg["experiments"]

    run_manifest = {
        "suite_name": suite_name,
        "started_at": datetime.utcnow().isoformat() + "Z",
        "base_experiment_config": str(base_experiment_config_path),
        "personas_config": str(personas_config_path),
        "tasks_config": str(tasks_config_path),
        "n_experiments": len(experiments),
    }
    with open(suite_dir / "suite_manifest.json", "w", encoding="utf-8") as f:
        json.dump(run_manifest, f, indent=2)

    for exp in experiments:
        experiment_id = str(exp["experiment_id"])
        overrides = exp.get("overrides", {})

        exp_dir = suite_dir / experiment_id
        config_dir = exp_dir / "config"
        logs_dir = exp_dir / "logs" / "conversations"
        results_dir = exp_dir / "results"

        exp_cfg = apply_overrides(base_exp_cfg, overrides)
        exp_cfg["experiment_name"] = experiment_id
        exp_cfg["output"]["log_dir"] = str(logs_dir)
        exp_cfg["output"]["results_dir"] = str(results_dir)

        generated_experiment_config_path = config_dir / "experiment.yaml"
        write_yaml(generated_experiment_config_path, exp_cfg)

        run_command(
            [
                sys.executable,
                "-m",
                "scripts.run_experiment",
                "--experiment-config",
                str(generated_experiment_config_path),
                "--personas-config",
                str(personas_config_path),
                "--tasks-config",
                str(tasks_config_path),
            ],
            cwd=project_root,
        )

        run_command(
            [
                sys.executable,
                "-m",
                "scripts.compute_metrics",
                "--experiment-config",
                str(generated_experiment_config_path),
            ],
            cwd=project_root,
        )

        run_command(
            [
                sys.executable,
                "-m",
                "scripts.analyze_experiment",
                "--experiment-config",
                str(generated_experiment_config_path),
                "--sample-per-arm",
                str(sample_per_arm),
            ],
            cwd=project_root,
        )

    leaderboard_rows = build_leaderboard_rows(
        suite_name=suite_name,
        suite_dir=suite_dir,
        experiments=experiments,
    )
    leaderboard_df = pd.DataFrame(leaderboard_rows)

    sort_col = None
    if "ate_rqi_cuped" in leaderboard_df.columns and leaderboard_df["ate_rqi_cuped"].notna().any():
        sort_col = "ate_rqi_cuped"
    elif "ate_rqi" in leaderboard_df.columns:
        sort_col = "ate_rqi"

    if sort_col is not None:
        leaderboard_df = leaderboard_df.sort_values(
            by=["status", sort_col],
            ascending=[True, False],
            na_position="last",
        )

    leaderboard_path = suite_dir / "leaderboard.csv"
    leaderboard_df.to_csv(leaderboard_path, index=False)

    print(json.dumps(
        {
            "suite_name": suite_name,
            "suite_dir": str(suite_dir),
            "leaderboard_path": str(leaderboard_path),
            "n_experiments": len(experiments),
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()