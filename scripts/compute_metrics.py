from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.causal.ate import compute_ate
from src.causal.bootstrap_ci import bootstrap_ate_ci
from src.causal.cuped import add_user_preperiod_features, cuped_adjust
from src.metrics.rqi import compute_rqi
from src.metrics.signals import aggregate_conversation
from src.utils.config_loader import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-config", required=True)
    return parser.parse_args()


def read_jsonl(path: Path) -> List[Dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def add_arm_level_summary(summary: Dict, conv_df: pd.DataFrame) -> None:
    for arm in ["control", "treatment"]:
        arm_df = conv_df.loc[conv_df["arm"] == arm].copy()
        if arm_df.empty:
            continue

        summary[f"{arm}_n_conversations"] = int(len(arm_df))
        summary[f"{arm}_mean_rqi"] = round(float(arm_df["rqi"].mean()), 4)
        summary[f"{arm}_mean_rqi_cuped"] = round(float(arm_df["rqi_cuped"].mean()), 4)
        summary[f"{arm}_resolution_rate"] = round(float(arm_df["resolution"].mean()), 4)
        summary[f"{arm}_abandon_rate"] = round(float(arm_df["abandon"].mean()), 4)
        summary[f"{arm}_retry_rate"] = round(float((arm_df["retry_count"] > 0).mean()), 4)
        summary[f"{arm}_avg_turns"] = round(float(arm_df["turns"].mean()), 4)
        summary[f"{arm}_avg_latency_ms"] = round(float(arm_df["avg_latency_ms"].mean()), 2)
        summary[f"{arm}_avg_answer_score"] = round(float(arm_df["avg_answer_score"].mean()), 4)

        tokens = arm_df["avg_tokens_out"].dropna()
        if not tokens.empty:
            summary[f"{arm}_avg_tokens_out"] = round(float(tokens.mean()), 2)


def main() -> None:
    args = parse_args()
    exp_cfg = load_yaml(args.experiment_config)

    experiment_name = exp_cfg["experiment_name"]
    log_path = Path(exp_cfg["output"]["log_dir"]) / f"{experiment_name}.jsonl"
    results_dir = Path(exp_cfg["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    events = read_jsonl(log_path)
    events_df = pd.DataFrame(events)
    events_df.to_csv(results_dir / "metrics_turn.csv", index=False)

    grouped = []
    for _, group in events_df.groupby("conversation_id", sort=False):
        records = group.sort_values("turn").to_dict(orient="records")
        conv = aggregate_conversation(records)
        conv["rqi"] = compute_rqi(conv)
        grouped.append(conv)

    conv_df = pd.DataFrame(grouped)
    conv_df = add_user_preperiod_features(conv_df)
    conv_df = cuped_adjust(conv_df, outcome_col="rqi", covariate_col="pre_metric")
    conv_df.to_csv(results_dir / "metrics_run.csv", index=False)

    control_mean, treatment_mean, ate = compute_ate(conv_df, outcome_col="rqi")
    ci_low, ci_high = bootstrap_ate_ci(conv_df, outcome_col="rqi", seed=int(exp_cfg["seed"]))

    c_mean_c, t_mean_c, ate_cuped = compute_ate(conv_df, outcome_col="rqi_cuped")
    ci_low_c, ci_high_c = bootstrap_ate_ci(
        conv_df,
        outcome_col="rqi_cuped",
        seed=int(exp_cfg["seed"]),
    )

    summary = {
        "experiment_name": experiment_name,
        "n_conversations": int(len(conv_df)),
        "control_mean_rqi": round(control_mean, 4),
        "treatment_mean_rqi": round(treatment_mean, 4),
        "ate_rqi": round(ate, 4),
        "ci_low_rqi": round(ci_low, 4),
        "ci_high_rqi": round(ci_high, 4),
        "control_mean_rqi_cuped": round(c_mean_c, 4),
        "treatment_mean_rqi_cuped": round(t_mean_c, 4),
        "ate_rqi_cuped": round(ate_cuped, 4),
        "ci_low_rqi_cuped": round(ci_low_c, 4),
        "ci_high_rqi_cuped": round(ci_high_c, 4),
        "cuped_theta": round(float(conv_df["cuped_theta"].iloc[0]), 6),
        "resolution_rate": round(float(conv_df["resolution"].mean()), 4),
        "abandon_rate": round(float(conv_df["abandon"].mean()), 4),
        "retry_rate": round(float((conv_df["retry_count"] > 0).mean()), 4),
        "avg_turns": round(float(conv_df["turns"].mean()), 4),
        "avg_latency_ms": round(float(conv_df["avg_latency_ms"].mean()), 2),
    }

    avg_tokens_series = conv_df["avg_tokens_out"].dropna()
    if not avg_tokens_series.empty:
        summary["avg_tokens_out"] = round(float(avg_tokens_series.mean()), 2)

    add_arm_level_summary(summary, conv_df)

    with open(results_dir / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()