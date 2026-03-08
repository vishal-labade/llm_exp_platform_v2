from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.utils.config_loader import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-config", required=True)
    parser.add_argument("--sample-per-arm", type=int, default=10)
    return parser.parse_args()


def read_jsonl(path: Path) -> List[Dict]:
    records: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def build_conversation_lookup(events_df: pd.DataFrame) -> Dict[str, List[Dict]]:
    conversations: Dict[str, List[Dict]] = {}
    for conversation_id, group in events_df.groupby("conversation_id", sort=False):
        records = group.sort_values("turn").to_dict(orient="records")
        conversations[str(conversation_id)] = records
    return conversations


def export_sample_conversations(
    conv_df: pd.DataFrame,
    conversations: Dict[str, List[Dict]],
    results_dir: Path,
    sample_per_arm: int,
    arm: str,
) -> None:
    arm_df = conv_df.loc[conv_df["arm"] == arm].copy()
    if arm_df.empty:
        return

    arm_df = arm_df.sort_values(
        by=["rqi", "turns", "avg_latency_ms"],
        ascending=[True, False, False],
    )

    sampled_ids = arm_df["conversation_id"].head(sample_per_arm).tolist()
    out_path = results_dir / f"sample_conversations_{arm}.jsonl"

    with open(out_path, "w", encoding="utf-8") as f:
        for conversation_id in sampled_ids:
            payload = {
                "conversation_id": conversation_id,
                "arm": arm,
                "summary": arm_df.loc[
                    arm_df["conversation_id"] == conversation_id
                ].iloc[0].to_dict(),
                "events": conversations[conversation_id],
            }
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def summarize_by_group(
    df: pd.DataFrame,
    group_cols: List[str],
) -> pd.DataFrame:
    grouped = (
        df.groupby(group_cols, dropna=False)
        .agg(
            n_conversations=("conversation_id", "count"),
            mean_rqi=("rqi", "mean"),
            mean_rqi_cuped=("rqi_cuped", "mean"),
            resolution_rate=("resolution", "mean"),
            abandon_rate=("abandon", "mean"),
            retry_rate=("retry_count", lambda s: (s > 0).mean()),
            avg_turns=("turns", "mean"),
            avg_latency_ms=("avg_latency_ms", "mean"),
            avg_answer_score=("avg_answer_score", "mean"),
            avg_tokens_out=("avg_tokens_out", "mean"),
            format_error_rate=("format_error", "mean"),
        )
        .reset_index()
    )

    float_cols = [
        "mean_rqi",
        "mean_rqi_cuped",
        "resolution_rate",
        "abandon_rate",
        "retry_rate",
        "avg_turns",
        "avg_latency_ms",
        "avg_answer_score",
        "avg_tokens_out",
        "format_error_rate",
    ]
    for col in float_cols:
        if col in grouped.columns:
            grouped[col] = grouped[col].astype(float).round(4)

    return grouped


def main() -> None:
    args = parse_args()
    exp_cfg = load_yaml(args.experiment_config)

    experiment_name = exp_cfg["experiment_name"]
    log_path = Path(exp_cfg["output"]["log_dir"]) / f"{experiment_name}.jsonl"
    results_dir = Path(exp_cfg["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    events = read_jsonl(log_path)
    events_df = pd.DataFrame(events)

    metrics_run_path = results_dir / "metrics_run.csv"
    if not metrics_run_path.exists():
        raise FileNotFoundError(
            f"{metrics_run_path} not found. Run compute_metrics first."
        )

    conv_df = pd.read_csv(metrics_run_path)
    conversations = build_conversation_lookup(events_df)

    arm_summary = summarize_by_group(conv_df, ["arm"])
    arm_summary.to_csv(results_dir / "arm_summary.csv", index=False)

    task_arm_summary = summarize_by_group(conv_df, ["task_id", "arm"])
    task_arm_summary.to_csv(results_dir / "task_arm_summary.csv", index=False)

    persona_arm_summary = summarize_by_group(conv_df, ["persona", "arm"])
    persona_arm_summary.to_csv(results_dir / "persona_arm_summary.csv", index=False)

    export_sample_conversations(
        conv_df=conv_df,
        conversations=conversations,
        results_dir=results_dir,
        sample_per_arm=args.sample_per_arm,
        arm="control",
    )
    export_sample_conversations(
        conv_df=conv_df,
        conversations=conversations,
        results_dir=results_dir,
        sample_per_arm=args.sample_per_arm,
        arm="treatment",
    )

    summary = {
        "arm_summary_path": str(results_dir / "arm_summary.csv"),
        "task_arm_summary_path": str(results_dir / "task_arm_summary.csv"),
        "persona_arm_summary_path": str(results_dir / "persona_arm_summary.csv"),
        "sample_control_path": str(results_dir / "sample_conversations_control.jsonl"),
        "sample_treatment_path": str(results_dir / "sample_conversations_treatment.jsonl"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()