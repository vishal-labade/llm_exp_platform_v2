from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--leaderboard-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def _pick_effect_column(df: pd.DataFrame) -> str:
    if "ate_rqi_cuped" in df.columns and df["ate_rqi_cuped"].notna().any():
        return "ate_rqi_cuped"
    return "ate_rqi"


def _pick_ci_columns(effect_col: str) -> tuple[str | None, str | None]:
    if effect_col == "ate_rqi_cuped":
        return "ci_low_rqi_cuped", "ci_high_rqi_cuped"
    if effect_col == "ate_rqi":
        return "ci_low_rqi", "ci_high_rqi"
    return None, None


def plot_ate_with_ci(df: pd.DataFrame, output_path: Path) -> None:
    df = df.copy()

    effect_col = _pick_effect_column(df)
    ci_low_col, ci_high_col = _pick_ci_columns(effect_col)

    df = df[df["status"] == "ok"].copy()
    df = df.sort_values(by=effect_col, ascending=True).reset_index(drop=True)

    y_labels = df["experiment_id"].tolist()
    x = df[effect_col].astype(float).tolist()

    if ci_low_col and ci_high_col and ci_low_col in df.columns and ci_high_col in df.columns:
        ci_low = df[ci_low_col].astype(float).tolist()
        ci_high = df[ci_high_col].astype(float).tolist()
        xerr_left = [xi - lo for xi, lo in zip(x, ci_low)]
        xerr_right = [hi - xi for xi, hi in zip(x, ci_high)]
        xerr = [xerr_left, xerr_right]
    else:
        xerr = None

    fig, ax = plt.subplots(figsize=(10, max(4, len(df) * 0.7)))
    y_pos = list(range(len(df)))

    ax.errorbar(
        x,
        y_pos,
        xerr=xerr,
        fmt="o",
        capsize=4,
    )
    ax.axvline(0.0, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel(effect_col)
    ax.set_ylabel("experiment_id")
    ax.set_title("Leaderboard: treatment effect on response quality")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_resolution_vs_latency(df: pd.DataFrame, output_path: Path) -> None:
    df = df.copy()
    df = df[df["status"] == "ok"].copy()

    required = [
        "treatment_resolution_rate",
        "treatment_avg_latency_ms",
        "experiment_id",
    ]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column for plot: {col}")

    x = df["treatment_avg_latency_ms"].astype(float)
    y = df["treatment_resolution_rate"].astype(float)
    labels = df["experiment_id"].astype(str).tolist()

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(x, y)

    for xi, yi, label in zip(x, y, labels):
        ax.annotate(label, (xi, yi), xytext=(4, 4), textcoords="offset points")

    ax.set_xlabel("treatment_avg_latency_ms")
    ax.set_ylabel("treatment_resolution_rate")
    ax.set_title("Treatment resolution vs treatment latency")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()

    leaderboard_path = Path(args.leaderboard_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(leaderboard_path)

    plot_ate_with_ci(df, output_dir / "leaderboard_ate_rqi.png")
    plot_resolution_vs_latency(df, output_dir / "leaderboard_resolution_vs_latency.png")

    print(
        {
            "leaderboard_csv": str(leaderboard_path),
            "output_dir": str(output_dir),
            "files": [
                str(output_dir / "leaderboard_ate_rqi.png"),
                str(output_dir / "leaderboard_resolution_vs_latency.png"),
            ],
        }
    )


if __name__ == "__main__":
    main()