from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd


def bootstrap_ate_ci(
    df: pd.DataFrame,
    outcome_col: str = "rqi",
    arm_col: str = "arm",
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)

    control = df.loc[df[arm_col] == "control", outcome_col].to_numpy(dtype=float)
    treatment = df.loc[df[arm_col] == "treatment", outcome_col].to_numpy(dtype=float)

    if len(control) == 0 or len(treatment) == 0:
        raise ValueError("Both control and treatment groups must be non-empty.")

    samples = []
    for _ in range(n_boot):
        c = rng.choice(control, size=len(control), replace=True)
        t = rng.choice(treatment, size=len(treatment), replace=True)
        samples.append(float(np.mean(t) - np.mean(c)))

    lower = float(np.quantile(samples, alpha / 2))
    upper = float(np.quantile(samples, 1 - alpha / 2))
    return lower, upper