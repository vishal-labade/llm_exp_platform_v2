from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd


def compute_ate(
    df: pd.DataFrame,
    outcome_col: str = "rqi",
    arm_col: str = "arm",
) -> Tuple[float, float, float]:
    control = df.loc[df[arm_col] == "control", outcome_col].to_numpy(dtype=float)
    treatment = df.loc[df[arm_col] == "treatment", outcome_col].to_numpy(dtype=float)

    if len(control) == 0 or len(treatment) == 0:
        raise ValueError("Both control and treatment groups must be non-empty.")

    control_mean = float(np.mean(control))
    treatment_mean = float(np.mean(treatment))
    ate = treatment_mean - control_mean
    return control_mean, treatment_mean, ate