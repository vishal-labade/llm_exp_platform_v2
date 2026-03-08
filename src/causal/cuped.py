from __future__ import annotations

import numpy as np
import pandas as pd


def add_user_preperiod_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates a simple pre-period covariate from prior conversations by the same user.
    We use expanding mean of prior retry burden as a baseline-like feature.
    """
    out = df.copy()
    out = out.sort_values(["user_id", "conversation_id"]).reset_index(drop=True)

    out["pre_metric"] = (
        out.groupby("user_id")["retry_count"]
        .transform(lambda s: s.shift(1).expanding().mean())
        .fillna(0.0)
    )
    return out


def cuped_adjust(
    df: pd.DataFrame,
    outcome_col: str = "rqi",
    covariate_col: str = "pre_metric",
) -> pd.DataFrame:
    out = df.copy()

    y = out[outcome_col].to_numpy(dtype=float)
    x = out[covariate_col].to_numpy(dtype=float)

    x_centered = x - np.mean(x)
    var_x = np.var(x_centered)

    if np.isclose(var_x, 0.0):
        out[f"{outcome_col}_cuped"] = y
        out["cuped_theta"] = 0.0
        return out

    cov_xy = np.cov(y, x_centered, ddof=0)[0, 1]
    theta = cov_xy / var_x

    out[f"{outcome_col}_cuped"] = y - theta * x_centered
    out["cuped_theta"] = float(theta)
    return out