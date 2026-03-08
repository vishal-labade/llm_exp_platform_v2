from __future__ import annotations

from typing import Dict


def get_model_spec(experiment_cfg: Dict, arm: str) -> Dict:
    if arm not in {"control", "treatment"}:
        raise ValueError(f"Unknown arm: {arm}")

    spec = experiment_cfg["models"][arm].copy()
    spec["arm"] = arm
    return spec