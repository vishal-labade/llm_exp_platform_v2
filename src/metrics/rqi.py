from __future__ import annotations

from typing import Dict


def compute_rqi(conv: Dict) -> float:
    """
    Response Quality Index.
    Higher is better.
    """
    extra_turns = max(0, int(conv["turns"]) - 1)

    rqi = (
        1.0 * float(conv["resolution"])
        - 1.0 * float(conv["abandon"])
        - 0.5 * float(conv["retry_count"] > 0)
        - 0.2 * extra_turns
        - 0.3 * float(conv["format_error"])
    )
    return round(rqi, 4)