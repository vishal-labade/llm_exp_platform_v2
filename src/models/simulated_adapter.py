from __future__ import annotations

import random
from typing import Dict, List

from src.models.base import BaseModelAdapter


class SimulatedModelAdapter(BaseModelAdapter):
    def generate(
        self,
        messages: List[Dict[str, str]],
        model_spec: Dict,
    ) -> Dict:
        latency_ms = max(
            50.0,
            random.gauss(
                float(model_spec.get("latency_mean_ms", 900.0)),
                float(model_spec.get("latency_std_ms", 120.0)),
            ),
        )

        user_prompt = ""
        for msg in reversed(messages):
            if msg["role"] == "user":
                user_prompt = msg["content"]
                break

        text = f"Simulated response: {user_prompt[:160]}"
        tokens_out = max(1, len(text.split()))

        return {
            "text": text,
            "latency_ms": round(latency_ms, 2),
            "tokens_out": tokens_out,
            "raw": None,
        }