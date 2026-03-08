from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List


class BaseModelAdapter(ABC):
    @abstractmethod
    def generate(
        self,
        messages: List[Dict[str, str]],
        model_spec: Dict,
    ) -> Dict:
        """
        Returns:
            {
                "text": str,
                "latency_ms": float,
                "tokens_out": int | None,
                "raw": dict | None,
            }
        """
        raise NotImplementedError