from __future__ import annotations

from src.models.base import BaseModelAdapter
from src.models.ollama_adapter import OllamaModelAdapter
from src.models.simulated_adapter import SimulatedModelAdapter


def build_model_adapter(adapter_name: str) -> BaseModelAdapter:
    adapter_name = adapter_name.strip().lower()

    if adapter_name == "simulated":
        return SimulatedModelAdapter()

    if adapter_name == "ollama":
        return OllamaModelAdapter()

    raise ValueError(f"Unsupported adapter: {adapter_name}")