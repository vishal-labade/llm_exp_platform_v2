from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Persona:
    name: str
    patience: float
    retry_rate: float
    clarify_rate: float
    abandon_if_bad_response: float
    verbosity: float


@dataclass(frozen=True)
class Task:
    task_id: str
    task_type: str
    prompt_template: str
    difficulty: float
    format_sensitive: bool