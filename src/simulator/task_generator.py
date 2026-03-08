from __future__ import annotations

import random
from typing import Dict, List

from src.simulator.user_agent import Task


def load_tasks(tasks_cfg: Dict) -> List[Task]:
    tasks = []
    for item in tasks_cfg["tasks"]:
        tasks.append(
            Task(
                task_id=str(item["id"]),
                task_type=str(item["type"]),
                prompt_template=str(item["prompt_template"]),
                difficulty=float(item["difficulty"]),
                format_sensitive=bool(item["format_sensitive"]),
            )
        )
    return tasks


def sample_task(tasks: List[Task]) -> Task:
    return random.choice(tasks)