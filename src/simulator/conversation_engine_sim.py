from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

from src.simulator.user_agent import Persona, Task


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _simulate_response_quality(
    persona: Persona,
    task: Task,
    model_spec: Dict,
    frustration: float,
) -> Dict[str, float]:
    """
    Produces latent quality features for the assistant response.
    """
    quality_bias = float(model_spec["quality_bias"])

    answer_score = _sigmoid(
        1.4
        + quality_bias
        - 1.8 * task.difficulty
        - 0.8 * frustration
        + 0.3 * persona.patience
    )

    format_ok = 1.0
    if task.format_sensitive:
        format_ok = _sigmoid(1.0 + quality_bias - 1.4 * task.difficulty)

    too_long = _sigmoid(-0.3 + 0.5 * persona.verbosity + 0.25 * quality_bias)
    latency_ms = max(
        50.0,
        random.gauss(
            float(model_spec["latency_mean_ms"]),
            float(model_spec["latency_std_ms"]),
        ),
    )

    return {
        "answer_score": _clamp(answer_score),
        "format_ok": _clamp(format_ok),
        "too_long": _clamp(too_long),
        "latency_ms": latency_ms,
    }


def _next_action(
    persona: Persona,
    task: Task,
    response_quality: Dict[str, float],
    frustration: float,
    turn_idx: int,
    max_turns: int,
) -> Tuple[str, float]:
    """
    Returns action in {"resolve", "clarify", "retry", "abandon"} and updated frustration.
    """
    answer_score = response_quality["answer_score"]
    format_ok = response_quality["format_ok"]

    bad_response = 1.0 - (0.75 * answer_score + 0.25 * format_ok)
    updated_frustration = _clamp(frustration + 0.55 * bad_response - 0.20 * answer_score)

    if turn_idx >= max_turns:
        return "abandon", updated_frustration

    p_resolve = _clamp(
        0.55 * answer_score
        + 0.20 * persona.patience
        + 0.15 * format_ok
        - 0.30 * updated_frustration
    )

    p_abandon = _clamp(
        0.10
        + persona.abandon_if_bad_response * bad_response
        + 0.20 * updated_frustration
        - 0.15 * persona.patience
    )

    p_retry = _clamp(
        persona.retry_rate * bad_response
        + 0.10 * updated_frustration
    )

    p_clarify = _clamp(
        persona.clarify_rate * (1.0 - p_resolve) * (0.8 if task.task_type == "multi_turn" else 0.5)
    )

    total = p_resolve + p_abandon + p_retry + p_clarify
    if total <= 0:
        return "resolve", updated_frustration

    p_resolve /= total
    p_abandon /= total
    p_retry /= total
    p_clarify /= total

    r = random.random()
    if r < p_resolve:
        return "resolve", updated_frustration
    if r < p_resolve + p_abandon:
        return "abandon", updated_frustration
    if r < p_resolve + p_abandon + p_retry:
        return "retry", updated_frustration
    return "clarify", updated_frustration


def simulate_conversation(
    conversation_id: str,
    user_id: str,
    persona: Persona,
    task: Task,
    arm: str,
    model_spec: Dict,
    max_turns: int,
) -> List[Dict]:
    """
    Generates turn-level conversation events.
    """
    events: List[Dict] = []
    frustration = 0.0

    current_user_message = task.prompt_template
    for turn in range(1, max_turns + 1):
        response_quality = _simulate_response_quality(
            persona=persona,
            task=task,
            model_spec=model_spec,
            frustration=frustration,
        )

        action, frustration = _next_action(
            persona=persona,
            task=task,
            response_quality=response_quality,
            frustration=frustration,
            turn_idx=turn,
            max_turns=max_turns,
        )

        followup = action in {"clarify", "retry"}
        retry = action == "retry"
        abandon = action == "abandon"
        resolved = action == "resolve"

        event = {
            "conversation_id": conversation_id,
            "user_id": user_id,
            "persona": persona.name,
            "task_id": task.task_id,
            "task_type": task.task_type,
            "task_difficulty": task.difficulty,
            "format_sensitive": task.format_sensitive,
            "turn": turn,
            "arm": arm,
            "model": model_spec["name"],
            "user_message": current_user_message,
            "assistant_response": f"Simulated response for {task.task_id} on turn {turn}.",
            "latency_ms": round(response_quality["latency_ms"], 2),
            "answer_score": round(response_quality["answer_score"], 4),
            "format_ok": int(response_quality["format_ok"] >= 0.5),
            "too_long": int(response_quality["too_long"] >= 0.5),
            "followup": int(followup),
            "retry": int(retry),
            "abandon": int(abandon),
            "resolved": int(resolved),
            "frustration": round(frustration, 4),
        }
        events.append(event)

        if resolved or abandon:
            break

        if retry:
            current_user_message = f"That did not help. Try again for task {task.task_id}."
        else:
            current_user_message = f"Please clarify your previous answer for task {task.task_id}."

    return events