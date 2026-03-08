from __future__ import annotations

import json
import math
import random
import re
from typing import Any, Dict, List, Tuple

from src.models.base import BaseModelAdapter
from src.simulator.user_agent import Persona, Task


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _safe_lower(text: str) -> str:
    return (text or "").strip().lower()


def _contains_json_like_text(text: str) -> bool:
    return ("{" in text and "}" in text) or ("[" in text and "]" in text)


def _extract_json_candidate(text: str) -> str | None:
    if not text:
        return None

    start_obj = text.find("{")
    end_obj = text.rfind("}")
    if start_obj != -1 and end_obj != -1 and end_obj > start_obj:
        return text[start_obj : end_obj + 1]

    start_arr = text.find("[")
    end_arr = text.rfind("]")
    if start_arr != -1 and end_arr != -1 and end_arr > start_arr:
        return text[start_arr : end_arr + 1]

    return None


def _validate_json_task_output(text: str) -> Tuple[float, Dict[str, Any]]:
    meta: Dict[str, Any] = {
        "json_like": 0,
        "json_valid": 0,
        "json_required_fields_present": 0,
    }

    if not text:
        return 0.0, meta

    candidate = _extract_json_candidate(text)
    if candidate is None:
        return 0.0, meta

    meta["json_like"] = 1

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return 0.25, meta

    meta["json_valid"] = 1

    if isinstance(parsed, dict):
        required = {"name", "age", "city"}
        if required.issubset(set(parsed.keys())):
            meta["json_required_fields_present"] = 1
            return 1.0, meta
        return 0.65, meta

    return 0.50, meta


def _detect_truncation(
    response_text: str,
    tokens_out: int | None,
    model_spec: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:
    meta: Dict[str, Any] = {
        "near_token_cap": 0,
        "unfinished_ending": 0,
        "dangling_structure": 0,
    }

    text = (response_text or "").rstrip()
    if not text:
        return 0.0, meta

    max_tokens = int(model_spec.get("max_tokens", 0) or 0)

    if tokens_out is not None and max_tokens > 0 and tokens_out >= max_tokens - 2:
        meta["near_token_cap"] = 1

    unfinished_endings = (
        text.endswith(":")
        or text.endswith(",")
        or text.endswith("-")
        or text.endswith("(")
        or text.endswith("[")
        or text.endswith("{")
        or text.endswith("```")
    )
    if unfinished_endings:
        meta["unfinished_ending"] = 1

    if text.count("```") % 2 == 1:
        meta["dangling_structure"] = 1
    elif text.count("{") != text.count("}"):
        meta["dangling_structure"] = 1
    elif text.count("[") != text.count("]"):
        meta["dangling_structure"] = 1

    score = (
        0.55 * meta["near_token_cap"]
        + 0.25 * meta["unfinished_ending"]
        + 0.20 * meta["dangling_structure"]
    )
    return _clamp(score), meta


def _task_relevance_score(task: Task, text: str) -> Tuple[float, Dict[str, Any]]:
    lower = _safe_lower(text)
    meta: Dict[str, Any] = {}

    if not lower:
        meta["relevance_hits"] = 0
        return 0.0, meta

    hits = 0
    possible = 2

    if task.task_id == "sql_generation":
        hits += int("select" in lower)
        hits += int(
            "group by" in lower
            or "sum(" in lower
            or "revenue" in lower
            or "country" in lower
        )

    elif task.task_id == "python_debugging":
        hits += int(
            "keyerror" in lower
            or "column" in lower
            or "columns" in lower
        )
        hits += int(
            "groupby" in lower
            or "reset_index" in lower
            or "rename" in lower
            or "print(df.columns)" in lower
        )

    elif task.task_id == "json_schema_task":
        hits += int(_contains_json_like_text(text))
        hits += int("name" in lower and "age" in lower and "city" in lower)

    elif task.task_id == "product_tradeoff":
        hits += int(
            "tradeoff" in lower
            or "pros" in lower
            or "cons" in lower
            or "benefit" in lower
            or "drawback" in lower
        )
        hits += int(
            "strategy" in lower
            or "option" in lower
            or "risk" in lower
            or "recommend" in lower
        )

    else:
        hits += int(len(text.split()) >= 12)
        hits += int(len(text) >= 60)

    meta["relevance_hits"] = hits
    meta["relevance_possible"] = possible
    return _clamp(hits / possible), meta


def _count_sentences(text: str) -> int:
    if not text.strip():
        return 0
    parts = re.split(r"[.!?]+(?:\s+|$)", text.strip())
    return len([p for p in parts if p.strip()])


def _count_bullets(text: str) -> int:
    count = 0
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("- ", "* ", "• ")):
            count += 1
    return count


def _verbosity_profile(
    response_text: str,
    persona: Persona,
    task: Task,
    tokens_out: int | None,
) -> Tuple[float, float, float, Dict[str, Any]]:
    """
    Returns:
      verbosity_score: higher is better
      too_long: binary-ish flag in [0,1]
      verbosity_risk: higher means bloated / overly verbose
      metadata
    """
    text = response_text or ""
    words = len(text.split())
    sentences = _count_sentences(text)
    bullets = _count_bullets(text)

    meta: Dict[str, Any] = {
        "word_count": words,
        "sentence_count": sentences,
        "bullet_count": bullets,
    }

    if words == 0:
        return 0.0, 0.0, 0.0, meta

    # Base verbosity quality
    if words < 8:
        verbosity_score = 0.35
    elif words < 20:
        verbosity_score = 0.70
    elif words <= 180:
        verbosity_score = 1.00
    elif words <= 260:
        verbosity_score = 0.82
    elif words <= 360:
        verbosity_score = 0.62
    else:
        verbosity_score = 0.35

    # Slight persona adjustment
    verbosity_score = _clamp(
        verbosity_score + 0.08 * (float(persona.verbosity) - 0.5)
    )

    too_long = 1.0 if words > 260 else 0.0

    verbosity_risk = 0.0

    # Long outputs that are not format-sensitive can still be okay,
    # but multi-turn tasks should not sprawl too much.
    if words > 220:
        verbosity_risk += 0.20
    if words > 300:
        verbosity_risk += 0.20
    if words > 380:
        verbosity_risk += 0.25

    # Too many sentences often means rambling.
    if sentences > 8:
        verbosity_risk += 0.15
    if sentences > 12:
        verbosity_risk += 0.15

    # Excess bullets can indicate list spam unless task benefits from it.
    if bullets > 6:
        verbosity_risk += 0.10
    if bullets > 10:
        verbosity_risk += 0.10

    # For format-sensitive tasks, longer output is penalized more.
    if task.format_sensitive and words > 120:
        verbosity_risk += 0.20

    # If tokens_out is known and very high, reflect that too.
    if tokens_out is not None and tokens_out > 280:
        verbosity_risk += 0.10
    if tokens_out is not None and tokens_out > 340:
        verbosity_risk += 0.10

    verbosity_risk = _clamp(verbosity_risk)
    return verbosity_score, too_long, verbosity_risk, meta


def _uncertainty_penalty(response_text: str) -> Tuple[float, Dict[str, Any]]:
    lower = _safe_lower(response_text)
    markers = [
        "i'm not sure",
        "i am not sure",
        "maybe",
        "possibly",
        "might be",
        "cannot determine",
        "not certain",
        "unclear",
    ]
    found = [m for m in markers if m in lower]
    penalty = 0.10 if found else 0.0
    return penalty, {"uncertainty_markers": found}


def _evaluate_real_response(
    response_text: str,
    persona: Persona,
    task: Task,
    frustration: float,
    tokens_out: int | None,
    model_spec: Dict[str, Any],
) -> Dict[str, float]:
    text = (response_text or "").strip()
    non_empty = 1.0 if text else 0.0

    relevance_score, relevance_meta = _task_relevance_score(task, text)
    verbosity_score, too_long, verbosity_risk, verbosity_meta = _verbosity_profile(
        response_text=text,
        persona=persona,
        task=task,
        tokens_out=tokens_out,
    )
    truncation_risk, trunc_meta = _detect_truncation(
        response_text=text,
        tokens_out=tokens_out,
        model_spec=model_spec,
    )
    uncertainty_penalty, uncertainty_meta = _uncertainty_penalty(text)

    format_ok = 1.0
    json_meta: Dict[str, Any] = {
        "json_like": 0,
        "json_valid": 0,
        "json_required_fields_present": 0,
    }

    if task.format_sensitive:
        format_ok, json_meta = _validate_json_task_output(text)

    answer_score = (
        0.25 * non_empty
        + 0.38 * relevance_score
        + 0.16 * verbosity_score
        + 0.15 * format_ok
        - 0.22 * truncation_risk
        - 0.16 * verbosity_risk
        - uncertainty_penalty
        - 0.08 * frustration
        + 0.03 * persona.patience
    )
    answer_score = _clamp(answer_score)

    return {
        "answer_score": round(answer_score, 4),
        "format_ok": round(format_ok, 4),
        "too_long": round(too_long, 4),
        "truncation_risk": round(truncation_risk, 4),
        "verbosity_risk": round(verbosity_risk, 4),
        "debug_non_empty": round(non_empty, 4),
        "debug_relevance_score": round(relevance_score, 4),
        "debug_verbosity_score": round(verbosity_score, 4),
        "debug_uncertainty_penalty": round(uncertainty_penalty, 4),
        "debug_relevance_hits": relevance_meta.get("relevance_hits", 0),
        "debug_word_count": verbosity_meta.get("word_count", 0),
        "debug_sentence_count": verbosity_meta.get("sentence_count", 0),
        "debug_bullet_count": verbosity_meta.get("bullet_count", 0),
        "debug_json_like": json_meta.get("json_like", 0),
        "debug_json_valid": json_meta.get("json_valid", 0),
        "debug_json_required_fields_present": json_meta.get(
            "json_required_fields_present", 0
        ),
        "debug_near_token_cap": trunc_meta.get("near_token_cap", 0),
        "debug_unfinished_ending": trunc_meta.get("unfinished_ending", 0),
        "debug_dangling_structure": trunc_meta.get("dangling_structure", 0),
        "debug_uncertainty_markers_count": len(
            uncertainty_meta.get("uncertainty_markers", [])
        ),
    }


def _simulate_response_quality(
    persona: Persona,
    task: Task,
    model_spec: Dict[str, Any],
    frustration: float,
) -> Dict[str, float]:
    quality_bias = float(model_spec.get("quality_bias", 0.0))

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

    return {
        "answer_score": _clamp(answer_score),
        "format_ok": _clamp(format_ok),
        "too_long": _clamp(too_long),
        "truncation_risk": 0.0,
        "verbosity_risk": 0.0,
        "debug_non_empty": 1.0,
        "debug_relevance_score": round(_clamp(answer_score), 4),
        "debug_verbosity_score": round(1.0 - float(too_long), 4),
        "debug_uncertainty_penalty": 0.0,
        "debug_relevance_hits": 0,
        "debug_word_count": 0,
        "debug_sentence_count": 0,
        "debug_bullet_count": 0,
        "debug_json_like": 0,
        "debug_json_valid": 0,
        "debug_json_required_fields_present": 0,
        "debug_near_token_cap": 0,
        "debug_unfinished_ending": 0,
        "debug_dangling_structure": 0,
        "debug_uncertainty_markers_count": 0,
    }


def _next_action(
    persona: Persona,
    task: Task,
    response_quality: Dict[str, float],
    frustration: float,
    turn_idx: int,
    max_turns: int,
) -> Tuple[str, float]:
    answer_score = float(response_quality["answer_score"])
    format_ok = float(response_quality["format_ok"])
    truncation_risk = float(response_quality.get("truncation_risk", 0.0))
    verbosity_risk = float(response_quality.get("verbosity_risk", 0.0))

    bad_response = 1.0 - (
        0.58 * answer_score
        + 0.18 * format_ok
        + 0.12 * (1.0 - truncation_risk)
        + 0.12 * (1.0 - verbosity_risk)
    )

    updated_frustration = _clamp(
        frustration
        + 0.52 * bad_response
        + 0.10 * truncation_risk
        + 0.08 * verbosity_risk
        - 0.20 * answer_score
    )

    if turn_idx >= max_turns:
        return "abandon", updated_frustration

    p_resolve = _clamp(
        0.50 * answer_score
        + 0.18 * persona.patience
        + 0.14 * format_ok
        - 0.26 * updated_frustration
        - 0.07 * truncation_risk
        - 0.06 * verbosity_risk
    )

    p_abandon = _clamp(
        0.08
        + persona.abandon_if_bad_response * bad_response
        + 0.20 * updated_frustration
        + 0.08 * truncation_risk
        + 0.08 * verbosity_risk
        - 0.14 * persona.patience
    )

    p_retry = _clamp(
        persona.retry_rate * bad_response
        + 0.10 * updated_frustration
        + 0.08 * truncation_risk
        + 0.06 * verbosity_risk
    )

    p_clarify = _clamp(
        persona.clarify_rate
        * (1.0 - p_resolve)
        * (0.8 if task.task_type == "multi_turn" else 0.5)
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
    model_spec: Dict[str, Any],
    model_adapter: BaseModelAdapter,
    max_turns: int,
) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    frustration = 0.0

    current_user_message = task.prompt_template
    messages: List[Dict[str, str]] = []

    system_prompt = str(model_spec.get("system_prompt", "")).strip()
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    for turn in range(1, max_turns + 1):
        messages.append({"role": "user", "content": current_user_message})

        model_result = model_adapter.generate(
            messages=messages,
            model_spec=model_spec,
        )

        response_text = str(model_result.get("text", "")).strip()
        latency_ms = float(model_result.get("latency_ms", 0.0))
        tokens_out = model_result.get("tokens_out")

        adapter_name = str(model_spec.get("adapter", "simulated")).lower()
        if adapter_name == "simulated":
            response_quality = _simulate_response_quality(
                persona=persona,
                task=task,
                model_spec=model_spec,
                frustration=frustration,
            )
        else:
            response_quality = _evaluate_real_response(
                response_text=response_text,
                persona=persona,
                task=task,
                frustration=frustration,
                tokens_out=tokens_out,
                model_spec=model_spec,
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

        event: Dict[str, Any] = {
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
            "adapter": adapter_name,
            "backend_model_name": model_spec.get("model_name"),
            "user_message": current_user_message,
            "assistant_response": response_text,
            "latency_ms": round(latency_ms, 2),
            "tokens_out": tokens_out,
            "answer_score": round(float(response_quality["answer_score"]), 4),
            "format_ok": int(float(response_quality["format_ok"]) >= 0.5),
            "too_long": int(float(response_quality["too_long"]) >= 0.5),
            "truncation_risk": round(float(response_quality.get("truncation_risk", 0.0)), 4),
            "verbosity_risk": round(float(response_quality.get("verbosity_risk", 0.0)), 4),
            "followup": int(followup),
            "retry": int(retry),
            "abandon": int(abandon),
            "resolved": int(resolved),
            "frustration": round(frustration, 4),
            "debug_non_empty": response_quality.get("debug_non_empty"),
            "debug_relevance_score": response_quality.get("debug_relevance_score"),
            "debug_verbosity_score": response_quality.get("debug_verbosity_score"),
            "debug_uncertainty_penalty": response_quality.get("debug_uncertainty_penalty"),
            "debug_relevance_hits": response_quality.get("debug_relevance_hits"),
            "debug_word_count": response_quality.get("debug_word_count"),
            "debug_sentence_count": response_quality.get("debug_sentence_count"),
            "debug_bullet_count": response_quality.get("debug_bullet_count"),
            "debug_json_like": response_quality.get("debug_json_like"),
            "debug_json_valid": response_quality.get("debug_json_valid"),
            "debug_json_required_fields_present": response_quality.get(
                "debug_json_required_fields_present"
            ),
            "debug_near_token_cap": response_quality.get("debug_near_token_cap"),
            "debug_unfinished_ending": response_quality.get("debug_unfinished_ending"),
            "debug_dangling_structure": response_quality.get("debug_dangling_structure"),
            "debug_uncertainty_markers_count": response_quality.get(
                "debug_uncertainty_markers_count"
            ),
        }
        events.append(event)

        messages.append({"role": "assistant", "content": response_text})

        if resolved or abandon:
            break

        if retry:
            current_user_message = (
                f"That did not help. Try again for task {task.task_id}. "
                f"Be more precise and complete."
            )
        else:
            current_user_message = (
                f"Please clarify your previous answer for task {task.task_id}. "
                f"Keep the important details."
            )

    return events