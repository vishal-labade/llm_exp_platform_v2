from __future__ import annotations

from typing import Dict, List


def aggregate_conversation(events: List[Dict]) -> Dict:
    if not events:
        raise ValueError("Cannot aggregate empty event list.")

    first = events[0]
    turns = len(events)
    resolution = max(e["resolved"] for e in events)
    abandon = max(e["abandon"] for e in events)
    retry_count = sum(e["retry"] for e in events)
    followup_count = sum(e["followup"] for e in events)
    format_error = int(any(e["format_ok"] == 0 for e in events))
    avg_latency_ms = sum(e["latency_ms"] for e in events) / turns
    avg_answer_score = sum(e["answer_score"] for e in events) / turns

    return {
        "conversation_id": first["conversation_id"],
        "user_id": first["user_id"],
        "persona": first["persona"],
        "task_id": first["task_id"],
        "task_type": first["task_type"],
        "task_difficulty": first["task_difficulty"],
        "arm": first["arm"],
        "model": first["model"],
        "turns": turns,
        "resolution": resolution,
        "abandon": abandon,
        "retry_count": retry_count,
        "followup_count": followup_count,
        "format_error": format_error,
        "avg_latency_ms": round(avg_latency_ms, 2),
        "avg_answer_score": round(avg_answer_score, 4),
    }