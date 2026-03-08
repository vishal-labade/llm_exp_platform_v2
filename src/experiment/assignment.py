from __future__ import annotations

import hashlib


def assign_arm(user_id: str, conversation_index: int) -> str:
    """
    Stable 50/50 assignment at the conversation level.
    """
    key = f"{user_id}|{conversation_index}"
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 2
    return "control" if bucket == 0 else "treatment"