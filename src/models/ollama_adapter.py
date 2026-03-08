from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Dict, List

from src.models.base import BaseModelAdapter


class OllamaModelAdapter(BaseModelAdapter):
    def __init__(self, base_url: str = "http://localhost:11434") -> None:
        self.base_url = base_url.rstrip("/")

    def generate(
        self,
        messages: List[Dict[str, str]],
        model_spec: Dict,
    ) -> Dict:
        url = f"{self.base_url}/api/chat"

        payload = {
            "model": model_spec["model_name"],
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": float(model_spec.get("temperature", 0.2)),
                "top_p": float(model_spec.get("top_p", 0.9)),
                "num_predict": int(model_spec.get("max_tokens", 220)),
            },
        }

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(
                req,
                timeout=float(model_spec.get("timeout_s", 120)),
            ) as resp:
                resp_bytes = resp.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama HTTPError {e.code}: {detail}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"Could not reach Ollama at {url}: {e}") from e

        latency_ms = (time.perf_counter() - t0) * 1000.0

        data = json.loads(resp_bytes.decode("utf-8"))
        text = data.get("message", {}).get("content", "").strip()

        prompt_eval_count = data.get("prompt_eval_count")
        eval_count = data.get("eval_count")
        tokens_out = int(eval_count) if isinstance(eval_count, int) else None

        return {
            "text": text,
            "latency_ms": round(latency_ms, 2),
            "tokens_out": tokens_out,
            "raw": {
                "prompt_eval_count": prompt_eval_count,
                "eval_count": eval_count,
                "done_reason": data.get("done_reason"),
            },
        }