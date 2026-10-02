"""Thin client for a local Ollama server (https://ollama.com)."""
from __future__ import annotations

import json
from typing import Iterator

import httpx

from . import config


def chat_stream(messages: list[dict], temperature: float = config.LLM_TEMPERATURE,
                fmt: str | None = None, max_tokens: int | None = None) -> Iterator[str]:
    """Stream a chat completion. `fmt="json"` constrains output to valid JSON."""
    options = {"temperature": temperature, "num_ctx": config.LLM_NUM_CTX}
    if max_tokens:
        options["num_predict"] = max_tokens
    payload = {
        "model": config.LLM_MODEL,
        "messages": messages,
        "stream": True,
        "keep_alive": config.LLM_KEEP_ALIVE,
        "options": options,
    }
    if fmt:
        payload["format"] = fmt
    with httpx.stream("POST", f"{config.OLLAMA_URL}/api/chat", json=payload, timeout=300) as r:
        if r.status_code != 200:
            r.read()
            raise RuntimeError(f"Ollama error {r.status_code}: {r.text}")
        for line in r.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            if piece := data.get("message", {}).get("content"):
                yield piece
            if data.get("done"):
                break


def chat(messages: list[dict], temperature: float = config.LLM_TEMPERATURE,
         fmt: str | None = None, max_tokens: int | None = None) -> str:
    return "".join(chat_stream(messages, temperature, fmt, max_tokens))


def health() -> dict:
    try:
        r = httpx.get(f"{config.OLLAMA_URL}/api/tags", timeout=3)
        models = [m["name"] for m in r.json().get("models", [])]
        ok = any(m == config.LLM_MODEL or m.startswith(config.LLM_MODEL + ":") for m in models)
        return {"ollama": True, "model": config.LLM_MODEL, "model_available": ok, "installed": models}
    except Exception as e:
        return {"ollama": False, "model": config.LLM_MODEL, "model_available": False, "error": str(e)}
