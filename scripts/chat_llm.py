from __future__ import annotations

import os

from src.langchain_runtime import invoke_chat_messages
from src.model_routing import ModelRouter, ModuleType


def call_llm(
    router: ModelRouter,
    mode: ModuleType,
    messages: list[dict[str, str]],
    timeout_seconds: int,
    override_temperature: float | None = None,
) -> str:
    cfg = router.pick(mode)
    temperature = override_temperature if override_temperature is not None else cfg.temperature

    return invoke_chat_messages(
        model=cfg.name,
        messages=messages,
        timeout_seconds=timeout_seconds,
        temperature=temperature,
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        api_key=os.getenv("DEEPSEEK_API_KEY"),
    )
