from __future__ import annotations
"""模型路由核心。

按业务模块将请求分配到不同模型与温度，
用于稳定控制语义识别、普通对话、分析推理的响应风格。
"""

import os
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional

from dotenv import load_dotenv
from openai import OpenAI

from src.langchain_runtime import invoke_chat_messages


class ModuleType(str, Enum):
    # 统一的业务模块枚举，供上层调用时显式选择能力路径。
    SEMANTIC_UNDERSTANDING = "semantic_understanding"
    GENERAL_CHAT = "general_chat"
    DATA_ANALYSIS = "data_analysis"
    REASONING = "reasoning"


@dataclass(frozen=True)
class ModelConfig:
    name: str
    temperature: Optional[float] = None


class ModelRouter:
    """Route different business modules to different DeepSeek models."""

    def __init__(self) -> None:
        load_dotenv()

        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("Missing DEEPSEEK_API_KEY in environment")

        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        self.client = OpenAI(api_key=api_key, base_url=base_url)

        chat_model = os.getenv("DEEPSEEK_CHAT_MODEL", "deepseek-chat")
        reasoning_model = os.getenv("DEEPSEEK_REASONING_MODEL", "deepseek-reasoner")
        chat_temperature = float(os.getenv("DEEPSEEK_CHAT_TEMPERATURE", "0.3"))
        semantic_temperature = float(os.getenv("DEEPSEEK_SEMANTIC_TEMPERATURE", "0.2"))
        reasoning_temperature = float(os.getenv("DEEPSEEK_REASONING_TEMPERATURE", "0.1"))

        self.route_map: Dict[ModuleType, ModelConfig] = {
            # 语义与闲聊默认走 chat 模型；分析与推理走 reasoner 模型。
            ModuleType.SEMANTIC_UNDERSTANDING: ModelConfig(name=chat_model, temperature=semantic_temperature),
            ModuleType.GENERAL_CHAT: ModelConfig(name=chat_model, temperature=chat_temperature),
            ModuleType.DATA_ANALYSIS: ModelConfig(name=reasoning_model, temperature=reasoning_temperature),
            ModuleType.REASONING: ModelConfig(name=reasoning_model, temperature=reasoning_temperature),
        }

    def pick(self, module: ModuleType) -> ModelConfig:
        return self.route_map[module]

    def ask(
        self,
        module: ModuleType,
        prompt: str,
        timeout_seconds: int = 30,
        system_prompt: Optional[str] = None,
    ) -> str:
        # 轻量封装：上层仅关心模块与 prompt，不关心底层模型细节。
        cfg = self.pick(module)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        return invoke_chat_messages(
            model=cfg.name,
            messages=messages,
            timeout_seconds=timeout_seconds,
            temperature=cfg.temperature,
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            api_key=os.getenv("DEEPSEEK_API_KEY"),
        )
