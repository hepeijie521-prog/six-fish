"""LLM 客户端构建模块：统一创建 DeepSeek 对应的聊天模型实例。"""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from news_agent.config import get_settings



def build_llm(temperature: float = 0.2) -> ChatOpenAI:
    """根据环境变量配置创建 ChatOpenAI 客户端。"""
    settings = get_settings()
    if not settings.deepseek_api_key:
        raise ValueError("缺少 DEEPSEEK_API_KEY，请先在 .env 中配置。")

    return ChatOpenAI(
        api_key=settings.deepseek_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=temperature,
    )
