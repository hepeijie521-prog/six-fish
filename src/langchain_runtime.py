from __future__ import annotations

"""LangChain 运行时适配层。

目标：
1) 让上层继续使用项目既有的 messages 结构（role/content）；
2) 在底层统一切换到 LangGraph 状态图编排 + LangChain ChatOpenAI 节点调用；
3) 对模型返回进行内容提取与归一化，保证上层稳定拿到字符串。

输入消息约定：
- messages: list[dict[str, str]]
- 每条消息至少包含 role 与 content
- role 支持 system/assistant/user（未知角色默认按 user 处理）

导出函数：
- invoke_chat_messages(...) -> str
    统一处理密钥、base_url、超时、温度和消息转换。
    默认通过 LangGraph 节点执行，返回最终文本。
"""

import os
from typing import TypedDict
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.messages import BaseMessage
from langchain_core.messages import HumanMessage
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI

try:
    from langgraph.graph import END
    from langgraph.graph import START
    from langgraph.graph import StateGraph
except Exception:  # pragma: no cover - 兼容未安装 langgraph 的环境
    END = None
    START = None
    StateGraph = None


class ChatGraphState(TypedDict, total=False):
    model: str
    messages: list[dict[str, str]]
    timeout_seconds: int
    temperature: float | None
    base_url: str
    api_key: str
    response: str


def _to_langchain_messages(messages: list[dict[str, str]]) -> list[BaseMessage]:
    """将项目通用消息格式转换为 LangChain 消息对象。

    说明：
    - system -> SystemMessage
    - assistant -> AIMessage
    - 其他角色统一作为 HumanMessage
    """
    output: list[BaseMessage] = []
    for msg in messages:
        role = str(msg.get("role") or "").strip().lower()
        content = str(msg.get("content") or "")
        if role == "system":
            output.append(SystemMessage(content=content))
        elif role == "assistant":
            output.append(AIMessage(content=content))
        else:
            output.append(HumanMessage(content=content))
    return output


def _extract_content(value: Any) -> str:
    """从 LangChain 返回对象中提取纯文本。

    兼容返回形态：
    - 直接字符串
    - 带 content 属性的消息对象
    - content 为多段列表（字符串或 {'text': ...} 字典）
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value

    content = getattr(value, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
                continue
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    chunks.append(text)
        return "".join(chunks)
    return str(content)


def _invoke_chatopenai_direct(
    model: str,
    messages: list[dict[str, str]],
    timeout_seconds: int,
    temperature: float | None,
    base_url: str,
    api_key: str,
) -> str:
    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        timeout=timeout_seconds,
        temperature=temperature,
    )
    lc_messages = _to_langchain_messages(messages)
    response = llm.invoke(lc_messages)
    return _extract_content(response).strip()


def _build_chat_graph():
    if StateGraph is None or START is None or END is None:
        return None

    def _call_chat_model(state: ChatGraphState) -> ChatGraphState:
        response = _invoke_chatopenai_direct(
            model=state["model"],
            messages=state["messages"],
            timeout_seconds=state["timeout_seconds"],
            temperature=state.get("temperature"),
            base_url=state["base_url"],
            api_key=state["api_key"],
        )
        return {"response": response}

    graph = StateGraph(ChatGraphState)
    graph.add_node("call_chat_model", _call_chat_model)
    graph.add_edge(START, "call_chat_model")
    graph.add_edge("call_chat_model", END)
    return graph.compile()


_CHAT_GRAPH = _build_chat_graph()


def invoke_chat_messages(
    model: str,
    messages: list[dict[str, str]],
    timeout_seconds: int,
    temperature: float | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> str:
    """统一执行一次 LangChain 聊天调用并返回文本。

    参数：
    - model: 目标模型名
    - messages: 项目标准消息数组
    - timeout_seconds: 调用超时（秒）
    - temperature: 可选温度覆盖
    - base_url/api_key: 可显式传入；为空时回落到环境变量

    环境变量回落：
    - DEEPSEEK_API_KEY（必需）
    - DEEPSEEK_BASE_URL（可选，默认 https://api.deepseek.com）
    """
    resolved_api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
    if not resolved_api_key:
        raise ValueError("Missing DEEPSEEK_API_KEY in environment")

    resolved_base_url = base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

    if _CHAT_GRAPH is None:
        return _invoke_chatopenai_direct(
            model=model,
            messages=messages,
            timeout_seconds=timeout_seconds,
            temperature=temperature,
            base_url=resolved_base_url,
            api_key=resolved_api_key,
        )

    result = _CHAT_GRAPH.invoke(
        {
            "model": model,
            "messages": messages,
            "timeout_seconds": timeout_seconds,
            "temperature": temperature,
            "base_url": resolved_base_url,
            "api_key": resolved_api_key,
        }
    )
    return str(result.get("response") or "").strip()
