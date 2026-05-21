from __future__ import annotations
"""工具与数据路由层。

本文件只负责“意图识别 + 参数标准化 + 结果回写”，
不直接执行业务查询（天气/时间/TG-RAG 查询由上层调用）。
"""

import json
import re

from scripts.terminal_tools import extract_city_from_text
from scripts.chat_llm import call_llm
from src.model_routing import ModelRouter, ModuleType

TOOL_ROUTER_PROMPT = (
    "你是工具路由器。"
    "请只做意图识别并输出 JSON，不要解释。"
    "仅支持 weather/time/none 三种 intent。"
    ""
    "输出格式必须是单个 JSON 对象："
    '{"intent":"weather|time|none","target":"城市名或时区或空","reason":"不超过20字"}'
)

TOOL_TARGET_NORMALIZE_PROMPT = (
    "你是查询参数标准化器。"
    "目标：把用户原始目标标准化为可查询参数。"
    "天气查询输出中国城市标准写法（如 上海市闵行区、北京市）。"
    "时间查询优先输出 IANA 时区（如 Asia/Shanghai）；若用户明确是城市也可输出城市。"
    "只输出最终参数文本，不要任何解释，不要加引号。"
)

TOOL_RESULT_REWRITE_PROMPT = (
    "你是结果回写器。"
    "将工具原始结果转为用户可读回复：结论先行，最多3行。"
    "不编造工具结果里不存在的数据。"
)

TOOL_TARGET_REPAIR_PROMPT = (
    "你是查询参数纠错器。"
    "当城市名或时区疑似口语、省略、错字时，输出一个最可能可查询参数。"
    "只输出参数文本，不要解释，不要加引号。"
)

TG_RAG_ROUTER_PROMPT = (
    "你是 TG-RAG 路由器。"
    "请基于语义做意图识别与实体抽取，只输出 JSON，不要解释。"
    "判断是否需要调用 TG-RAG 数据工具（行情/合约/交易日/K线/价格查询），"
    "不要依赖关键词机械匹配。"
    "只有当用户明确要查交易数据、行情数值、走势分析、技术指标分析(MACD/均线/BOLL)时，intent 才能是 tgrag。"
    "如果是评价/争论/辱骂/概念讨论/闲聊，即使出现'期货/合约'也必须返回 none。"
    ""
    "输出格式必须是单个 JSON 对象："
    '{"intent":"tgrag|none","query_type":"price|trend|technical|coverage|other","commodity":"可空","contract":"如 jd2601 或空","trade_date":"YYYY-MM-DD 或空","reason":"不超过20字"}'
)


def _extract_json_object(raw: str) -> dict | None:
    # 兼容模型输出前后夹杂文本的场景，尽量从中抽取 JSON 主体。
    text = (raw or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except Exception:
        return None


def semantic_detect_builtin_intent(
    router: ModelRouter,
    user_input: str,
    timeout_seconds: int,
) -> tuple[str, str | None] | None:
    # 识别是否应命中内置工具：weather / time。
    try:
        raw = call_llm(
            router,
            ModuleType.SEMANTIC_UNDERSTANDING,
            [
                {"role": "system", "content": TOOL_ROUTER_PROMPT},
                {"role": "user", "content": user_input},
            ],
            timeout_seconds=timeout_seconds,
            override_temperature=0.0,
        )
        obj = _extract_json_object(raw)
        if not obj:
            return None

        intent = str(obj.get("intent", "")).strip().lower()
        if intent not in {"weather", "time", "none"}:
            return None
        if intent == "none":
            return None

        target_raw = obj.get("target")
        target = str(target_raw).strip() if isinstance(target_raw, str) else ""
        if not target:
            target = extract_city_from_text(user_input) or ""

        return (intent, target or None)
    except Exception:
        return None


def normalize_tool_target_with_llm(
    router: ModelRouter,
    kind: str,
    raw_target: str | None,
    user_input: str,
    timeout_seconds: int,
) -> str | None:
    # 将口语目标标准化为稳定可查询参数（城市名 / IANA 时区）。
    if not raw_target:
        return None
    try:
        content = (
            f"kind={kind}\n"
            f"user_input={user_input}\n"
            f"raw_target={raw_target}\n"
            "请输出一个可查询参数。"
        )
        normalized = call_llm(
            router,
            ModuleType.SEMANTIC_UNDERSTANDING,
            [
                {"role": "system", "content": TOOL_TARGET_NORMALIZE_PROMPT},
                {"role": "user", "content": content},
            ],
            timeout_seconds=timeout_seconds,
            override_temperature=0.0,
        ).strip()
        normalized = normalized.strip().strip('"').strip("'")
        if not normalized or len(normalized) > 48:
            return raw_target
        return normalized
    except Exception:
        return raw_target


def rewrite_tool_result_with_llm(
    router: ModelRouter,
    kind: str,
    user_input: str,
    raw_result: str,
    timeout_seconds: int,
) -> str:
    # 把工具原始返回改写成“结论先行”的终端短答。
    try:
        rewritten = call_llm(
            router,
            ModuleType.GENERAL_CHAT,
            [
                {"role": "system", "content": TOOL_RESULT_REWRITE_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"query_type={kind}\n"
                        f"user_input={user_input}\n"
                        f"tool_result=\n{raw_result}"
                    ),
                },
            ],
            timeout_seconds=timeout_seconds,
            override_temperature=0.2,
        ).strip()
        if rewritten:
            return rewritten
    except Exception:
        pass
    return raw_result


def repair_tool_target_with_llm(
    router: ModelRouter,
    kind: str,
    failed_target: str | None,
    user_input: str,
    timeout_seconds: int,
) -> str | None:
    # 首次查询失败后，尝试做一次参数纠错重试。
    if not failed_target:
        return None
    try:
        repaired = call_llm(
            router,
            ModuleType.SEMANTIC_UNDERSTANDING,
            [
                {"role": "system", "content": TOOL_TARGET_REPAIR_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"kind={kind}\n"
                        f"user_input={user_input}\n"
                        f"failed_target={failed_target}\n"
                        "请给一个最可能可查询参数。"
                    ),
                },
            ],
            timeout_seconds=timeout_seconds,
            override_temperature=0.0,
        ).strip()
        repaired = repaired.strip().strip('"').strip("'")
        if repaired and repaired != failed_target and len(repaired) <= 48:
            return repaired
    except Exception:
        pass
    return None


def semantic_detect_tgrag_intent(
    router: ModelRouter,
    user_input: str,
    timeout_seconds: int,
) -> dict | None:
    # TG-RAG 专用语义路由：返回 query_type 与关键实体，供上层决定是否走图谱问答。
    try:
        raw = call_llm(
            router,
            ModuleType.SEMANTIC_UNDERSTANDING,
            [
                {"role": "system", "content": TG_RAG_ROUTER_PROMPT},
                {"role": "user", "content": user_input},
            ],
            timeout_seconds=timeout_seconds,
            override_temperature=0.0,
        )
        obj = _extract_json_object(raw)
        if not obj:
            return None

        intent = str(obj.get("intent", "")).strip().lower()
        if intent != "tgrag":
            return None

        query_type = str(obj.get("query_type", "other")).strip().lower()
        if query_type not in {"price", "trend", "technical", "coverage", "other"}:
            query_type = "other"

        def _clean(v: object, max_len: int = 40) -> str:
            if not isinstance(v, str):
                return ""
            text = v.strip().strip('"').strip("'")
            if not text:
                return ""
            return text[:max_len]

        return {
            "intent": "tgrag",
            "query_type": query_type,
            "commodity": _clean(obj.get("commodity")),
            "contract": _clean(obj.get("contract")).lower(),
            "trade_date": _clean(obj.get("trade_date")),
            "reason": _clean(obj.get("reason"), max_len=20),
        }
    except Exception:
        return None
