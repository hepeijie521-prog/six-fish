"""LangGraph 工作流定义：抓取新闻、LLM 总结、发送邮件。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from news_agent.config import get_settings
from news_agent.llm import build_llm
from news_agent.models import NewsItem
from news_agent.tools.document_converter import (
    compact_docx_remove_page_breaks,
    convert_docx_to_pdf,
    convert_pdf_to_docx,
    normalize_official_letter_layout,
)
from news_agent.tools.email_sender import send_email_smtp
from news_agent.tools.news_fetcher import enrich_news_content, fetch_rss_items


class NewsState(TypedDict):
    # 用户输入的任务描述，用于让 Router 节点判定意图。
    user_request: str
    # Router 判定得到的意图：新闻流程与文档转换流程。
    intent: Literal[
        "full_run",
        "fetch_only",
        "summarize_only",
        "email_only",
        "fetch_and_email_raw",
        "translate_and_email_raw",
        "convert_word_to_pdf_and_email",
        "convert_pdf_to_word_and_email",
    ]
    # Router 给出的判定原因，便于排查与调试。
    route_reason: str
    target_email: str
    source_file: str
    output_file: str
    news_items: List[NewsItem]
    digest_text: str
    email_sent: bool


EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
FILE_PATTERN = re.compile(r"(?:[\w\-. /]+\.(?:docx|pdf))", re.IGNORECASE)
OFFICIAL_KEYWORDS = ("公函", "告知函", "通知", "居中", "落款", "右下")
COMPACT_KEYWORDS = ("不要分页", "连续排版", "去分页", "不要换页")


def _extract_email_and_file(user_request: str) -> tuple[str, str]:
    """从用户请求中提取目标邮箱和输入文件路径。"""
    email_match = EMAIL_PATTERN.search(user_request)
    file_match = FILE_PATTERN.search(user_request)
    email = email_match.group(0) if email_match else ""
    file_path = file_match.group(0).strip() if file_match else ""
    return email, file_path


def _safe_parse_intent_json(raw_text: str) -> tuple[str, str, str, str]:
    """尽量从模型回复中解析 JSON，并兜底返回 full_run。"""
    text = (raw_text or "").strip()
    if not text:
        return "full_run", "空回复，使用默认完整流程", "", ""

    # 兼容模型返回中夹带解释文字的场景，截取首尾 JSON 片段。
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        text = text[start : end + 1]

    try:
        data = json.loads(text)
        intent = str(data.get("intent", "full_run"))
        reason = str(data.get("reason", ""))
        target_email = str(data.get("target_email", "")).strip()
        source_file = str(data.get("source_file", "")).strip()
    except Exception:
        return "full_run", "JSON 解析失败，使用默认完整流程", "", ""

    allowed = {
        "full_run",
        "fetch_only",
        "summarize_only",
        "email_only",
        "fetch_and_email_raw",
        "translate_and_email_raw",
        "convert_word_to_pdf_and_email",
        "convert_pdf_to_word_and_email",
    }
    if intent not in allowed:
        return "full_run", f"未知意图 {intent}，使用默认完整流程", "", ""
    return intent, reason or "模型已完成意图判定", target_email, source_file


def _route_intent(state: NewsState) -> NewsState:
    """Router 节点：让 LLM 先做意图分类，返回标准 JSON。"""
    user_request = state.get("user_request", "").strip()
    if not user_request:
        state["intent"] = "full_run"
        state["route_reason"] = "未提供用户请求，默认执行完整流程"
        return state

    llm = build_llm(temperature=0)
    prompt = (
        "你是流程路由器。请根据用户请求判断执行意图，仅返回 JSON，不要输出其他文字。\n"
        "可选 intent: full_run, fetch_only, summarize_only, email_only, fetch_and_email_raw, translate_and_email_raw, convert_word_to_pdf_and_email, convert_pdf_to_word_and_email。\n"
        "如果用户提到了目标邮箱或文件路径，请一并返回。\n"
        "返回格式: {\"intent\": \"...\", \"reason\": \"...\", \"target_email\": \"...\", \"source_file\": \"...\"}\n"
        f"用户请求: {user_request}"
    )
    reply = llm.invoke(prompt)
    content = reply.content if hasattr(reply, "content") else str(reply)
    intent, reason, target_email, source_file = _safe_parse_intent_json(content)

    fallback_email, fallback_file = _extract_email_and_file(user_request)
    state["intent"] = intent
    state["route_reason"] = reason
    state["target_email"] = target_email or fallback_email
    state["source_file"] = source_file or fallback_file
    return state


def _convert_document(state: NewsState) -> NewsState:
    # 文档转换节点：根据意图执行 Word/PDF 双向转换，并写回输出路径。
    source_file = (state.get("source_file") or "").strip()
    if not source_file:
        raise ValueError("缺少 source_file，请在请求中提供要转换的文件路径。")

    src = Path(source_file).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"待转换文件不存在: {src}")

    output_dir = src.parent / "converted"
    output_dir.mkdir(parents=True, exist_ok=True)

    if state.get("intent") == "convert_word_to_pdf_and_email":
        req = (state.get("user_request") or "").strip()
        working_src = src

        # 当用户明确提到公函/居中/落款时，先做版式修正再转换。
        if any(k in req for k in OFFICIAL_KEYWORDS):
            normalized_dir = output_dir / "normalized"
            normalized_dir.mkdir(parents=True, exist_ok=True)
            normalized_src = normalized_dir / f"{src.stem}_official.docx"
            normalize_official_letter_layout(str(src), str(normalized_src))
            working_src = normalized_src

        dst = output_dir / f"{src.stem}.pdf"
        state["output_file"] = convert_docx_to_pdf(str(working_src), str(dst))
        if working_src != src:
            state["digest_text"] = (
                f"已启用公函排版修正并完成转换: {state['output_file']}"
            )
        else:
            state["digest_text"] = f"文档已转换完成: {state['output_file']}"
        return state

    if state.get("intent") == "convert_pdf_to_word_and_email":
        dst = output_dir / f"{src.stem}.docx"
        state["output_file"] = convert_pdf_to_docx(str(src), str(dst))

        req = (state.get("user_request") or "").strip()
        if any(k in req for k in COMPACT_KEYWORDS):
            compact_dst = output_dir / f"{src.stem}_compact.docx"
            state["output_file"] = compact_docx_remove_page_breaks(
                state["output_file"], str(compact_dst)
            )
            state["digest_text"] = (
                f"文档已转换并执行连续排版修正: {state['output_file']}"
            )
        else:
            state["digest_text"] = f"文档已转换完成: {state['output_file']}"
        return state

    return state



def _fetch_news(state: NewsState) -> NewsState:
    # 抓取 RSS 条目并补齐正文内容，写回状态。
    settings = get_settings()
    items = fetch_rss_items(settings.rss_feeds, max_items=settings.max_news_items)
    items = enrich_news_content(items)
    state["news_items"] = items
    return state



def _summarize_news(state: NewsState) -> NewsState:
    # 使用 LangChain LLM 客户端生成中文摘要。
    llm = build_llm(temperature=0.2)

    if not state["news_items"]:
        state["digest_text"] = "Today no news was fetched from configured RSS feeds."
        return state

    joined = "\n\n".join(
        [
            f"Title: {item.title}\nSource: {item.source}\nPublished: {item.published}\nURL: {item.link}\nContent: {item.content[:900]}"
            for item in state["news_items"]
        ]
    )

    prompt = (
        "You are a news analyst. Produce a concise daily digest in Chinese. "
        "Output sections: 1) Top Highlights 2) Risk/Opportunity Signals 3) Recommended Actions. "
        f"\n\nRaw News:\n{joined}"
    )
    digest = llm.invoke(prompt)
    state["digest_text"] = digest.content if hasattr(digest, "content") else str(digest)
    return state


def _translate_news_with_raw(state: NewsState) -> NewsState:
    # 将新闻正文翻译为中文，同时附上英文原文片段，供“翻译+原文”邮件场景使用。
    llm = build_llm(temperature=0.1)

    if not state["news_items"]:
        state["digest_text"] = "Today no news was fetched from configured RSS feeds."
        return state

    joined = "\n\n".join(
        [
            f"Title: {item.title}\nSource: {item.source}\nPublished: {item.published}\nURL: {item.link}\nContent: {item.content[:900]}"
            for item in state["news_items"]
        ]
    )

    prompt = (
        "请将以下英文新闻整理为中文邮件正文，要求:\n"
        "1) 每条新闻输出：中文翻译摘要 + 原文片段。\n"
        "2) 保留来源、发布时间、链接。\n"
        "3) 使用清晰的 Markdown 标题与编号。\n"
        "4) 不要省略链接。\n"
        f"\n原始新闻:\n{joined}"
    )
    translated = llm.invoke(prompt)
    state["digest_text"] = (
        translated.content if hasattr(translated, "content") else str(translated)
    )
    return state



def _send_email(state: NewsState) -> NewsState:
    # 当 SMTP 配置齐全时发送邮件，否则仅标记发送失败。
    settings = get_settings()
    target_email = (state.get("target_email") or settings.email_to).strip()
    required = [settings.smtp_host, settings.email_from, target_email]
    if not all(required):
        state["email_sent"] = False
        return state

    # 若选择“抓取后原文直发”，或当前无摘要，则自动拼接原文邮件正文。
    if not state.get("digest_text") and state.get("news_items"):
        raw_text = "\n\n".join(
            [
                "\n".join(
                    [
                        f"标题: {item.title}",
                        f"来源: {item.source}",
                        f"发布时间: {item.published}",
                        f"链接: {item.link}",
                        f"正文摘录: {(item.content or '')[:1200]}",
                    ]
                )
                for item in state["news_items"]
            ]
        )
        state["digest_text"] = raw_text

    send_email_smtp(
        host=settings.smtp_host,
        port=settings.smtp_port,
        username=settings.smtp_username,
        password=settings.smtp_password,
        from_addr=settings.email_from,
        to_addr=target_email,
        subject=settings.email_subject,
        body=state["digest_text"],
        use_tls=settings.smtp_use_tls,
        attachment_path=state.get("output_file") or None,
    )
    state["email_sent"] = True
    return state


def _route_after_fetch(state: NewsState) -> str:
    """抓取后路由：按意图进入结束/原文发信/翻译后发信/总结。"""
    if state.get("intent") == "fetch_only":
        return "end"
    if state.get("intent") == "fetch_and_email_raw":
        return "send_email"
    if state.get("intent") == "translate_and_email_raw":
        return "translate_news"
    return "summarize_news"


def _route_after_convert(state: NewsState) -> str:
    """转换后统一进入发信节点。"""
    return "send_email"


def _route_after_summarize(state: NewsState) -> str:
    """总结后路由：仅总结则结束，否则进入发信。"""
    if state.get("intent") == "summarize_only":
        return "end"
    return "send_email"


def _route_from_intent(state: NewsState) -> str:
    """根据 Router 意图决定起始节点。"""
    intent = state.get("intent", "full_run")
    if intent == "email_only":
        return "send_email"
    if intent in {"convert_word_to_pdf_and_email", "convert_pdf_to_word_and_email"}:
        return "convert_document"
    if intent == "summarize_only":
        return "fetch_news"
    return "fetch_news"



def build_workflow():
    # 使用 StateGraph 编排全局流程；节点内能力由工具函数与 LLM 提供。
    graph = StateGraph(NewsState)
    graph.add_node("route_intent", _route_intent)
    graph.add_node("fetch_news", _fetch_news)
    graph.add_node("summarize_news", _summarize_news)
    graph.add_node("translate_news", _translate_news_with_raw)
    graph.add_node("convert_document", _convert_document)
    graph.add_node("send_email", _send_email)

    graph.add_edge(START, "route_intent")
    graph.add_conditional_edges(
        "route_intent",
        _route_from_intent,
        {
            "fetch_news": "fetch_news",
            "summarize_news": "summarize_news",
            "convert_document": "convert_document",
            "send_email": "send_email",
        },
    )
    graph.add_conditional_edges(
        "fetch_news",
        _route_after_fetch,
        {
            "summarize_news": "summarize_news",
            "translate_news": "translate_news",
            "send_email": "send_email",
            "end": END,
        },
    )
    graph.add_edge("translate_news", "send_email")
    graph.add_conditional_edges(
        "convert_document",
        _route_after_convert,
        {
            "send_email": "send_email",
        },
    )
    graph.add_conditional_edges(
        "summarize_news",
        _route_after_summarize,
        {
            "send_email": "send_email",
            "end": END,
        },
    )
    graph.add_edge("send_email", END)

    return graph.compile()
