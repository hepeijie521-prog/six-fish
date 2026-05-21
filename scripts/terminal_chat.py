#!/home/ubuntu/.venv/bin/python
from __future__ import annotations
"""终端智能体主入口。

职责：
1) 解析命令行交互与内置命令；
2) 在普通对话、内置工具、TG-RAG 之间做路由；
3) 管理对话记忆分段与摘要滚动；
4) 统一输出风格与身份护栏。
"""

import hashlib
import json
import os
import re
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_routing import ModelRouter, ModuleType
from scripts.chat_llm import call_llm
from scripts.memory_relay import ConversationMemoryRelay, summarize_and_rollover
from scripts.tool_router import (
    normalize_tool_target_with_llm,
    repair_tool_target_with_llm,
    rewrite_tool_result_with_llm,
    semantic_detect_builtin_intent,
    semantic_detect_tgrag_intent,
)
from scripts.tg_rag_runtime import ask_tg_rag, get_tg_rag_status, run_tg_rag_pipeline
from scripts.tg_rag_runtime import get_tg_rag_coverage, sync_neo4j_from_local_graph
from scripts.tg_rag_runtime import export_local_graph_html
from scripts.tg_rag_runtime import export_neo4j_chinese_json
from scripts.terminal_tools import (
    extract_trading_fields_from_excel,
    query_weather,
    query_world_time,
)

MODE_ALIAS = {
    "chat": ModuleType.GENERAL_CHAT,
    "semantic": ModuleType.SEMANTIC_UNDERSTANDING,
    "analysis": ModuleType.DATA_ANALYSIS,
    "reasoner": ModuleType.REASONING,
}

MODE_LABEL = {
    ModuleType.GENERAL_CHAT: "chat",
    ModuleType.SEMANTIC_UNDERSTANDING: "semantic",
    ModuleType.DATA_ANALYSIS: "analysis",
    ModuleType.REASONING: "reasoner",
}

TERMINAL_GUARDRAIL_PROMPT = (
    "You are a reliable assistant in a local terminal tool. "
    "Identity rule: you are the user's local terminal AI assistant for this project, not an official product persona. "
    "Do not claim you are 'DeepSeek' product assistant, and do not claim access to app/web-only features unless explicitly available in this local tool. "
    "Never claim account billing status (free, paid, balance, quota) as a fact unless the user provides explicit evidence. "
    "If asked about API pricing or charges, state that API usage is typically billed by provider rules and the user's account plan, "
    "and ask the user to verify in the official billing console. "
    "Do not fabricate discounts, free plans, or account-specific promises. "
    "Keep responses concise and practical by default."
)

TERMINAL_STYLE_LOCK_PROMPT = (
    "Style lock (must follow): reply in Chinese by default; use short, direct, execution-oriented sentences. "
    "Do not use customer-service opening/closing lines such as greetings or '有什么需要我帮忙的'. "
    "Do not use official-brand self-intro templates. "
    "Prefer structure: one-line conclusion first, then 1-3 actionable points when needed. "
    "Tone should be calm, crisp, slightly cool, without being rude."
)

DISALLOWED_PHRASES = [
    "有什么需要我帮忙的",
    "有什么可以帮你",
    "很高兴为你服务",
    "我是DeepSeek",
    "我是你们的客服",
]

DISALLOWED_PATTERNS = [
    r"有什么需要我帮忙的[？?]?$",
    r"有什么可以帮你的[？?]?$",
    r"如果你需要更详细.*$",
]

IDENTITY_QUERY_PATTERNS = [
    r"^你是谁[？?]?$",
    r"^你的定位是什么[？?]?$",
    r"^你是做什么的[？?]?$",
    r"^你是谁.*一句话.*$",
]

IDENTITY_FIXED_REPLY = "我是你这个项目终端里的本地工程助手。直接给目标，我给可执行步骤。"


def _to_float_safe(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    try:
        return float(text)
    except Exception:
        return None


def _format_structured_tgrag_answer(answer_text: str) -> str:
    # TG-RAG 可能返回结构化 JSON；这里将其稳定渲染为终端可读文本，避免用户看到原始 JSON。
    text = (answer_text or "").strip()
    if not text or not text.startswith("{"):
        return answer_text

    try:
        obj = json.loads(text)
    except Exception:
        return answer_text

    query_type = str(obj.get("查询类型") or "")
    if query_type == "技术面月度分析":
        status = str(obj.get("状态") or "")
        contract = str(obj.get("合约代码") or "")
        month = str(obj.get("分析区间") or "")
        if status != "命中":
            reason = str(obj.get("原因") or "证据不足")
            return f"结论：{contract} 在 {month} 无法完成技术面分析。\n原因：{reason}"

        snapshot = obj.get("指标快照") if isinstance(obj.get("指标快照"), dict) else {}
        reasoner = obj.get("Reasoner分析") if isinstance(obj.get("Reasoner分析"), dict) else {}
        trend = str(reasoner.get("趋势") or "")
        signals = reasoner.get("信号") if isinstance(reasoner.get("信号"), list) else []
        explain = reasoner.get("解读") if isinstance(reasoner.get("解读"), list) else []

        lines = [f"结论：{contract} 在 {month} 的技术面分析已完成。"]
        if trend:
            lines.append(f"趋势判断：{trend}")
        lines.append("指标快照：")
        lines.append(f"- 收盘价：{snapshot.get('close')}")
        lines.append(f"- MA5/20/60：{snapshot.get('ma5')} / {snapshot.get('ma20')} / {snapshot.get('ma60')}")
        lines.append(f"- MACD(DIFF/DEA/HIST)：{snapshot.get('macd_diff')} / {snapshot.get('macd_dea')} / {snapshot.get('macd_hist')}")
        lines.append(f"- BOLL(上/中/下)：{snapshot.get('boll_upper')} / {snapshot.get('boll_mid')} / {snapshot.get('boll_lower')}")
        if signals:
            lines.append("关键信号：")
            for s in signals[:3]:
                lines.append(f"- {s}")
        if explain:
            lines.append("技术解读：")
            for e in explain[:3]:
                lines.append(f"- {e}")
        return "\n".join(lines)

    if query_type != "TKG结构化日期查询":
        return answer_text

    status = str(obj.get("状态") or "")
    target_date = str(obj.get("目标日期") or "")
    rows = obj.get("结构化数据") or []
    if not isinstance(rows, list):
        rows = []

    if status != "命中" or not rows:
        prev_day = obj.get("前一交易日")
        next_day = obj.get("后一交易日")
        lines = [f"结论：{target_date} 未命中交易记录。"]
        if prev_day:
            lines.append(f"前一交易日：{prev_day}")
        if next_day:
            lines.append(f"后一交易日：{next_day}")
        return "\n".join(lines)

    first = rows[0] if isinstance(rows[0], dict) else {}
    commodity = str(first.get("商品名称") or "")
    contract = str(first.get("合约代码") or "")
    open_p = first.get("开盘价")
    high_p = first.get("最高价")
    low_p = first.get("最低价")
    close_p = first.get("收盘价")
    settle_p = first.get("结算价")
    volume = first.get("成交量")
    oi = first.get("持仓量")

    lines = []
    lines.append(f"结论：{commodity}{contract} 在 {target_date} 的价格已命中。")
    lines.append("行情数据：")
    lines.append(f"- 开盘价：{open_p}")
    lines.append(f"- 最高价：{high_p}")
    lines.append(f"- 最低价：{low_p}")
    lines.append(f"- 收盘价：{close_p}")
    lines.append(f"- 结算价：{settle_p}")
    lines.append(f"- 成交量：{volume}")
    lines.append(f"- 持仓量：{oi}")

    reasonings = obj.get("趋势分析") or obj.get("规则推理") or []
    picked_reasoning: list[str] = []
    picked_conclusion = ""
    if isinstance(reasonings, list):
        for item in reasonings:
            if not isinstance(item, dict):
                continue
            if str(item.get("合约代码") or "").upper() == contract.upper():
                picked_conclusion = str(item.get("结论") or "").strip()
                r = item.get("推理")
                if isinstance(r, list):
                    picked_reasoning = [str(x) for x in r[:2]]
                break

    if picked_conclusion or picked_reasoning:
        lines.append("趋势分析：")
        if picked_conclusion:
            lines.append(f"- {picked_conclusion}")
        for r in picked_reasoning:
            lines.append(f"- {r}")

    return "\n".join(lines)


def load_soul_prompt() -> str:
    soul_path = ROOT / "SOUL.md"
    if not soul_path.exists():
        return ""
    return soul_path.read_text(encoding="utf-8").strip()


def soul_meta() -> tuple[int, int, str]:
    soul = load_soul_prompt()
    soul_path = ROOT / "SOUL.md"
    soul_bytes = soul_path.stat().st_size if soul_path.exists() else 0
    digest = hashlib.sha1(soul.encode("utf-8")).hexdigest()[:10] if soul else "none"
    return len(soul), soul_bytes, digest


def code_fingerprint() -> str:
    files = [
        ROOT / "scripts" / "terminal_chat.py",
        ROOT / "scripts" / "tg_rag_runtime.py",
        ROOT / "scripts" / "tool_router.py",
    ]
    chunks: list[str] = []
    for path in files:
        if not path.exists():
            continue
        try:
            data = path.read_bytes()
            digest = hashlib.sha1(data).hexdigest()[:8]
            chunks.append(f"{path.name}:{digest}")
        except Exception:
            continue
    return " | ".join(chunks) if chunks else "unknown"


def build_system_prompt() -> str:
    # 每轮可重建系统提示，保证 SOUL.md 热更新后立即生效。
    soul = load_soul_prompt()
    if not soul:
        return f"{TERMINAL_GUARDRAIL_PROMPT}\n\n{TERMINAL_STYLE_LOCK_PROMPT}"
    return f"{soul}\n\n{TERMINAL_GUARDRAIL_PROMPT}\n\n{TERMINAL_STYLE_LOCK_PROMPT}"


def sanitize_answer(text: str) -> str:
    # 二次清洗输出，兜底移除不符合项目风格的措辞。
    cleaned = text
    for phrase in DISALLOWED_PHRASES:
        cleaned = cleaned.replace(phrase, "")
    for pattern in DISALLOWED_PATTERNS:
        cleaned = re.sub(pattern, "", cleaned).strip()
    cleaned = cleaned.replace("  ", " ").strip()
    return cleaned


def is_identity_query(text: str) -> bool:
    t = text.strip()
    for pattern in IDENTITY_QUERY_PATTERNS:
        if re.match(pattern, t):
            return True
    return False


def print_help() -> None:
    print("Commands:")
    print("  /help                Show help")
    print("  /mode <name>         Switch model route: chat|semantic|analysis|reasoner")
    print("  /timeout <seconds>   Set request timeout")
    print("  /status              Show current mode and timeout")
    print("  /build               Show loaded code fingerprint")
    print("  /reload_soul         Force refresh SOUL.md (optional)")
    print("  /soul_preview        Show SOUL.md first line, length, fingerprint")
    print("  /soul_dump           Print first 20 lines from SOUL.md (raw file)")
    print("  /weather <city>      Query current weather (free API)")
    print("  /time <city|tz>      Query current world time (free API)")
    print("  /excel <file> [sheet] Extract trading fields from Excel")
    print("  /tgrag_run [n]       Run TG-RAG pipeline end-to-end (optional max records)")
    print("  /tgrag_status        Show latest TG-RAG run status")
    print("  /tgrag_coverage      Show year/contract/date coverage from current index")
    print("  /tgrag_neo4j_sync    Sync local quadruples to Neo4j and show graph stats")
    print("  /tgrag_dump [n]      Export Neo4j graph to Chinese JSON (optional limit)")
    print("  /tgrag_viz [n]       Export local graph HTML (optional max edges)")
    print("  /tgrag_auto <on|off> Enable/disable auto route to TG-RAG")
    print("  /tgrag_ask <q>       Hybrid retrieval + reasoning answer")
    print("  /force_summary       Summarize current segment and rollover")
    print("  /new_session         Start a blank session (clear summary + history)")
    print("  /clear               Clear terminal")
    print("  /exit                Exit")


def clear_screen() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def main() -> None:
    # 运行态状态集中管理：模型模式、超时、TG-RAG 自动路由开关、会话记忆。
    router = ModelRouter()
    memory = ConversationMemoryRelay(ROOT)
    current_mode = ModuleType.GENERAL_CHAT
    timeout_seconds = 90
    tgrag_auto_enabled = True
    system_prompt = build_system_prompt()

    print("DeepSeek terminal chat is ready.")
    print(f"build={code_fingerprint()}")
    print("Type /help for commands.")

    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue

        parts = user_input.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "/help":
            print_help()
            continue

        if cmd == "/exit":
            print("Bye.")
            break

        if cmd == "/status":
            soul_loaded = "yes" if load_soul_prompt() else "no"
            soul_len, soul_bytes, soul_sha = soul_meta()
            print(
                f"mode={MODE_LABEL[current_mode]} (internal={current_mode.value}), "
                f"timeout={timeout_seconds}s, soul_loaded={soul_loaded}, "
                f"soul_len={soul_len}, soul_bytes={soul_bytes}, soul_sha={soul_sha}, "
                f"segment_id={memory.segment_id}, turns={memory.turn_count}/{memory.next_summary_turn}, "
                f"relay_summary={'yes' if memory.relay_summary else 'no'}, "
                f"summary_version={memory.summary_version}, last_summary_at={memory.last_summary_at or 'n/a'}"
            )
            print(f"tgrag_auto={tgrag_auto_enabled}")
            print(f"build={code_fingerprint()}")
            continue

        if cmd == "/build":
            print(f"build={code_fingerprint()}")
            continue

        if cmd == "/tgrag_auto":
            mode = arg.lower()
            if mode not in {"on", "off"}:
                print("Usage: /tgrag_auto <on|off>")
                continue
            tgrag_auto_enabled = mode == "on"
            print(f"tgrag_auto set to {mode}")
            continue

        if cmd == "/reload_soul":
            system_prompt = build_system_prompt()
            print("SOUL prompt reloaded")
            continue

        if cmd == "/force_summary":
            try:
                info = summarize_and_rollover(router, memory, timeout_seconds, trigger="manual")
                print(info)
            except Exception as exc:
                print(f"summary failed: {exc}")
            continue

        if cmd == "/new_session":
            memory.begin_new_segment(keep_summary=False)
            print("Started a blank session (history + summary cleared)")
            continue

        if cmd == "/soul_preview":
            soul = load_soul_prompt()
            if not soul:
                print("SOUL not found or empty")
                continue
            first_line = soul.splitlines()[0] if soul.splitlines() else ""
            _, soul_bytes, soul_sha = soul_meta()
            print(
                f"SOUL loaded: len={len(soul)}, bytes={soul_bytes}, sha={soul_sha}, first_line={first_line}"
            )
            continue

        if cmd == "/soul_dump":
            soul_path = ROOT / "SOUL.md"
            if not soul_path.exists():
                print("SOUL not found")
                continue
            lines = soul_path.read_text(encoding="utf-8").splitlines()
            print("--- SOUL.md (first 20 lines) ---")
            for idx, line in enumerate(lines[:20], start=1):
                print(f"{idx:02d}: {line}")
            print("--- end ---")
            continue

        if cmd == "/weather":
            if not arg:
                print("Usage: /weather <city>")
                continue
            try:
                target = normalize_tool_target_with_llm(
                    router,
                    "weather",
                    arg,
                    f"/weather {arg}",
                    timeout_seconds,
                ) or arg
                try:
                    raw_result = query_weather(target)
                except Exception:
                    repaired = repair_tool_target_with_llm(
                        router,
                        "weather",
                        target,
                        user_input,
                        timeout_seconds,
                    )
                    if not repaired:
                        raise
                    raw_result = query_weather(repaired)
                rendered = rewrite_tool_result_with_llm(router, "weather", user_input, raw_result, timeout_seconds)
                print(f"ai> {sanitize_answer(rendered)}")
            except Exception as exc:
                print(f"weather failed: {exc}")
            continue

        if cmd == "/time":
            if not arg:
                print("Usage: /time <city|timezone>")
                continue
            try:
                target = normalize_tool_target_with_llm(
                    router,
                    "time",
                    arg,
                    f"/time {arg}",
                    timeout_seconds,
                ) or arg
                try:
                    raw_result = query_world_time(target)
                except Exception:
                    repaired = repair_tool_target_with_llm(
                        router,
                        "time",
                        target,
                        user_input,
                        timeout_seconds,
                    )
                    if not repaired:
                        raise
                    raw_result = query_world_time(repaired)
                rendered = rewrite_tool_result_with_llm(router, "time", user_input, raw_result, timeout_seconds)
                print(f"ai> {sanitize_answer(rendered)}")
            except Exception as exc:
                print(f"time failed: {exc}")
            continue

        if cmd == "/excel":
            if not arg:
                print("Usage: /excel <file_path> [sheet_name]")
                continue
            try:
                tokens = shlex.split(arg)
            except Exception:
                print("Invalid argument format. Use quotes when file path contains spaces.")
                continue
            if not tokens:
                print("Usage: /excel <file_path> [sheet_name]")
                continue

            excel_file = Path(tokens[0]).expanduser()
            if not excel_file.is_absolute():
                excel_file = (ROOT / excel_file).resolve()
            sheet_name = tokens[1] if len(tokens) > 1 else None

            try:
                result = extract_trading_fields_from_excel(str(excel_file), sheet_name=sheet_name)
                output_dir = ROOT / "data" / "extracted"
                output_dir.mkdir(parents=True, exist_ok=True)

                suffix = f"_{sheet_name}" if sheet_name else ""
                safe_suffix = re.sub(r"[^a-zA-Z0-9_\-]", "_", suffix)
                output_path = output_dir / f"{excel_file.stem}{safe_suffix}_kg_extract.json"
                output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

                missing = result.get("missing_fields") or []
                sample_rows = result.get("records") or []
                sample_preview = json.dumps(sample_rows[:3], ensure_ascii=False)

                print("ai> Excel抽取完成")
                print(f"文件: {result.get('source_file')}")
                print(f"工作表: {result.get('sheet_name')}")
                print(f"记录数: {result.get('record_count')}")
                print(f"缺失字段: {'无' if not missing else ', '.join(missing)}")
                print(f"输出JSON: {output_path}")
                print(f"样例(最多3条): {sample_preview}")
            except Exception as exc:
                print(f"excel failed: {exc}")
            continue

        if cmd == "/tgrag_run":
            max_records = None
            if arg:
                if not arg.isdigit() or int(arg) <= 0:
                    print("Usage: /tgrag_run [positive_integer]")
                    continue
                max_records = int(arg)
            try:
                print("ai> TG-RAG pipeline started, 正在执行: 合并 -> 四元组 -> 向量索引 -> 图入库(可选)")
                status = run_tg_rag_pipeline(
                    ROOT,
                    router,
                    timeout_seconds=timeout_seconds,
                    max_records=max_records,
                )
                neo4j = status.get("neo4j") or {}
                print("ai> TG-RAG pipeline completed")
                print(f"merged_records: {status.get('merged_records')}")
                print(
                    f"quadruples: rule={status.get('quadruples_rule')}, "
                    f"reasoner={status.get('quadruples_reasoner')}, total={status.get('quadruples_total')}"
                )
                print(
                    f"embeddings: backend={status.get('embedding_backend')}, "
                    f"text={status.get('text_vectors')}, entity={status.get('entity_vectors')}"
                )
                print(
                    f"neo4j: enabled={neo4j.get('enabled')}, written={neo4j.get('written')}, "
                    f"reason={neo4j.get('reason')}"
                )
                print(f"summary: {ROOT / 'data' / 'tg_rag' / 'run_summary.json'}")
            except Exception as exc:
                print(f"tgrag run failed: {exc}")
            continue

        if cmd == "/tgrag_status":
            try:
                status = get_tg_rag_status(ROOT)
                print(f"ai> {json.dumps(status, ensure_ascii=False, indent=2)}")
            except Exception as exc:
                print(f"tgrag status failed: {exc}")
            continue

        if cmd == "/tgrag_coverage":
            try:
                coverage = get_tg_rag_coverage(ROOT)
                print(f"ai> {json.dumps(coverage, ensure_ascii=False, indent=2)}")
            except Exception as exc:
                print(f"tgrag coverage failed: {exc}")
            continue

        if cmd == "/tgrag_neo4j_sync":
            try:
                result = sync_neo4j_from_local_graph(ROOT)
                print(f"ai> {json.dumps(result, ensure_ascii=False, indent=2)}")
            except Exception as exc:
                print(f"tgrag neo4j sync failed: {exc}")
            continue

        if cmd == "/tgrag_dump":
            limit = 2000
            if arg:
                if not arg.isdigit() or int(arg) <= 0:
                    print("Usage: /tgrag_dump [positive_integer]")
                    continue
                limit = int(arg)
            try:
                result = export_neo4j_chinese_json(ROOT, max_records=limit)
                print(f"ai> {json.dumps(result, ensure_ascii=False, indent=2)}")
            except Exception as exc:
                print(f"tgrag dump failed: {exc}")
            continue

        if cmd == "/tgrag_viz":
            max_edges = 800
            if arg:
                if not arg.isdigit() or int(arg) <= 0:
                    print("Usage: /tgrag_viz [positive_integer]")
                    continue
                max_edges = int(arg)
            try:
                result = export_local_graph_html(ROOT, max_edges=max_edges)
                print(f"ai> {json.dumps(result, ensure_ascii=False, indent=2)}")
            except Exception as exc:
                print(f"tgrag viz failed: {exc}")
            continue

        if cmd == "/tgrag_ask":
            if not arg:
                print("Usage: /tgrag_ask <question>")
                continue
            try:
                print("ai> 正在通过 Neo4j 检索并生成回答，请稍候...")
                result = ask_tg_rag(ROOT, router, arg, timeout_seconds=timeout_seconds)
                rendered_answer = _format_structured_tgrag_answer(str(result.get("answer") or ""))
                print(f"ai> {rendered_answer}")
                graph_hits = (result.get("evidence") or {}).get("graph_hits") or []
                if graph_hits and rendered_answer == str(result.get("answer") or ""):
                    print("evidence(graph_top3):")
                    for item in graph_hits[:3]:
                        print(
                            f"- {item.get('subject')} -{item.get('predicate')}-> "
                            f"{item.get('object')} @ {item.get('time')}"
                        )
            except Exception as exc:
                print(f"tgrag ask failed: {exc}")
            continue

        if cmd == "/clear":
            clear_screen()
            continue

        if cmd == "/mode":
            mode_name = arg.lower()
            if not mode_name:
                print("Usage: /mode chat|semantic|analysis|reasoner")
                continue
            if mode_name not in MODE_ALIAS:
                print("Invalid mode. Use: chat|semantic|analysis|reasoner")
                continue
            next_mode = MODE_ALIAS[mode_name]
            if next_mode == current_mode:
                print(f"Already in {mode_name} mode")
                continue

            current_mode = next_mode
            print(f"Switched mode to {mode_name}")
            continue

        if cmd == "/timeout":
            value = arg
            if not value:
                print("Usage: /timeout <seconds>")
                continue
            if not value.isdigit() or int(value) <= 0:
                print("Timeout must be a positive integer.")
                continue
            timeout_seconds = int(value)
            print(f"Timeout set to {timeout_seconds}s")
            continue

        if cmd.startswith("/"):
            print("Unknown command. Type /help")
            continue

        try:
            # 语义优先自动路由：先判定是否属于 TG-RAG 问题，再进入 Neo4j 检索问答。
            tgrag_route: dict | None = None
            if tgrag_auto_enabled:
                tgrag_route = semantic_detect_tgrag_intent(router, user_input, timeout_seconds)

            if tgrag_route and (tgrag_route.get("query_type") in {"price", "trend", "technical", "coverage"}):
                try:
                    print("ai> 已自动切换到 TG-RAG（Neo4j）检索回答...")
                    result = ask_tg_rag(ROOT, router, user_input, timeout_seconds=timeout_seconds)
                    rendered_answer = _format_structured_tgrag_answer(str(result.get("answer") or ""))
                    print(f"ai> {rendered_answer}")
                    graph_hits = (result.get("evidence") or {}).get("graph_hits") or []
                    if graph_hits and rendered_answer == str(result.get("answer") or ""):
                        print("evidence(graph_top3):")
                        for item in graph_hits[:3]:
                            print(
                                f"- {item.get('subject')} -{item.get('predicate')}-> "
                                f"{item.get('object')} @ {item.get('time')}"
                            )
                    continue
                except Exception as exc:
                    print(f"ai> TG-RAG auto route failed, fallback to normal chat: {exc}")

            # 内置工具语义路由：天气/时间查询不进入记忆，避免污染对话上下文。
            intent = semantic_detect_builtin_intent(router, user_input, timeout_seconds)
            if intent:
                kind, target = intent
                try:
                    normalized_target = normalize_tool_target_with_llm(
                        router,
                        kind,
                        target,
                        user_input,
                        timeout_seconds,
                    )
                    if kind == "time":
                        final_target = normalized_target or "Asia/Shanghai"
                        try:
                            raw_result = query_world_time(final_target)
                        except Exception:
                            repaired = repair_tool_target_with_llm(
                                router,
                                "time",
                                final_target,
                                user_input,
                                timeout_seconds,
                            )
                            if not repaired:
                                raise
                            raw_result = query_world_time(repaired)
                        rendered = rewrite_tool_result_with_llm(router, "time", user_input, raw_result, timeout_seconds)
                        print(f"ai> {sanitize_answer(rendered)}")
                    elif kind == "weather":
                        if not normalized_target:
                            print("ai> 我需要一个城市名才能查天气。例：上海市闵行区天气、/weather 北京")
                        else:
                            try:
                                raw_result = query_weather(normalized_target)
                            except Exception:
                                repaired = repair_tool_target_with_llm(
                                    router,
                                    "weather",
                                    normalized_target,
                                    user_input,
                                    timeout_seconds,
                                )
                                if not repaired:
                                    raise
                                raw_result = query_weather(repaired)
                            rendered = rewrite_tool_result_with_llm(router, "weather", user_input, raw_result, timeout_seconds)
                            print(f"ai> {sanitize_answer(rendered)}")
                    # Built-in queries should not pollute memory turns.
                    continue
                except Exception as exc:
                    print(f"{kind} failed: {exc}")
                    continue

            # 每轮重建系统提示，确保 SOUL.md 改动保存后下一轮就生效。
            system_prompt = build_system_prompt()
            messages = [{"role": "system", "content": system_prompt}]
            relay_message = memory.relay_system_message()
            if relay_message:
                messages.append({"role": "system", "content": relay_message})
            messages.extend(memory.segment_messages)
            messages.append({"role": "user", "content": user_input})

            answer = call_llm(
                router,
                current_mode,
                messages,
                timeout_seconds=timeout_seconds,
            )
            print(f"ai> {answer}")

            memory.add_turn(user_input, answer)
            if memory.should_summarize():
                info = summarize_and_rollover(
                    router,
                    memory,
                    timeout_seconds,
                    trigger="turn-threshold",
                )
                print(f"[memory] {info}")
        except Exception as exc:
            print(f"ai> request failed: {exc}")


if __name__ == "__main__":
    main()
