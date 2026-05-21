from __future__ import annotations
"""TG-RAG 运行时。

覆盖能力：
1) 抽取结果合并与四元组构建；
2) 向量索引与 Neo4j 图谱同步；
3) 结构化行情问答与技术面分析问答。
"""

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any
from collections import Counter

from scripts.chat_llm import call_llm
from scripts.indicator_tool import compute_monthly_indicators
from src.model_routing import ModuleType

try:
    from fastembed import TextEmbedding
except Exception:
    TextEmbedding = None

METRIC_FIELDS = [
    "开盘价",
    "最高价",
    "最低价",
    "收盘价",
    "前结算价",
    "结算价",
    "涨跌",
    "涨跌 1",
    "成交量",
    "持仓量",
    "持仓变化",
    "成交额",
]

TKG_FIELDS = [
    "商品名称",
    "合约代码",
    "交易日期",
    "开盘价",
    "最高价",
    "最低价",
    "收盘价",
    "前结算价",
    "结算价",
    "成交量",
    "持仓量",
    "持仓变化",
    "成交额",
]


def _load_soul_prompt(root: Path) -> str:
    path = root / "SOUL.md"
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8").strip()
    except Exception:
        return ""


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "nat"}:
        return ""
    return text


def _extract_json_array(raw: str) -> list[dict[str, Any]]:
    text = (raw or "").strip()
    if not text:
        return []
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
    except Exception:
        pass

    match = re.search(r"\[[\s\S]*\]", text)
    if not match:
        return []
    try:
        obj = json.loads(match.group(0))
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
    except Exception:
        return []
    return []


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        if isinstance(obj, dict):
            return obj
    except Exception:
        return None
    return None


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return -1.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return -1.0
    return dot / (na * nb)


def _row_to_text(row: dict[str, Any]) -> str:
    contract = _safe_text(row.get("合约代码") or row.get("合约名称"))
    fields = [
        f"交易日期={_safe_text(row.get('交易日期'))}",
        f"商品名称={_safe_text(row.get('商品名称'))}",
        f"合约代码={contract}",
        f"开盘价={_safe_text(row.get('开盘价'))}",
        f"最高价={_safe_text(row.get('最高价'))}",
        f"最低价={_safe_text(row.get('最低价'))}",
        f"收盘价={_safe_text(row.get('收盘价'))}",
        f"结算价={_safe_text(row.get('结算价'))}",
        f"成交量={_safe_text(row.get('成交量'))}",
        f"持仓量={_safe_text(row.get('持仓量'))}",
    ]
    return " | ".join(fields)


def _build_rule_quadruples(record: dict[str, Any]) -> list[dict[str, Any]]:
    quadruples: list[dict[str, Any]] = []
    date = _safe_text(record.get("交易日期"))
    commodity = _safe_text(record.get("商品名称"))
    contract = _safe_text(record.get("合约代码") or record.get("合约名称")).lower()
    subject = contract or commodity

    if commodity and contract and commodity != contract:
        quadruples.append(
            {
                "subject": commodity,
                "predicate": "包含合约",
                "object": contract,
                "time": date,
                "source": "rule",
                "confidence": 1.0,
            }
        )

    if not subject:
        return quadruples

    for field in METRIC_FIELDS:
        value = _safe_text(record.get(field))
        if not value:
            continue
        quadruples.append(
            {
                "subject": subject,
                "predicate": field,
                "object": value,
                "time": date,
                "source": "rule",
                "confidence": 1.0,
            }
        )

    return quadruples


def _dedupe_quadruples(quadruples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, str, str, str]] = set()
    output: list[dict[str, Any]] = []
    for q in quadruples:
        subject = _safe_text(q.get("subject"))
        predicate = _safe_text(q.get("predicate"))
        obj = _safe_text(q.get("object"))
        time = _safe_text(q.get("time"))
        source = _safe_text(q.get("source")) or "unknown"
        if not subject or not predicate or not obj:
            continue
        key = (subject, predicate, obj, time, source)
        if key in seen:
            continue
        seen.add(key)
        output.append(
            {
                "subject": subject,
                "predicate": predicate,
                "object": obj,
                "time": time,
                "source": source,
                "confidence": float(q.get("confidence") or 1.0),
            }
        )
    return output


def merge_extract_jsons(extracted_dir: Path, output_path: Path, max_records: int | None = None) -> dict[str, Any]:
    files = sorted(extracted_dir.glob("JD20*_kg_extract.json"))
    merged_records: list[dict[str, Any]] = []

    records_by_file: list[tuple[str, list[dict[str, Any]]]] = []
    for file in files:
        data = json.loads(file.read_text(encoding="utf-8"))
        rows = [row for row in (data.get("records") or []) if isinstance(row, dict)]
        records_by_file.append((file.name, rows))

    if max_records is None:
        for file_name, rows in records_by_file:
            for row in rows:
                item = dict(row)
                item["_source_file"] = file_name
                merged_records.append(item)
    else:
        # Balanced round-robin sampling avoids year bias when max_records is small.
        cursors = [0 for _ in records_by_file]
        while len(merged_records) < max_records:
            made_progress = False
            for idx, (file_name, rows) in enumerate(records_by_file):
                if len(merged_records) >= max_records:
                    break
                if cursors[idx] >= len(rows):
                    continue
                item = dict(rows[cursors[idx]])
                item["_source_file"] = file_name
                merged_records.append(item)
                cursors[idx] += 1
                made_progress = True
            if not made_progress:
                break

    output = {
        "source_files": [f.name for f in files],
        "record_count": len(merged_records),
        "records": merged_records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def extract_reasoner_quadruples(
    router: Any,
    rows: list[dict[str, Any]],
    timeout_seconds: int,
    max_rows: int = 120,
    batch_size: int = 12,
) -> list[dict[str, Any]]:
    if not router:
        return []

    selected = rows[:max_rows]
    if not selected:
        return []

    system_prompt = (
        "你是金融关系抽取器。"
        "输入是交易记录数组，请抽取四元组并只输出 JSON 数组。"
        "四元组字段: subject, predicate, object, time, confidence。"
        "不要输出解释，不要 markdown。"
    )

    output: list[dict[str, Any]] = []
    for i in range(0, len(selected), batch_size):
        batch = selected[i : i + batch_size]
        user_prompt = (
            "请抽取关键金融关系，优先价格、成交量、持仓量、涨跌。"
            "同一条记录最多返回 6 个四元组。\n"
            f"records={json.dumps(batch, ensure_ascii=False)}"
        )
        try:
            raw = call_llm(
                router,
                ModuleType.REASONING,
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                timeout_seconds=timeout_seconds,
                override_temperature=0.0,
            )
            arr = _extract_json_array(raw)
            for item in arr:
                output.append(
                    {
                        "subject": _safe_text(item.get("subject")),
                        "predicate": _safe_text(item.get("predicate")),
                        "object": _safe_text(item.get("object")),
                        "time": _safe_text(item.get("time")),
                        "source": "reasoner",
                        "confidence": float(item.get("confidence") or 0.7),
                    }
                )
        except Exception:
            continue
    return _dedupe_quadruples(output)


def upsert_neo4j(
    records: list[dict[str, Any]],
    progress_hook: Any | None = None,
) -> dict[str, Any]:
    uri = os.getenv("NEO4J_URI", "").strip()
    user = os.getenv("NEO4J_USER", "").strip()
    password = os.getenv("NEO4J_PASSWORD", "").strip()

    if not uri or not user or not password:
        return {"enabled": False, "written": 0, "reason": "NEO4J_* not configured"}

    try:
        from neo4j import GraphDatabase
    except Exception as exc:
        return {"enabled": False, "written": 0, "reason": f"neo4j driver missing: {exc}"}

    if not records:
        return {"enabled": True, "written": 0, "reason": "no records"}

    upsert_rows: list[dict[str, Any]] = []
    for row in records:
        commodity_name = _safe_text(row.get("商品名称"))
        contract_code = _safe_text(row.get("合约代码") or row.get("合约名称")).lower()
        trade_date_compact = _normalize_trade_date_compact(_safe_text(row.get("交易日期")))
        trade_date = _normalize_trade_date(trade_date_compact)
        if not commodity_name or not contract_code or not trade_date:
            continue

        c_year = None
        c_month = None
        m = re.match(r"^jd(\d{2})(\d{2})$", contract_code)
        if m:
            yy, mm = m.groups()
            c_year = 2000 + int(yy)
            c_month = int(mm)

        upsert_rows.append(
            {
                "commodity_name": commodity_name,
                "contract_code": contract_code,
                "contract_year": c_year,
                "contract_month": c_month,
                "trade_date": trade_date,
                "open": _to_float(row.get("开盘价")),
                "high": _to_float(row.get("最高价")),
                "low": _to_float(row.get("最低价")),
                "close": _to_float(row.get("收盘价")),
                "prev_settle": _to_float(row.get("前结算价")),
                "settle": _to_float(row.get("结算价")),
                "change": _to_float(row.get("涨跌")),
                "change1": _to_float(row.get("涨跌 1")),
                "volume": _to_float(row.get("成交量")),
                "open_interest": _to_float(row.get("持仓量")),
                "open_interest_change": _to_float(row.get("持仓变化")),
                "turnover": _to_float(row.get("成交额")),
                "source_file": _safe_text(row.get("_source_file")),
            }
        )

    if not upsert_rows:
        return {"enabled": True, "written": 0, "reason": "no valid rows"}

    cypher = (
        "UNWIND $rows AS row "
        "MERGE (commodity:Commodity {name: row.commodity_name}) "
        "MERGE (contract:Contract {code: row.contract_code}) "
        "SET contract.year = row.contract_year, contract.month = row.contract_month "
        "MERGE (day:TradingDay {date: date(row.trade_date)}) "
        "MERGE (kline:KlineMetric {contract_code: row.contract_code, trade_date: date(row.trade_date)}) "
        "SET kline.open = row.open, "
        "    kline.high = row.high, "
        "    kline.low = row.low, "
        "    kline.close = row.close, "
        "    kline.prev_settle = row.prev_settle, "
        "    kline.settle = row.settle, "
        "    kline.change = row.change, "
        "    kline.change1 = row.change1, "
        "    kline.volume = row.volume, "
        "    kline.open_interest = row.open_interest, "
        "    kline.open_interest_change = row.open_interest_change, "
        "    kline.turnover = row.turnover, "
        "    kline.source_file = row.source_file "
        "MERGE (commodity)-[:HAS_CONTRACT]->(contract) "
        "MERGE (contract)-[:HAS_KLINE {date: date(row.trade_date)}]->(kline) "
        "MERGE (kline)-[:ON_DATE]->(day)"
    )

    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        batch_size = 500
        total_batches = (len(upsert_rows) + batch_size - 1) // batch_size
        with driver.session() as session:
            for i in range(0, len(upsert_rows), batch_size):
                batch_index = (i // batch_size) + 1
                session.run(cypher, rows=upsert_rows[i : i + batch_size]).consume()
                if progress_hook:
                    progress_hook(f"Neo4j写入进度: {batch_index}/{total_batches} 批")
        driver.close()
        return {"enabled": True, "written": len(upsert_rows), "reason": "ok"}
    except Exception as exc:
        return {"enabled": True, "written": 0, "reason": f"write failed: {exc}"}


def _remote_embeddings(router: Any, texts: list[str], model: str) -> list[list[float]] | None:
    if not router or not texts:
        return None
    try:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), 64):
            batch = texts[i : i + 64]
            resp = router.client.embeddings.create(model=model, input=batch)
            vectors.extend([list(item.embedding) for item in resp.data])
        if len(vectors) != len(texts):
            return None
        return vectors
    except Exception:
        return None


def _local_embeddings(texts: list[str], model: str) -> list[list[float]] | None:
    if not texts:
        return []
    if TextEmbedding is None:
        return None
    try:
        embedder = TextEmbedding(model_name=model)
        return [[float(x) for x in vec] for vec in embedder.embed(texts)]
    except Exception:
        return None


def build_dual_embedding_index(
    router: Any,
    records: list[dict[str, Any]],
    quadruples: list[dict[str, Any]],
    output_path: Path,
) -> dict[str, Any]:
    use_remote = os.getenv("TG_RAG_USE_REMOTE_EMBEDDING", "0") == "1"
    embedding_model = os.getenv("DEEPSEEK_EMBEDDING_MODEL", "text-embedding-3-small")
    local_embedding_model = os.getenv("TG_RAG_LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")

    text_items: list[dict[str, Any]] = []
    for idx, row in enumerate(records, start=1):
        text_items.append(
            {
                "id": f"doc-{idx}",
                "text": _row_to_text(row),
                "meta": {
                    "date": _safe_text(row.get("交易日期")),
                    "contract": _safe_text(row.get("合约名称")),
                    "commodity": _safe_text(row.get("商品名称")),
                    "source_file": _safe_text(row.get("_source_file")),
                },
            }
        )

    entity_names: set[str] = set()
    for q in quadruples:
        entity_names.add(_safe_text(q.get("subject")))
        entity_names.add(_safe_text(q.get("object")))
    entity_names = {x for x in entity_names if x}

    entity_items = [{"id": f"ent-{i}", "entity": name} for i, name in enumerate(sorted(entity_names), start=1)]

    text_inputs = [item["text"] for item in text_items]
    entity_inputs = [item["entity"] for item in entity_items]

    text_vectors: list[list[float]] | None = None
    entity_vectors: list[list[float]] | None = None

    backend = ""
    used_model = ""
    if use_remote:
        text_vectors = _remote_embeddings(router, text_inputs, embedding_model)
        entity_vectors = _remote_embeddings(router, entity_inputs, embedding_model)
        if text_vectors is not None and entity_vectors is not None:
            backend = f"remote:{embedding_model}"
            used_model = embedding_model

    if text_vectors is None:
        text_vectors = _local_embeddings(text_inputs, local_embedding_model)
    if entity_vectors is None:
        entity_vectors = _local_embeddings(entity_inputs, local_embedding_model)

    if text_vectors is None or entity_vectors is None:
        raise RuntimeError(
            "Embedding index build failed: remote embedding unavailable and local fastembed is not available."
        )

    if not backend:
        backend = f"fastembed:{local_embedding_model}"
        used_model = local_embedding_model

    for item, vec in zip(text_items, text_vectors):
        item["vector"] = vec
    for item, vec in zip(entity_items, entity_vectors):
        item["vector"] = vec

    payload = {
        "embedding_backend": backend,
        "embedding_model": used_model,
        "text_count": len(text_items),
        "entity_count": len(entity_items),
        "text_items": text_items,
        "entity_items": entity_items,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def _keyword_tokens(text: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9\u4e00-\u9fff]+", text)
    output: list[str] = []
    for token in tokens:
        token = token.strip()
        if len(token) >= 2:
            output.append(token)
    return output[:12]


def _compact_query_text(text: str) -> str:
    raw = _safe_text(text)
    if not raw:
        return ""
    # Normalize common full-width punctuation and remove all whitespace.
    normalized = (
        raw.replace("，", ",")
        .replace("。", ".")
        .replace("：", ":")
        .replace("（", "(")
        .replace("）", ")")
    )
    return re.sub(r"\s+", "", normalized)


def _extract_target_year(question: str) -> str | None:
    q = _compact_query_text(question)
    match = re.search(r"(20\d{2})年?", q)
    if match:
        return match.group(1)
    short = re.search(r"(?<!\d)(\d{2})年", q)
    if short:
        return f"20{short.group(1)}"
    return None


def _extract_contract_tokens(question: str) -> list[str]:
    q = _compact_query_text(question).lower()
    # Support variants like "JD2602", "jd 2602", "j d 2602" after compaction.
    return sorted({m.lower() for m in re.findall(r"jd\d{4}", q)})


def _is_trend_query(question: str) -> bool:
    q = _compact_query_text(question)
    return bool(re.search(r"走势|趋势|k线|K线|蜡烛|形态|波动|日内|行情|多空|强弱|分析", q, re.IGNORECASE))


def _to_float(value: Any) -> float | None:
    text = _safe_text(value)
    if not text:
        return None
    cleaned = text.replace(",", "")
    try:
        return float(cleaned)
    except Exception:
        return None


def _normalize_contract_code(value: str) -> str:
    return _safe_text(value).upper()


def _normalize_trade_date(value: str) -> str:
    text = _safe_text(value)
    if re.fullmatch(r"\d{8}", text):
        return f"{text[:4]}-{text[4:6]}-{text[6:8]}"
    m = re.match(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", text)
    if m:
        y, mm, dd = m.groups()
        return f"{y}-{int(mm):02d}-{int(dd):02d}"
    return text


def _normalize_trade_date_compact(value: str) -> str:
    text = _safe_text(value)
    if re.fullmatch(r"\d{8}", text):
        return text
    m = re.match(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", text)
    if m:
        y, mm, dd = m.groups()
        return f"{y}{int(mm):02d}{int(dd):02d}"
    return text


def _format_amount_yi(amount_value: Any) -> str:
    text = _safe_text(amount_value)
    if not text:
        return ""
    num = _to_float(text)
    if num is None:
        return text
    if num >= 100_000_000:
        return f"{num / 100_000_000:.2f} 亿"
    return text


def _build_tkg_record(row: dict[str, Any]) -> dict[str, Any]:
    contract = _normalize_contract_code(_safe_text(row.get("合约代码") or row.get("合约名称")))
    tkg = {
        "商品名称": _safe_text(row.get("商品名称")),
        "合约代码": contract,
        "交易日期": _normalize_trade_date(_safe_text(row.get("交易日期"))),
        "开盘价": _safe_text(row.get("开盘价")),
        "最高价": _safe_text(row.get("最高价")),
        "最低价": _safe_text(row.get("最低价")),
        "收盘价": _safe_text(row.get("收盘价")),
        "前结算价": _safe_text(row.get("前结算价")),
        "结算价": _safe_text(row.get("结算价")),
        "成交量": _safe_text(row.get("成交量")),
        "持仓量": _safe_text(row.get("持仓量")),
        "持仓变化": _safe_text(row.get("持仓变化")),
        "成交额": _format_amount_yi(row.get("成交额")),
    }
    return tkg


def _extract_target_date(question: str) -> str | None:
    q = _compact_query_text(question)
    m1 = re.search(r"(20\d{2})年(\d{1,2})月(\d{1,2})[日号]?", q)
    if m1:
        y, mm, dd = m1.groups()
        return f"{y}{int(mm):02d}{int(dd):02d}"
    m1b = re.search(r"(?<!\d)(\d{2})年(\d{1,2})月(\d{1,2})[日号]?", q)
    if m1b:
        yy, mm, dd = m1b.groups()
        return f"20{yy}{int(mm):02d}{int(dd):02d}"
    m2 = re.search(r"(20\d{2})[-/](\d{1,2})[-/](\d{1,2})", q)
    if m2:
        y, mm, dd = m2.groups()
        return f"{y}{int(mm):02d}{int(dd):02d}"
    m2b = re.search(r"(?<!\d)(\d{2})[-/](\d{1,2})[-/](\d{1,2})(?!\d)", q)
    if m2b:
        yy, mm, dd = m2b.groups()
        return f"20{yy}{int(mm):02d}{int(dd):02d}"
    m3 = re.search(r"(?<!\d)(20\d{6})(?!\d)", q)
    if m3:
        return m3.group(1)
    return None


def _extract_target_month(question: str) -> str | None:
    q = _compact_query_text(question)
    m1 = re.search(r"(20\d{2})年(\d{1,2})月", q)
    if m1:
        y, mm = m1.groups()
        return f"{y}-{int(mm):02d}"
    m1b = re.search(r"(?<!\d)(\d{2})年(\d{1,2})月", q)
    if m1b:
        yy, mm = m1b.groups()
        return f"20{yy}-{int(mm):02d}"
    m2 = re.search(r"(20\d{2})[-/](\d{1,2})(?![-/]\d)", q)
    if m2:
        y, mm = m2.groups()
        return f"{y}-{int(mm):02d}"
    m2b = re.search(r"(?<!\d)(\d{2})[-/](\d{1,2})(?![-/]\d)", q)
    if m2b:
        yy, mm = m2b.groups()
        return f"20{yy}-{int(mm):02d}"
    return None


def _extract_target_month_range(question: str) -> tuple[str, str] | None:
    q = _compact_query_text(question)
    # Examples: 2024年2月到4月, 2024年2月至4月, 2024年2月~4月
    m = re.search(r"(20\d{2})年(\d{1,2})月(?:到|至|~|-)(\d{1,2})月", q)
    if m:
        year, m1, m2 = m.groups()
        start = f"{year}{int(m1):02d}"
        end = f"{year}{int(m2):02d}"
        if start <= end:
            return start, end
        return end, start
    return None


def _build_llm_trend_analysis(
    question: str,
    tkg_records: list[dict[str, Any]],
    router: Any,
    timeout_seconds: int,
    soul_prompt: str = "",
) -> list[dict[str, Any]]:
    if not router or not tkg_records:
        return []

    prompt = (
        "你是期货日内趋势分析师。"
        "仅基于输入记录判断对应合约当日趋势。"
        "不要编造额外数据。"
        "请只输出 JSON 对象，格式："
        '{"趋势分析":[{"合约代码":"JD2504","结论":"日内偏强|日内偏弱|日内震荡","推理":["不超过22字","不超过22字"]}]}'
    )
    system_content = f"{soul_prompt}\n\n{prompt}" if soul_prompt else prompt
    user_content = json.dumps(
        {
            "问题": question,
            "记录": tkg_records,
        },
        ensure_ascii=False,
    )
    try:
        raw = call_llm(
            router,
            ModuleType.REASONING,
            [
                {"role": "system", "content": system_content},
                {"role": "user", "content": user_content},
            ],
            timeout_seconds=timeout_seconds,
            override_temperature=0.1,
        )
        obj = _extract_json_object(raw) or {}
        arr = obj.get("趋势分析") if isinstance(obj, dict) else None
        if not isinstance(arr, list):
            return []

        output: list[dict[str, Any]] = []
        for item in arr:
            if not isinstance(item, dict):
                continue
            contract = _normalize_contract_code(_safe_text(item.get("合约代码")))
            conclusion = _safe_text(item.get("结论"))
            reasoning = item.get("推理") if isinstance(item.get("推理"), list) else []
            lines = [_safe_text(x) for x in reasoning if _safe_text(x)]
            output.append(
                {
                    "合约代码": contract,
                    "结论": conclusion,
                    "推理": lines[:2],
                }
            )
        return output
    except Exception:
        return []


def _llm_extract_tkg_query(
    question: str,
    router: Any,
    timeout_seconds: int,
) -> dict[str, str]:
    if not router:
        return {}

    system_prompt = (
        "你是交易查询语义解析器。"
        "请先理解用户意图，再抽取查询实体。"
        "只输出一个 JSON 对象，不要解释。"
        "格式:"
        '{"intent":"tkg|other","query_type":"price|trend|technical|other","commodity":"可空","contract":"如 jd2602 或空","trade_date":"YYYY-MM-DD 或空","period_month":"YYYY-MM 或空"}'
    )
    try:
        raw = call_llm(
            router,
            ModuleType.SEMANTIC_UNDERSTANDING,
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
            timeout_seconds=timeout_seconds,
            override_temperature=0.0,
        )
        obj = _extract_json_object(raw)
        if not obj:
            return {}

        def _clean(v: object, max_len: int = 40) -> str:
            if not isinstance(v, str):
                return ""
            text = v.strip().strip('"').strip("'")
            return text[:max_len] if text else ""

        intent = _clean(obj.get("intent")).lower()
        if intent not in {"tkg", "other"}:
            intent = "other"
        query_type = _clean(obj.get("query_type")).lower()
        if query_type not in {"price", "trend", "technical", "other"}:
            query_type = "other"

        contract = _normalize_contract_code(_clean(obj.get("contract"))).lower()
        commodity = _clean(obj.get("commodity"))
        trade_date = _normalize_trade_date_compact(_clean(obj.get("trade_date")))
        period_month = _clean(obj.get("period_month"))
        if period_month:
            period_month = period_month.replace("/", "-")

        return {
            "intent": intent,
            "query_type": query_type,
            "commodity": commodity,
            "contract": contract,
            "trade_date": trade_date,
            "period_month": period_month,
        }
    except Exception:
        return {}


def _semantic_parse_then_normalize_tkg_query(
    question: str,
    router: Any,
    timeout_seconds: int,
) -> dict[str, str]:
    # Step-1: semantic understanding from LLM parser.
    parsed = _llm_extract_tkg_query(question, router, timeout_seconds)

    intent = _safe_text(parsed.get("intent")).lower()
    query_type = _safe_text(parsed.get("query_type")).lower()
    commodity = _safe_text(parsed.get("commodity"))
    contract = _normalize_contract_code(_safe_text(parsed.get("contract"))).lower()
    trade_date = _normalize_trade_date_compact(_safe_text(parsed.get("trade_date")))
    period_month = _safe_text(parsed.get("period_month")).replace("/", "-")

    # Step-2: deterministic backfill for missing slots.
    if not contract:
        tokens = _extract_contract_tokens(question)
        if tokens:
            contract = tokens[0]

    if not trade_date:
        trade_date = _extract_target_date(question) or ""

    if not period_month:
        period_month = _extract_target_month(question) or ""

    if not commodity and "鸡蛋" in question:
        commodity = "鸡蛋"

    if intent not in {"tkg", "other"}:
        intent = "other"
    if intent != "tkg" and (contract or trade_date or period_month or commodity == "鸡蛋"):
        intent = "tkg"

    if query_type not in {"price", "trend", "technical", "other"}:
        query_type = "other"

    compact_q = _compact_query_text(question)
    if query_type == "other":
        if re.search(r"技术|均线|MACD|BOLL|布林|指标", compact_q, re.IGNORECASE):
            query_type = "technical"
        elif re.search(r"走势|趋势|波动|强弱|多空|分析", compact_q, re.IGNORECASE):
            query_type = "trend"
        elif contract or trade_date:
            query_type = "price"

    return {
        "intent": intent,
        "query_type": query_type,
        "commodity": commodity,
        "contract": contract,
        "trade_date": trade_date,
        "period_month": period_month,
    }


def _build_reasoner_technical_analysis(
    question: str,
    indicator_payload: dict[str, Any],
    router: Any,
    timeout_seconds: int,
    soul_prompt: str = "",
) -> dict[str, Any]:
    if not router:
        return {"趋势": "", "信号": [], "解读": []}

    prompt = (
        "你是期货技术分析模型。"
        "基于给定指标做技术面推理，不得编造。"
        "请只输出 JSON 对象，格式:"
        '{"趋势":"多头|空头|震荡","信号":["最多3条"],"解读":["最多3条"]}'
    )
    system_content = f"{soul_prompt}\n\n{prompt}" if soul_prompt else prompt
    content = json.dumps({"问题": question, "指标": indicator_payload}, ensure_ascii=False)
    try:
        raw = call_llm(
            router,
            ModuleType.REASONING,
            [
                {"role": "system", "content": system_content},
                {"role": "user", "content": content},
            ],
            timeout_seconds=timeout_seconds,
            override_temperature=0.1,
        )
        obj = _extract_json_object(raw) or {}
        trend = _safe_text(obj.get("趋势"))
        signals = obj.get("信号") if isinstance(obj.get("信号"), list) else []
        explain = obj.get("解读") if isinstance(obj.get("解读"), list) else []
        return {
            "趋势": trend,
            "信号": [_safe_text(x) for x in signals if _safe_text(x)][:3],
            "解读": [_safe_text(x) for x in explain if _safe_text(x)][:3],
        }
    except Exception:
        return {"趋势": "", "信号": [], "解读": []}


def _build_technical_analysis_answer(
    question: str,
    records: list[dict[str, Any]],
    parsed_query: dict[str, str],
    router: Any,
    timeout_seconds: int,
    soul_prompt: str = "",
) -> dict[str, Any] | None:
    if _safe_text(parsed_query.get("intent")).lower() != "tkg":
        return None
    if _safe_text(parsed_query.get("query_type")).lower() != "technical":
        return None

    contract = _safe_text(parsed_query.get("contract")).upper()
    period_month = _safe_text(parsed_query.get("period_month")) or _extract_target_month(question) or ""
    if not contract or not period_month:
        return None

    indicator_result = compute_monthly_indicators(records, contract, period_month)
    if not indicator_result.get("ok"):
        payload = {
            "查询类型": "技术面月度分析",
            "状态": "无可用数据",
            "合约代码": contract,
            "分析区间": period_month,
            "原因": _safe_text(indicator_result.get("reason")),
        }
        return {
            "answer": json.dumps(payload, ensure_ascii=False, indent=2),
            "evidence": {"text_hits": [], "entity_hits": [], "graph_hits": []},
        }

    reasoner_out = _build_reasoner_technical_analysis(
        question,
        indicator_result,
        router,
        timeout_seconds,
        soul_prompt=soul_prompt,
    )

    payload = {
        "查询类型": "技术面月度分析",
        "状态": "命中",
        "合约代码": indicator_result.get("contract"),
        "分析区间": indicator_result.get("month"),
        "交易日数量": indicator_result.get("trading_days"),
        "区间涨跌幅(%)": indicator_result.get("month_change_pct"),
        "指标快照": indicator_result.get("snapshot"),
        "Reasoner分析": reasoner_out,
    }
    return {
        "answer": json.dumps(payload, ensure_ascii=False, indent=2),
        "evidence": {
            "text_hits": [{"text": json.dumps(indicator_result, ensure_ascii=False)}],
            "entity_hits": [],
            "graph_hits": [
                {
                    "subject": indicator_result.get("contract"),
                    "predicate": "分析区间",
                    "object": indicator_result.get("month"),
                    "time": indicator_result.get("month_last_date"),
                }
            ],
        },
    }


def _build_structured_tkg_answer(
    question: str,
    records: list[dict[str, Any]],
    router: Any,
    timeout_seconds: int,
    parsed_query: dict[str, str] | None = None,
    soul_prompt: str = "",
) -> dict[str, Any] | None:
    parsed_query = parsed_query or {}
    llm_intent = _safe_text(parsed_query.get("intent")).lower()
    llm_target_date = _safe_text(parsed_query.get("trade_date"))
    llm_contract = _safe_text(parsed_query.get("contract")).lower()
    llm_commodity = _safe_text(parsed_query.get("commodity"))
    llm_query_type = _safe_text(parsed_query.get("query_type")).lower()

    # Intent understanding must come from LLM parsing; no keyword trigger fallback here.
    if llm_intent != "tkg":
        return None
    if llm_query_type not in {"price", "trend"}:
        return None

    target_date = llm_target_date
    target_year = target_date[:4] if len(target_date) >= 4 else ""
    contracts = {llm_contract} if llm_contract else set()

    if not target_date and not contracts and not llm_commodity:
        return None

    scoped = records
    if llm_commodity:
        scoped = [r for r in scoped if _safe_text(r.get("商品名称")) == llm_commodity]
    elif "鸡蛋" in question:
        scoped = [r for r in scoped if _safe_text(r.get("商品名称")) == "鸡蛋"]
    if target_year:
        scoped = [r for r in scoped if _normalize_trade_date_compact(_safe_text(r.get("交易日期"))).startswith(target_year)]
    if contracts:
        scoped = [r for r in scoped if _normalize_contract_code(_safe_text(r.get("合约代码") or r.get("合约名称"))).lower() in contracts]

    if not scoped:
        return None

    if target_date:
        day_rows = [r for r in scoped if _normalize_trade_date_compact(_safe_text(r.get("交易日期"))) == target_date]
        if not day_rows:
            all_dates = sorted({_normalize_trade_date_compact(_safe_text(r.get("交易日期"))) for r in scoped})
            prev_dates = [d for d in all_dates if d < target_date]
            next_dates = [d for d in all_dates if d > target_date]
            payload = {
                "查询类型": "TKG结构化日期查询",
                "目标日期": _normalize_trade_date(target_date),
                "状态": "目标日期无交易记录",
                "前一交易日": _normalize_trade_date(prev_dates[-1]) if prev_dates else None,
                "后一交易日": _normalize_trade_date(next_dates[0]) if next_dates else None,
            }
            return {
                "answer": json.dumps(payload, ensure_ascii=False, indent=2),
                "evidence": {"text_hits": [], "entity_hits": [], "graph_hits": []},
            }

        day_rows_sorted = sorted(day_rows, key=lambda r: (_to_float(r.get("成交量")) or 0), reverse=True)
        selected = day_rows_sorted[:5]
        tkg_records = [_build_tkg_record(r) for r in selected]

        trend_analysis = _build_llm_trend_analysis(
            question=question,
            tkg_records=tkg_records,
            router=router,
            timeout_seconds=timeout_seconds,
            soul_prompt=soul_prompt,
        )

        payload = {
            "查询类型": "TKG结构化日期查询",
            "目标日期": _normalize_trade_date(target_date),
            "状态": "命中",
            "返回条数": len(tkg_records),
            "字段标准": TKG_FIELDS,
            "结构化数据": tkg_records,
            "趋势分析": trend_analysis,
        }

        graph_hits = []
        for r in tkg_records[:2]:
            graph_hits.append({"subject": r.get("合约代码"), "predicate": "收盘价", "object": r.get("收盘价"), "time": r.get("交易日期")})
        return {
            "answer": json.dumps(payload, ensure_ascii=False, indent=2),
            "evidence": {"text_hits": [{"text": json.dumps(x, ensure_ascii=False)} for x in tkg_records[:3]], "entity_hits": [], "graph_hits": graph_hits},
        }

    return None


def _build_trend_context(question: str, records: list[dict[str, Any]]) -> list[str]:
    if not records:
        return ["[TREND] 无可用记录"]

    target_year = _extract_target_year(question)
    target_month_range = _extract_target_month_range(question)
    target_contracts = set(_extract_contract_tokens(question))

    scoped = records
    if target_year:
        scoped = [r for r in scoped if _safe_text(r.get("交易日期")).startswith(target_year)]
    if target_month_range:
        start_month, end_month = target_month_range
        filtered_by_month_range = []
        for r in scoped:
            d = _normalize_trade_date_compact(_safe_text(r.get("交易日期")))
            if len(d) >= 6:
                m = d[:6]
                if start_month <= m <= end_month:
                    filtered_by_month_range.append(r)
        if filtered_by_month_range:
            scoped = filtered_by_month_range
    if target_contracts:
        scoped = [r for r in scoped if _safe_text(r.get("合约名称")).lower() in target_contracts]

    if not scoped:
        return ["[TREND] 当前过滤条件下没有可用交易记录"]

    by_contract: dict[str, list[dict[str, Any]]] = {}
    for row in scoped:
        contract = _safe_text(row.get("合约名称")).lower()
        if not contract:
            continue
        by_contract.setdefault(contract, []).append(row)

    date_values = sorted({_safe_text(r.get("交易日期")) for r in scoped if _safe_text(r.get("交易日期"))})
    trend_lines = [
        (
            "[TREND] 覆盖范围: "
            f"rows={len(scoped)}, contracts={len(by_contract)}, "
            f"date_range={date_values[0] if date_values else 'n/a'}~{date_values[-1] if date_values else 'n/a'}"
        )
    ]

    ranked_contracts = sorted(by_contract.items(), key=lambda kv: len(kv[1]), reverse=True)[:6]
    for contract, rows in ranked_contracts:
        rows_sorted = sorted(rows, key=lambda r: _safe_text(r.get("交易日期")))
        open_vals = [_to_float(r.get("开盘价")) for r in rows_sorted]
        high_vals = [_to_float(r.get("最高价")) for r in rows_sorted]
        low_vals = [_to_float(r.get("最低价")) for r in rows_sorted]
        closes = [_to_float(r.get("收盘价")) for r in rows_sorted]
        settles = [_to_float(r.get("结算价")) for r in rows_sorted]
        volumes = [_to_float(r.get("成交量")) for r in rows_sorted]
        open_interests = [_to_float(r.get("持仓量")) for r in rows_sorted]

        open_vals = [x for x in open_vals if x is not None]
        high_vals = [x for x in high_vals if x is not None]
        low_vals = [x for x in low_vals if x is not None]
        closes = [x for x in closes if x is not None]
        settles = [x for x in settles if x is not None]
        volumes = [x for x in volumes if x is not None]
        open_interests = [x for x in open_interests if x is not None]

        close_change = 0.0
        if len(closes) >= 2:
            close_change = closes[-1] - closes[0]

        avg_volume = sum(volumes) / len(volumes) if volumes else 0.0
        oi_change = (open_interests[-1] - open_interests[0]) if len(open_interests) >= 2 else 0.0

        trend_lines.append(
            (
                f"[TREND] {contract}: samples={len(rows_sorted)}, "
                f"close_change={close_change:.2f}, avg_volume={avg_volume:.2f}, oi_change={oi_change:.2f}"
            )
        )
        trend_lines.append(
            (
                f"[TREND_DATA] {contract}: "
                f"open={len(open_vals)}/{len(rows_sorted)}, high={len(high_vals)}/{len(rows_sorted)}, "
                f"low={len(low_vals)}/{len(rows_sorted)}, close={len(closes)}/{len(rows_sorted)}, "
                f"settle={len(settles)}/{len(rows_sorted)}, vol={len(volumes)}/{len(rows_sorted)}, "
                f"oi={len(open_interests)}/{len(rows_sorted)}"
            )
        )

        sample_rows: list[dict[str, Any]] = []
        if rows_sorted:
            sample_rows.append(rows_sorted[0])
        if len(rows_sorted) >= 3:
            sample_rows.append(rows_sorted[len(rows_sorted) // 2])
        if len(rows_sorted) >= 2:
            sample_rows.append(rows_sorted[-1])

        seen_dates: set[str] = set()
        for r in sample_rows:
            d = _normalize_trade_date_compact(_safe_text(r.get("交易日期")))
            if not d or d in seen_dates:
                continue
            seen_dates.add(d)
            trend_lines.append(
                (
                    f"[TREND_CANDLE] {contract} {d}: "
                    f"open={_safe_text(r.get('开盘价'))}, high={_safe_text(r.get('最高价'))}, "
                    f"low={_safe_text(r.get('最低价'))}, close={_safe_text(r.get('收盘价'))}, "
                    f"settle={_safe_text(r.get('结算价'))}, vol={_safe_text(r.get('成交量'))}, "
                    f"oi={_safe_text(r.get('持仓量'))}"
                )
            )

    return trend_lines


def _hybrid_retrieve(
    question: str,
    quadruples: list[dict[str, Any]],
    embedding_index: dict[str, Any],
    router: Any,
    top_k: int = 5,
) -> dict[str, Any]:
    backend = _safe_text(embedding_index.get("embedding_backend"))
    model = _safe_text(embedding_index.get("embedding_model"))
    if not model and backend.startswith("fastembed:"):
        model = backend.split(":", 1)[1]
    if not model and backend.startswith("remote:"):
        model = backend.split(":", 1)[1]
    if not model:
        model = os.getenv("TG_RAG_LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")

    query_vec: list[float] = []
    if backend.startswith("remote:"):
        qvec = _remote_embeddings(router, [question], model)
        if qvec:
            query_vec = qvec[0]
    if not query_vec:
        qvec = _local_embeddings([question], model)
        if qvec:
            query_vec = qvec[0]

    if not query_vec:
        # No embedding available, keep ranking deterministic via token/date boosts only.
        query_vec = [0.0]
    target_year = _extract_target_year(question)
    target_month = _extract_target_month(question)
    target_month_compact = ""
    if target_month:
        target_month_compact = target_month.replace("-", "")
    target_date = _extract_target_date(question)
    target_contracts = set(_extract_contract_tokens(question))

    text_items = embedding_index.get("text_items") or []
    entity_items = embedding_index.get("entity_items") or []
    candidate_text_items = text_items

    # Stage-1 exact filtering: when query contains date/contract anchors,
    # narrow candidates first, then apply semantic ranking inside candidates.
    if target_date or target_contracts:
        filtered: list[dict[str, Any]] = []
        for item in text_items:
            meta = item.get("meta") or {}
            date_compact = _normalize_trade_date_compact(_safe_text(meta.get("date")))
            contract = _safe_text(meta.get("contract")).lower()
            if target_date and date_compact != target_date:
                continue
            if target_contracts and contract not in target_contracts:
                continue
            filtered.append(item)
        if filtered:
            candidate_text_items = filtered

    def text_score(item: dict[str, Any]) -> float:
        vec = item.get("vector") or []
        score = _cosine(query_vec, vec) if len(query_vec) == len(vec) else 0.0
        text = _safe_text(item.get("text"))
        meta = item.get("meta") or {}
        date = _safe_text(meta.get("date"))
        contract = _safe_text(meta.get("contract")).lower()
        if target_year:
            if date.startswith(target_year):
                score += 1.2
            yy = target_year[-2:]
            if contract.startswith(f"jd{yy}"):
                score += 0.8
        for tok in _keyword_tokens(question):
            if tok.lower() in text.lower():
                score += 0.15
        return score

    text_ranked = sorted(candidate_text_items, key=text_score, reverse=True)[:top_k]

    if target_month_compact:
        month_filtered = []
        for item in text_ranked:
            meta = item.get("meta") or {}
            date_compact = _normalize_trade_date_compact(_safe_text(meta.get("date")))
            if date_compact.startswith(target_month_compact):
                month_filtered.append(item)
        text_ranked = month_filtered

    entity_ranked = sorted(
        entity_items,
        key=lambda x: _cosine(query_vec, x.get("vector") or []) if len(query_vec) == len(x.get("vector") or []) else 0.0,
        reverse=True,
    )[: max(3, top_k // 2)]

    tokens = _keyword_tokens(question)

    def graph_score(q: dict[str, Any]) -> float:
        joined = " ".join([
            _safe_text(q.get("subject")),
            _safe_text(q.get("predicate")),
            _safe_text(q.get("object")),
            _safe_text(q.get("time")),
        ]).lower()
        score = 0.0
        time_text = _safe_text(q.get("time"))
        subject = _safe_text(q.get("subject")).lower()
        obj = _safe_text(q.get("object")).lower()
        if target_year:
            if time_text.startswith(target_year):
                score += 1.5
            yy = target_year[-2:]
            if subject.startswith(f"jd{yy}") or obj.startswith(f"jd{yy}"):
                score += 1.0
        for tok in tokens:
            if tok.lower() in joined:
                score += 0.2
        return score

    candidate_quads = quadruples
    if target_date or target_contracts:
        scoped: list[dict[str, Any]] = []
        for q in quadruples:
            time_compact = _normalize_trade_date_compact(_safe_text(q.get("time")))
            subject = _safe_text(q.get("subject")).lower()
            obj = _safe_text(q.get("object")).lower()
            if target_date and time_compact != target_date:
                continue
            if target_contracts and not (subject in target_contracts or obj in target_contracts):
                continue
            scoped.append(q)
        if scoped:
            candidate_quads = scoped

    graph_ranked = sorted(candidate_quads, key=graph_score, reverse=True)[:top_k]

    if target_month_compact:
        month_filtered_graph = []
        for item in graph_ranked:
            time_compact = _normalize_trade_date_compact(_safe_text(item.get("time")))
            if time_compact.startswith(target_month_compact):
                month_filtered_graph.append(item)
        graph_ranked = month_filtered_graph

    return {
        "text_hits": text_ranked,
        "entity_hits": entity_ranked,
        "graph_hits": graph_ranked,
    }


def _neo4j_retrieve(
    question: str,
    parsed_query: dict[str, str] | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    parsed_query = parsed_query or {}

    uri = os.getenv("NEO4J_URI", "").strip()
    user = os.getenv("NEO4J_USER", "").strip()
    password = os.getenv("NEO4J_PASSWORD", "").strip()
    if not uri or not user or not password:
        return {
            "error": "NEO4J_* not configured",
            "text_hits": [],
            "entity_hits": [],
            "graph_hits": [],
        }

    try:
        from neo4j import GraphDatabase
    except Exception as exc:
        return {
            "error": f"neo4j driver missing: {exc}",
            "text_hits": [],
            "entity_hits": [],
            "graph_hits": [],
        }

    llm_contract = _normalize_contract_code(_safe_text(parsed_query.get("contract"))).lower()
    target_contracts = {llm_contract} if llm_contract else set(_extract_contract_tokens(question))
    target_date_compact = _safe_text(parsed_query.get("trade_date")) or (_extract_target_date(question) or "")
    target_year = _extract_target_year(question) or ""

    llm_month = _safe_text(parsed_query.get("period_month"))
    target_month = llm_month if llm_month else (_extract_target_month(question) or "")
    month_range = _extract_target_month_range(question)

    commodity = _safe_text(parsed_query.get("commodity"))
    if not commodity and "鸡蛋" in question:
        commodity = "鸡蛋"

    target_date = _normalize_trade_date(target_date_compact) if target_date_compact else ""
    start_month = month_range[0][:4] + "-" + month_range[0][4:6] if month_range else ""
    end_month = month_range[1][:4] + "-" + month_range[1][4:6] if month_range else ""

    query = (
        "MATCH (commodity:Commodity)-[:HAS_CONTRACT]->(contract:Contract)-[:HAS_KLINE]->(kline:KlineMetric)-[:ON_DATE]->(day:TradingDay) "
        "WITH commodity, contract, kline, toString(day.date) AS trade_date "
        "WHERE ($commodity = '' OR commodity.name = $commodity) "
        "  AND ($target_date = '' OR trade_date = $target_date) "
        "  AND ($target_month = '' OR trade_date STARTS WITH $target_month) "
        "  AND ($target_year = '' OR trade_date STARTS WITH $target_year) "
        "  AND ($start_month = '' OR substring(trade_date, 0, 7) >= $start_month) "
        "  AND ($end_month = '' OR substring(trade_date, 0, 7) <= $end_month) "
        "  AND ($contracts_empty OR toLower(contract.code) IN $contracts) "
        "RETURN commodity.name AS commodity, contract.code AS contract_code, trade_date, "
        "kline.open AS open, kline.high AS high, kline.low AS low, kline.close AS close, "
        "kline.settle AS settle, kline.volume AS volume, kline.open_interest AS open_interest "
        "ORDER BY trade_date DESC "
        "LIMIT $limit"
    )

    params = {
        "commodity": commodity,
        "target_date": target_date,
        "target_month": target_month,
        "target_year": target_year,
        "start_month": start_month,
        "end_month": end_month,
        "contracts_empty": not bool(target_contracts),
        "contracts": sorted(target_contracts),
        "limit": max(20, top_k * 10),
    }

    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        with driver.session() as session:
            rows = session.run(query, **params).data()
        driver.close()
    except Exception as exc:
        return {
            "error": f"neo4j query failed: {exc}",
            "text_hits": [],
            "entity_hits": [],
            "graph_hits": [],
        }

    tokens = [t.lower() for t in _keyword_tokens(question)]

    def row_score(row: dict[str, Any]) -> float:
        score = 0.0
        contract = _safe_text(row.get("contract_code")).lower()
        trade_date = _safe_text(row.get("trade_date"))
        joined = " ".join([
            _safe_text(row.get("commodity")),
            contract,
            trade_date,
            _safe_text(row.get("open")),
            _safe_text(row.get("high")),
            _safe_text(row.get("low")),
            _safe_text(row.get("close")),
            _safe_text(row.get("settle")),
            _safe_text(row.get("volume")),
            _safe_text(row.get("open_interest")),
        ]).lower()

        if target_date and trade_date == target_date:
            score += 3.0
        if target_month and trade_date.startswith(target_month):
            score += 2.0
        if target_year and trade_date.startswith(target_year):
            score += 1.2
        if target_contracts and contract in target_contracts:
            score += 2.0
        for tok in tokens:
            if tok in joined:
                score += 0.15
        return score

    ranked = sorted(rows, key=row_score, reverse=True)[:top_k]

    text_hits: list[dict[str, Any]] = []
    graph_hits: list[dict[str, Any]] = []
    entity_names: set[str] = set()

    for row in ranked:
        commodity_name = _safe_text(row.get("commodity"))
        contract_code = _safe_text(row.get("contract_code")).lower()
        trade_date = _safe_text(row.get("trade_date"))
        trade_date_compact = _normalize_trade_date_compact(trade_date)
        open_val = row.get("open")
        high_val = row.get("high")
        low_val = row.get("low")
        close_val = row.get("close")
        settle_val = row.get("settle")
        volume_val = row.get("volume")
        oi_val = row.get("open_interest")

        entity_names.add(contract_code)
        entity_names.add(commodity_name)

        text_hits.append(
            {
                "text": (
                    f"交易日期={trade_date_compact} | 商品名称={commodity_name} | 合约代码={contract_code} | "
                    f"开盘价={open_val} | 最高价={high_val} | 最低价={low_val} | 收盘价={close_val} | "
                    f"结算价={settle_val} | 成交量={volume_val} | 持仓量={oi_val}"
                ),
                "meta": {
                    "date": trade_date_compact,
                    "contract": contract_code,
                    "commodity": commodity_name,
                    "source": "neo4j",
                },
            }
        )

        graph_hits.append(
            {
                "subject": contract_code,
                "predicate": "收盘价",
                "object": _safe_text(close_val),
                "time": trade_date_compact,
            }
        )

    entity_hits = [{"entity": x, "source": "neo4j"} for x in sorted(entity_names) if x][: max(3, top_k // 2)]

    return {
        "error": "",
        "text_hits": text_hits,
        "entity_hits": entity_hits,
        "graph_hits": graph_hits,
    }


_JBM_VECTOR_CACHE: dict[str, Any] | None = None


def _load_jbm_vector_store(root: Path) -> dict[str, Any] | None:
    global _JBM_VECTOR_CACHE
    if _JBM_VECTOR_CACHE is not None:
        return _JBM_VECTOR_CACHE

    path = root / "data" / "JD-JBM" / "vector_store.json"
    if not path.exists():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and isinstance(obj.get("items"), list):
            _JBM_VECTOR_CACHE = obj
            return obj
    except Exception:
        return None
    return None


def _jbm_rag_retrieve(
    root: Path,
    question: str,
    parsed_query: dict[str, str] | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    parsed_query = parsed_query or {}

    store = _load_jbm_vector_store(root)
    if not store:
        return {"error": "JD-JBM vector_store.json not found", "rag_hits": []}

    items = store.get("items") or []
    if not items:
        return {"error": "JD-JBM vector_store is empty", "rag_hits": []}

    backend = _safe_text(store.get("embedding_backend"))
    model = ""
    if backend.startswith("fastembed:"):
        model = backend.split(":", 1)[1]
    if not model:
        model = os.getenv("TG_RAG_LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")

    qvecs = _local_embeddings([question], model)
    if not qvecs:
        return {"error": f"RAG query embedding failed with model={model}", "rag_hits": []}
    query_vec = qvecs[0]

    llm_contract = _normalize_contract_code(_safe_text(parsed_query.get("contract"))).lower()
    target_contracts = {llm_contract} if llm_contract else set(_extract_contract_tokens(question))
    target_date = _safe_text(parsed_query.get("trade_date")) or (_extract_target_date(question) or "")
    target_year = _extract_target_year(question) or ""
    target_month = _safe_text(parsed_query.get("period_month")) or (_extract_target_month(question) or "")

    tokens = [t.lower() for t in _keyword_tokens(question)]

    def rag_score(it: dict[str, Any]) -> float:
        vec = it.get("vector") or []
        score = _cosine(query_vec, vec) if len(query_vec) == len(vec) else 0.0

        content = _safe_text(it.get("content"))
        md = it.get("metadata") if isinstance(it.get("metadata"), dict) else {}
        time_text = _safe_text(md.get("time"))

        if target_year and time_text.startswith(target_year):
            score += 0.4
        if target_month and time_text.startswith(target_month):
            score += 0.6
        if target_date and target_date[:6] and time_text.startswith(f"{target_date[:4]}-{target_date[4:6]}"):
            score += 0.6

        lower_content = content.lower()
        for c in target_contracts:
            if c and c in lower_content:
                score += 0.35
        for tok in tokens:
            if tok in lower_content:
                score += 0.06
        return score

    ranked = sorted(
        [it for it in items if isinstance(it, dict)],
        key=rag_score,
        reverse=True,
    )[:top_k]

    rag_hits: list[dict[str, Any]] = []
    for it in ranked:
        rag_hits.append(
            {
                "unit_id": it.get("unit_id"),
                "content": _safe_text(it.get("content")),
                "metadata": it.get("metadata") if isinstance(it.get("metadata"), dict) else {},
                "score": round(float(rag_score(it)), 4),
                "source": "JD-JBM",
            }
        )

    return {"error": "", "rag_hits": rag_hits}


def run_tg_rag_pipeline(
    root: Path,
    router: Any,
    timeout_seconds: int,
    max_records: int | None = None,
    progress_hook: Any | None = None,
) -> dict[str, Any]:
    # 端到端离线构建流程：合并 -> 规则四元组 -> Reasoner 四元组 -> Neo4j -> 向量索引。
    extracted_dir = root / "data" / "extracted"
    tg_dir = root / "data" / "tg_rag"
    tg_dir.mkdir(parents=True, exist_ok=True)

    if progress_hook:
        progress_hook("阶段 1/5: 合并抽取结果")
    merged_path = tg_dir / "merged_records.json"
    merged = merge_extract_jsons(extracted_dir, merged_path, max_records=max_records)
    records = merged.get("records") or []
    if progress_hook:
        progress_hook(f"阶段 1/5 完成: merged_records={len(records)}")

    if progress_hook:
        progress_hook("阶段 2/5: 规则四元组构建")
    rule_quadruples: list[dict[str, Any]] = []
    for row in records:
        rule_quadruples.extend(_build_rule_quadruples(row))
    if progress_hook:
        progress_hook(f"阶段 2/5 完成: rule_quadruples={len(rule_quadruples)}")

    reasoner_max_rows = int(os.getenv("TG_RAG_REASONER_MAX_ROWS", "24"))
    reasoner_batch_size = int(os.getenv("TG_RAG_REASONER_BATCH_SIZE", "8"))

    if progress_hook:
        progress_hook("阶段 3/5: Reasoner四元组抽取")
    reasoner_quadruples = extract_reasoner_quadruples(
        router,
        records,
        timeout_seconds=timeout_seconds,
        max_rows=min(max(0, reasoner_max_rows), len(records)),
        batch_size=max(1, reasoner_batch_size),
    )
    if progress_hook:
        progress_hook(f"阶段 3/5 完成: reasoner_quadruples={len(reasoner_quadruples)}")

    all_quadruples = _dedupe_quadruples(rule_quadruples + reasoner_quadruples)
    quadruple_path = tg_dir / "quadruples.json"
    quadruple_path.write_text(json.dumps(all_quadruples, ensure_ascii=False), encoding="utf-8")

    if progress_hook:
        progress_hook("阶段 4/5: Neo4j图谱入库")
    neo4j_status = upsert_neo4j(records, progress_hook=progress_hook)
    if progress_hook:
        progress_hook(f"阶段 4/5 完成: neo4j_written={neo4j_status.get('written')}")

    if progress_hook:
        progress_hook("阶段 5/5: 双向量索引构建")
    embedding_path = tg_dir / "embedding_index.json"
    embedding_index = build_dual_embedding_index(router, records, all_quadruples, embedding_path)
    if progress_hook:
        progress_hook(
            "阶段 5/5 完成: "
            f"text_vectors={embedding_index.get('text_count')}, entity_vectors={embedding_index.get('entity_count')}"
        )

    status = {
        "merged_records": len(records),
        "quadruples_rule": len(_dedupe_quadruples(rule_quadruples)),
        "quadruples_reasoner": len(reasoner_quadruples),
        "quadruples_total": len(all_quadruples),
        "neo4j": neo4j_status,
        "embedding_backend": embedding_index.get("embedding_backend"),
        "text_vectors": embedding_index.get("text_count"),
        "entity_vectors": embedding_index.get("entity_count"),
        "files": {
            "merged": str(merged_path),
            "quadruples": str(quadruple_path),
            "embeddings": str(embedding_path),
        },
    }

    summary_path = tg_dir / "run_summary.json"
    summary_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    return status


def get_tg_rag_status(root: Path) -> dict[str, Any]:
    # 读取最近一次构建摘要，供终端 /tgrag_status 直接展示。
    tg_dir = root / "data" / "tg_rag"
    summary_path = tg_dir / "run_summary.json"
    if not summary_path.exists():
        return {"ready": False, "reason": "run_summary.json not found"}
    return {"ready": True, **json.loads(summary_path.read_text(encoding="utf-8"))}


def get_tg_rag_coverage(root: Path) -> dict[str, Any]:
    # 输出覆盖度统计（年份、来源、合约分布、日期范围），用于检查数据完整性。
    merged_path = root / "data" / "tg_rag" / "merged_records.json"
    if not merged_path.exists():
        return {"ready": False, "reason": "merged_records.json not found"}

    payload = json.loads(merged_path.read_text(encoding="utf-8"))
    records = payload.get("records") or []
    if not records:
        return {
            "ready": True,
            "record_count": 0,
            "year_distribution": {},
            "top_contracts": [],
            "date_range": {"start": None, "end": None},
        }

    by_year = Counter()
    by_source = Counter()
    by_contract = Counter()
    dates: list[str] = []

    for row in records:
        date = _safe_text(row.get("交易日期"))
        source = _safe_text(row.get("_source_file"))
        contract = _safe_text(row.get("合约名称")).lower()
        if date:
            dates.append(date)
            by_year[date[:4]] += 1
        if source:
            by_source[source] += 1
        if contract:
            by_contract[contract] += 1

    date_start = min(dates) if dates else None
    date_end = max(dates) if dates else None

    return {
        "ready": True,
        "record_count": len(records),
        "year_distribution": dict(sorted(by_year.items())),
        "source_distribution": dict(sorted(by_source.items())),
        "unique_contracts": len(by_contract),
        "top_contracts": by_contract.most_common(20),
        "date_range": {"start": date_start, "end": date_end},
    }


def sync_neo4j_from_local_graph(root: Path) -> dict[str, Any]:
    # 将本地 merged_records 写入 Neo4j 后，回读基础图统计做健康检查。
    merged_path = root / "data" / "tg_rag" / "merged_records.json"
    if not merged_path.exists():
        return {"ready": False, "reason": "merged_records.json not found, run /tgrag_run first"}

    merged = json.loads(merged_path.read_text(encoding="utf-8"))
    records = merged.get("records") or []
    write_status = upsert_neo4j(records)

    if not write_status.get("enabled"):
        return {"ready": False, "write": write_status, "stats": None}

    uri = os.getenv("NEO4J_URI", "").strip()
    user = os.getenv("NEO4J_USER", "").strip()
    password = os.getenv("NEO4J_PASSWORD", "").strip()

    try:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(uri, auth=(user, password))
        with driver.session() as session:
            entity_count = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            relation_count = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
            sample = session.run(
                "MATCH (c:Commodity)-[:HAS_CONTRACT]->(ct:Contract)-[r:HAS_KLINE]->(k:KlineMetric)-[:ON_DATE]->(d:TradingDay) "
                "RETURN c.name AS commodity, ct.code AS contract, d.date AS day, k.close AS close, r.date AS rel_date "
                "LIMIT 5"
            ).data()
        driver.close()
        return {
            "ready": True,
            "write": write_status,
            "stats": {
                "entity_count": int(entity_count),
                "relation_count": int(relation_count),
                "sample_relations": sample,
            },
        }
    except Exception as exc:
        return {"ready": False, "write": write_status, "stats": None, "reason": f"neo4j query failed: {exc}"}


def export_local_graph_html(root: Path, max_edges: int = 800) -> dict[str, Any]:
    # 本地可视化导出：把四元组转成 vis-network HTML，便于无数据库环境下巡检关系。
    quadruple_path = root / "data" / "tg_rag" / "quadruples.json"
    if not quadruple_path.exists():
        return {"ready": False, "reason": "quadruples.json not found, run /tgrag_run first"}

    quadruples = json.loads(quadruple_path.read_text(encoding="utf-8"))
    rows = [q for q in quadruples if isinstance(q, dict)]
    if not rows:
        return {"ready": False, "reason": "quadruples.json is empty"}

    if max_edges <= 0:
        max_edges = 1
    selected = rows[:max_edges]

    node_id_by_name: dict[str, int] = {}
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    def ensure_node(name: str) -> int:
        key = _safe_text(name)
        if key in node_id_by_name:
            return node_id_by_name[key]
        nid = len(node_id_by_name) + 1
        node_id_by_name[key] = nid
        nodes.append({"id": nid, "label": key})
        return nid

    for q in selected:
        subject = _safe_text(q.get("subject"))
        predicate = _safe_text(q.get("predicate"))
        obj = _safe_text(q.get("object"))
        time = _safe_text(q.get("time"))
        if not subject or not predicate or not obj:
            continue
        sid = ensure_node(subject)
        oid = ensure_node(obj)
        edges.append(
            {
                "from": sid,
                "to": oid,
                "label": predicate,
                "title": f"time={time}",
                "arrows": "to",
            }
        )

    html = f"""<!doctype html>
<html lang=\"zh-CN\">
<head>
    <meta charset=\"UTF-8\" />
    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />
    <title>TG-RAG Graph Viewer</title>
    <script src=\"https://unpkg.com/vis-network/standalone/umd/vis-network.min.js\"></script>
    <style>
        body {{ margin: 0; font-family: Consolas, Menlo, monospace; background: #0d1117; color: #e6edf3; }}
        #top {{ padding: 10px 14px; border-bottom: 1px solid #30363d; }}
        #graph {{ width: 100vw; height: calc(100vh - 58px); }}
        .meta {{ opacity: 0.85; font-size: 13px; }}
    </style>
</head>
<body>
    <div id=\"top\">
        <div><strong>TG-RAG Local Graph</strong></div>
        <div class=\"meta\">nodes={len(nodes)} | edges={len(edges)} | source=data/tg_rag/quadruples.json</div>
    </div>
    <div id=\"graph\"></div>
    <script>
        const nodes = new vis.DataSet({json.dumps(nodes, ensure_ascii=False)});
        const edges = new vis.DataSet({json.dumps(edges, ensure_ascii=False)});
        const container = document.getElementById('graph');
        const data = {{ nodes, edges }};
        const options = {{
            nodes: {{
                shape: 'dot', size: 12,
                color: {{ background: '#58a6ff', border: '#1f6feb' }},
                font: {{ color: '#e6edf3', size: 12 }}
            }},
            edges: {{
                color: {{ color: '#8b949e' }},
                font: {{ color: '#c9d1d9', size: 10, align: 'middle' }},
                smooth: true
            }},
            physics: {{ stabilization: false, barnesHut: {{ springLength: 120 }} }},
            interaction: {{ hover: true, tooltipDelay: 120 }}
        }};
        new vis.Network(container, data, options);
    </script>
</body>
</html>
"""

    out_path = root / "data" / "tg_rag" / "graph_view.html"
    out_path.write_text(html, encoding="utf-8")
    return {
        "ready": True,
        "output": str(out_path),
        "nodes": len(nodes),
        "edges": len(edges),
    }


def export_neo4j_chinese_json(root: Path, max_records: int = 2000) -> dict[str, Any]:
    # Neo4j 关系导出为中文字段 JSON，便于业务方直接查看与二次处理。
    uri = os.getenv("NEO4J_URI", "").strip()
    user = os.getenv("NEO4J_USER", "").strip()
    password = os.getenv("NEO4J_PASSWORD", "").strip()
    if not uri or not user or not password:
        return {"ready": False, "reason": "NEO4J_* not configured"}

    try:
        from neo4j import GraphDatabase
    except Exception as exc:
        return {"ready": False, "reason": f"neo4j driver missing: {exc}"}

    if max_records <= 0:
        max_records = 1

    query = (
        "MATCH (commodity:Commodity)-[:HAS_CONTRACT]->(contract:Contract)-[:HAS_KLINE]->(kline:KlineMetric)-[:ON_DATE]->(day:TradingDay) "
        "RETURN commodity.name AS commodity, contract.code AS contract_code, day.date AS trade_date, "
        "kline.open AS open, kline.high AS high, kline.low AS low, kline.close AS close, "
        "kline.prev_settle AS prev_settle, kline.settle AS settle, kline.change AS change, kline.change1 AS change1, "
        "kline.volume AS volume, kline.open_interest AS open_interest, kline.open_interest_change AS open_interest_change, "
        "kline.turnover AS turnover, kline.source_file AS source_file "
        "ORDER BY trade_date, contract_code "
        "LIMIT $limit"
    )

    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        with driver.session() as session:
            rows = session.run(query, limit=max_records).data()
            entity_count = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            relation_count = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
        driver.close()
    except Exception as exc:
        return {"ready": False, "reason": f"neo4j query failed: {exc}"}

    records_cn: list[dict[str, Any]] = []
    for row in rows:
        records_cn.append(
            {
                "商品名称": _safe_text(row.get("commodity")),
                "合约代码": _safe_text(row.get("contract_code")),
                "交易日期": _safe_text(row.get("trade_date")),
                "开盘价": row.get("open"),
                "最高价": row.get("high"),
                "最低价": row.get("low"),
                "收盘价": row.get("close"),
                "前结算价": row.get("prev_settle"),
                "结算价": row.get("settle"),
                "涨跌": row.get("change"),
                "涨跌1": row.get("change1"),
                "成交量": row.get("volume"),
                "持仓量": row.get("open_interest"),
                "持仓变化": row.get("open_interest_change"),
                "成交额": row.get("turnover"),
                "来源文件": _safe_text(row.get("source_file")),
            }
        )

    payload = {
        "导出说明": "Neo4j TKG 结构化导出（中文字段）",
        "统计": {
            "实体总数": int(entity_count),
            "关系总数": int(relation_count),
            "本次导出关系数": len(records_cn),
            "导出上限": int(max_records),
        },
        "关系数据": records_cn,
    }

    out_path = root / "data" / "tg_rag" / "neo4j_dump_zh.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "ready": True,
        "output": str(out_path),
        "exported": len(records_cn),
        "entity_count": int(entity_count),
        "relation_count": int(relation_count),
    }


def ask_tg_rag(root: Path, router: Any, question: str, timeout_seconds: int) -> dict[str, Any]:
    # 在线问答入口：优先技术面与结构化答案，失败再回退到图检索+生成。
    tg_dir = root / "data" / "tg_rag"
    merged_path = tg_dir / "merged_records.json"

    uri = os.getenv("NEO4J_URI", "").strip()
    user = os.getenv("NEO4J_USER", "").strip()
    password = os.getenv("NEO4J_PASSWORD", "").strip()
    if not uri or not user or not password:
        raise RuntimeError("Neo4j-only retrieval mode requires NEO4J_URI/NEO4J_USER/NEO4J_PASSWORD")

    merged_records = []
    if merged_path.exists():
        merged_obj = json.loads(merged_path.read_text(encoding="utf-8"))
        merged_records = merged_obj.get("records") or []

    soul_prompt = _load_soul_prompt(root)

    parsed_query = _semantic_parse_then_normalize_tkg_query(question, router, timeout_seconds)

    technical = _build_technical_analysis_answer(
        question=question,
        records=merged_records,
        parsed_query=parsed_query,
        router=router,
        timeout_seconds=timeout_seconds,
        soul_prompt=soul_prompt,
    )
    if technical:
        return {
            "question": question,
            "answer": technical["answer"],
            "evidence": technical["evidence"],
        }

    structured = _build_structured_tkg_answer(
        question,
        merged_records,
        router=router,
        timeout_seconds=timeout_seconds,
        parsed_query=parsed_query,
        soul_prompt=soul_prompt,
    )
    if structured:
        return {
            "question": question,
            "answer": structured["answer"],
            "evidence": structured["evidence"],
        }

    retrieved = _neo4j_retrieve(question, parsed_query=parsed_query, top_k=5)
    rag_retrieved = _jbm_rag_retrieve(root, question, parsed_query=parsed_query, top_k=5)

    context_lines: list[str] = []
    if _is_trend_query(question):
        context_lines.extend(_build_trend_context(question, merged_records))
    if _safe_text(retrieved.get("error")):
        context_lines.append(f"[NEO4J_ERROR] {_safe_text(retrieved.get('error'))}")
    if _safe_text(rag_retrieved.get("error")):
        context_lines.append(f"[RAG_ERROR] {_safe_text(rag_retrieved.get('error'))}")

    for item in retrieved["text_hits"][:5]:
        context_lines.append(f"[TEXT] {item.get('text')}")
    for item in retrieved["graph_hits"][:5]:
        context_lines.append(
            "[GRAPH] "
            f"{_safe_text(item.get('subject'))} -{_safe_text(item.get('predicate'))}-> "
            f"{_safe_text(item.get('object'))} @ {_safe_text(item.get('time'))}"
        )
    rag_hits = rag_retrieved.get("rag_hits") or []
    rag_take = 5 if _is_trend_query(question) else 3
    for item in rag_hits[:rag_take]:
        md = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        context_lines.append(
            "[RAG] "
            f"score={item.get('score')} | time={_safe_text(md.get('time'))} | "
            f"event={_safe_text(md.get('event_type'))} | content={_safe_text(item.get('content'))}"
        )

    answer = ""
    if router:
        prompt = (
            "你是交易分析助手。仅基于给定上下文回答，不要编造。"
            "图谱(Graph)证据用于技术指标与结构化事实，RAG证据用于趋势研判辅助。"
            "若检索的上下文包含相关行情数据（收盘价/开盘价/成交量等），即使不完整也据实回答，不要轻易说证据不足。\n"
            "若上下文出现 [TREND_DATA] 且字段覆盖为 x/x，禁止声称该字段缺失。"
            "若出现 [TREND_CANDLE]，可据此引用日线OHLC与量仓。\n"
            f"问题: {question}\n"
            f"上下文:\n{chr(10).join(context_lines)}"
        )
        system_content = soul_prompt if soul_prompt else None
        try:
            answer = call_llm(
                router,
                ModuleType.REASONING,
                ([{"role": "system", "content": system_content}] if system_content else [])
                + [{"role": "user", "content": prompt}],
                timeout_seconds=timeout_seconds,
                override_temperature=0.1,
            ).strip()
        except Exception:
            answer = ""

    if not answer:
        answer = "未调用到 LLM，已返回检索证据。"

    return {
        "question": question,
        "answer": answer,
        "evidence": {
            "text_hits": retrieved["text_hits"][:5],
            "entity_hits": retrieved["entity_hits"][:5],
            "graph_hits": retrieved["graph_hits"][:5],
            "rag_hits": rag_hits[:5],
        },
    }
