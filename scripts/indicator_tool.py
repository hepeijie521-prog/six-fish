from __future__ import annotations

from typing import Any


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    try:
        return float(text)
    except Exception:
        return None


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "nat"}:
        return ""
    return text


def _date_compact(value: Any) -> str:
    text = _safe_text(value)
    if len(text) == 8 and text.isdigit():
        return text
    text = text.replace("-", "").replace("/", "")
    if len(text) == 8 and text.isdigit():
        return text
    return ""


def _sma(values: list[float], period: int, idx: int) -> float | None:
    if idx + 1 < period:
        return None
    window = values[idx - period + 1 : idx + 1]
    return sum(window) / period


def _ema_series(values: list[float], period: int) -> list[float]:
    if not values:
        return []
    alpha = 2.0 / (period + 1.0)
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out


def _std(values: list[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return var ** 0.5


def _round(v: float | None, ndigits: int = 4) -> float | None:
    if v is None:
        return None
    return round(v, ndigits)


def compute_monthly_indicators(
    records: list[dict[str, Any]],
    contract_code: str,
    month: str,
) -> dict[str, Any]:
    """Compute MA/MACD/BOLL for one contract in one month.

    month format: YYYY-MM
    """
    contract_norm = _safe_text(contract_code).lower()
    month_compact = _safe_text(month).replace("-", "")
    if len(month_compact) != 6 or not month_compact.isdigit():
        return {"ok": False, "reason": "invalid month"}

    rows = []
    for row in records:
        code = _safe_text(row.get("合约代码") or row.get("合约名称")).lower()
        if code != contract_norm:
            continue
        d = _date_compact(row.get("交易日期"))
        if not d:
            continue
        c = _to_float(row.get("收盘价"))
        if c is None:
            continue
        rows.append(
            {
                "date": d,
                "close": c,
                "open": _to_float(row.get("开盘价")),
                "high": _to_float(row.get("最高价")),
                "low": _to_float(row.get("最低价")),
                "volume": _to_float(row.get("成交量")),
            }
        )

    if not rows:
        return {"ok": False, "reason": "no contract rows"}

    rows.sort(key=lambda x: x["date"])
    closes = [r["close"] for r in rows]

    ema12 = _ema_series(closes, 12)
    ema26 = _ema_series(closes, 26)
    diff = [a - b for a, b in zip(ema12, ema26)]
    dea = _ema_series(diff, 9)
    hist = [2 * (d - e) for d, e in zip(diff, dea)]

    month_rows = [r for r in rows if r["date"].startswith(month_compact)]
    if not month_rows:
        return {"ok": False, "reason": "no rows in month"}

    idx_by_date = {r["date"]: i for i, r in enumerate(rows)}
    last_date = month_rows[-1]["date"]
    last_idx = idx_by_date[last_date]

    ma5 = _sma(closes, 5, last_idx)
    ma20 = _sma(closes, 20, last_idx)
    ma60 = _sma(closes, 60, last_idx)

    if last_idx + 1 >= 20:
        win20 = closes[last_idx - 19 : last_idx + 1]
        mid = sum(win20) / 20
        sd = _std(win20)
        upper = mid + 2 * sd
        lower = mid - 2 * sd
    else:
        mid = None
        upper = None
        lower = None

    first_close = month_rows[0]["close"]
    last_close = month_rows[-1]["close"]
    pct_change = ((last_close - first_close) / first_close * 100.0) if first_close else None

    snapshot = {
        "date": f"{last_date[:4]}-{last_date[4:6]}-{last_date[6:8]}",
        "close": _round(last_close, 3),
        "ma5": _round(ma5, 3),
        "ma20": _round(ma20, 3),
        "ma60": _round(ma60, 3),
        "macd_diff": _round(diff[last_idx], 5),
        "macd_dea": _round(dea[last_idx], 5),
        "macd_hist": _round(hist[last_idx], 5),
        "boll_mid": _round(mid, 3),
        "boll_upper": _round(upper, 3),
        "boll_lower": _round(lower, 3),
    }

    return {
        "ok": True,
        "contract": contract_norm.upper(),
        "month": f"{month_compact[:4]}-{month_compact[4:6]}",
        "trading_days": len(month_rows),
        "month_first_date": f"{month_rows[0]['date'][:4]}-{month_rows[0]['date'][4:6]}-{month_rows[0]['date'][6:8]}",
        "month_last_date": snapshot["date"],
        "month_first_close": _round(first_close, 3),
        "month_last_close": _round(last_close, 3),
        "month_change_pct": _round(pct_change, 3),
        "snapshot": snapshot,
    }
