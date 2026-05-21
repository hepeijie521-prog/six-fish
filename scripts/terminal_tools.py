from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote_plus
from urllib.request import Request, urlopen

WEATHER_CODE_MAP = {
    0: "晴",
    1: "基本晴",
    2: "局部多云",
    3: "阴",
    45: "雾",
    48: "冻雾",
    51: "小毛毛雨",
    53: "中毛毛雨",
    55: "大毛毛雨",
    56: "小冻毛毛雨",
    57: "大冻毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "小冻雨",
    67: "大冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "冰粒",
    80: "小阵雨",
    81: "中阵雨",
    82: "大阵雨",
    85: "小阵雪",
    86: "大阵雪",
    95: "雷暴",
    96: "雷暴夹小冰雹",
    99: "雷暴夹大冰雹",
}

TRADING_FIELD_ALIASES: dict[str, list[str]] = {
    "商品名称": ["商品名称", "品种", "品种名称", "商品"],
    "合约名称": ["合约名称", "合约", "合约代码", "合约编号", "合约名"],
    "交易日期": ["交易日期", "日期", "交易日"],
    "开盘价": ["开盘价", "开盘", "今开盘", "今开"],
    "最高价": ["最高价", "最高", "最高点"],
    "最低价": ["最低价", "最低", "最低点"],
    "收盘价": ["收盘价", "收盘", "今收盘", "今收"],
    "前结算价": ["前结算价", "昨结算", "昨结", "前结算"],
    "结算价": ["结算价", "结算"],
    "涨跌": ["涨跌", "涨跌值", "涨跌额"],
    "涨跌 1": ["涨跌 1", "涨跌1", "涨跌_1", "涨跌1值"],
    "成交量": ["成交量", "成交", "成交手", "成交量(手)"],
    "持仓量": ["持仓量", "持仓", "持仓手", "持仓量(手)"],
    "持仓变化": ["持仓变化", "增减仓", "仓差", "持仓增减"],
    "成交额": ["成交额", "成交金额", "成交额(万元)", "成交金额(万元)"],
}


def _normalize_header_token(text: str) -> str:
    token = str(text or "").strip().lower()
    token = token.replace("\u3000", " ")
    token = re.sub(r"[\s_\-()（）\[\]【】]", "", token)
    return token


def _value_to_text(value: Any) -> Any:
    if value is None:
        return None
    sval = str(value).strip()
    if sval in {"", "nan", "NaN", "None", "NaT"}:
        return None
    return value


def _pick_column(field_name: str, columns: list[str]) -> str | None:
    normalized_columns = {_normalize_header_token(col): col for col in columns}
    aliases = TRADING_FIELD_ALIASES.get(field_name, [field_name])

    for alias in aliases:
        key = _normalize_header_token(alias)
        if key in normalized_columns:
            return normalized_columns[key]

    for alias in aliases:
        key = _normalize_header_token(alias)
        for col in columns:
            col_key = _normalize_header_token(col)
            if key and (key in col_key or col_key in key):
                return col
    return None


def extract_trading_fields_from_excel(file_path: str, sheet_name: str | None = None) -> dict[str, Any]:
    try:
        import pandas as pd
    except Exception as exc:
        raise RuntimeError("缺少依赖 pandas/openpyxl，请先安装 requirements.txt") from exc

    path = Path(file_path).expanduser().resolve()
    if not path.exists():
        raise RuntimeError(f"excel file not found: {path}")

    if path.suffix.lower() not in {".xlsx", ".xlsm", ".xls"}:
        raise RuntimeError("only .xlsx/.xlsm/.xls are supported")

    read_sheet: str | int = sheet_name if sheet_name else 0
    try:
        df = pd.read_excel(path, sheet_name=read_sheet)
    except Exception as exc:
        raise RuntimeError(f"read excel failed: {exc}") from exc

    if df is None or df.empty:
        return {
            "source_file": str(path),
            "sheet_name": sheet_name or "Sheet1",
            "matched_columns": {},
            "missing_fields": list(TRADING_FIELD_ALIASES.keys()),
            "record_count": 0,
            "records": [],
        }

    column_names = [str(c).strip() for c in df.columns]
    mapping: dict[str, str] = {}
    missing_fields: list[str] = []
    for field in TRADING_FIELD_ALIASES.keys():
        col = _pick_column(field, column_names)
        if col:
            mapping[field] = col
        else:
            missing_fields.append(field)

    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        item: dict[str, Any] = {}
        has_value = False
        for field in TRADING_FIELD_ALIASES.keys():
            src_col = mapping.get(field)
            raw_value = row[src_col] if src_col in row else None
            value = _value_to_text(raw_value)
            if value is not None:
                has_value = True
            item[field] = value
        if has_value:
            records.append(item)

    return {
        "source_file": str(path),
        "sheet_name": sheet_name or "Sheet1",
        "matched_columns": mapping,
        "missing_fields": missing_fields,
        "record_count": len(records),
        "records": records,
    }


def fetch_json(url: str) -> dict:
    try:
        with urlopen(url, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError) as exc:
        raise RuntimeError(f"request failed: {exc}") from exc


def fetch_json_list(url: str, headers: dict[str, str] | None = None) -> list:
    req = Request(url, headers=headers or {})
    try:
        with urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError) as exc:
        raise RuntimeError(f"request failed: {exc}") from exc


def geocode_city_nominatim(city: str) -> dict | None:
    q = quote_plus(city)
    url = (
        "https://nominatim.openstreetmap.org/search?"
        f"q={q}&format=jsonv2&limit=3&accept-language=zh-CN&countrycodes=cn&addressdetails=1"
    )
    data = fetch_json_list(
        url,
        headers={"User-Agent": "wechat-forwarder-terminal-chat/1.0"},
    )
    if not data:
        return None

    district_tokens = [tok for tok in re.findall(r"[\u4e00-\u9fff]{2,8}(?:区|县)", city)]

    def score(item: dict) -> int:
        disp = item.get("display_name", "")
        s = 0
        for tok in district_tokens:
            if tok in disp:
                s += 100
        if "中国" in disp:
            s += 20
        return s

    best = sorted(data, key=score, reverse=True)[0]
    addr = best.get("address") or {}
    return {
        "name": addr.get("suburb") or addr.get("city_district") or addr.get("county") or city,
        "admin1": addr.get("city") or addr.get("state") or "",
        "country": addr.get("country") or "中国",
        "latitude": float(best["lat"]),
        "longitude": float(best["lon"]),
        "timezone": "Asia/Shanghai",
    }


def geocode_city(city: str) -> dict:
    if re.search(r"[\u4e00-\u9fff]{2,8}(区|县)", city):
        try:
            nom = geocode_city_nominatim(city)
            if nom:
                return nom
        except Exception:
            pass

    municipal_fallbacks = [
        ("北京", {"name": "北京市", "admin1": "北京", "country": "中国", "latitude": 39.9042, "longitude": 116.4074, "timezone": "Asia/Shanghai"}),
        ("上海", {"name": "上海市", "admin1": "上海", "country": "中国", "latitude": 31.2304, "longitude": 121.4737, "timezone": "Asia/Shanghai"}),
        ("天津", {"name": "天津市", "admin1": "天津", "country": "中国", "latitude": 39.3434, "longitude": 117.3616, "timezone": "Asia/Shanghai"}),
        ("重庆", {"name": "重庆市", "admin1": "重庆", "country": "中国", "latitude": 29.5630, "longitude": 106.5516, "timezone": "Asia/Shanghai"}),
    ]
    normalized_city = city.strip()
    city_exact_keys = {
        "北京", "北京市", "上海", "上海市", "天津", "天津市", "重庆", "重庆市",
    }
    for keyword, payload in municipal_fallbacks:
        if normalized_city in city_exact_keys and keyword in normalized_city:
            return payload

    candidates = [city]
    is_chinese = bool(re.search(r"[\u4e00-\u9fff]", city))

    if is_chinese and not city.endswith("市") and 1 < len(city) <= 3:
        candidates.insert(0, f"{city}市")

    m_city = re.match(r"^([\u4e00-\u9fff]{2,10}市)", city)
    if m_city:
        candidates.append(m_city.group(1))

    if city.endswith("市") and len(city) > 2:
        candidates.append(city[:-1])
    if m_city and m_city.group(1).endswith("市"):
        candidates.append(m_city.group(1)[:-1])

    def pick_best_result(results: list[dict], query: str) -> tuple[dict, int]:
        direct_map = {
            "北京": "北京市",
            "北京市": "北京市",
            "上海": "上海市",
            "上海市": "上海市",
            "天津": "天津市",
            "天津市": "天津市",
            "重庆": "重庆市",
            "重庆市": "重庆市",
        }
        target_admin = direct_map.get(query.strip())
        core = re.sub(r"[省市区县州盟旗]$", "", query.strip())
        admin_feature_bonus = {"PPLC", "PPLA", "PPLA2", "ADM1", "ADM2", "ADM3"}
        noise_tokens = ["社区", "后方基地", "基地"]

        def score_result(r: dict) -> int:
            name = (r.get("name") or "")
            admin1 = (r.get("admin1") or "")
            admin2 = (r.get("admin2") or "")
            admin3 = (r.get("admin3") or "")
            feature = (r.get("feature_code") or "")
            pop = r.get("population") or 0
            score = 0

            if name == query:
                score += 100
            if core and name == core:
                score += 70
            if core and core in name:
                score += 40
            if core and (core in admin1 or core in admin2 or core in admin3):
                score += 30

            if target_admin and target_admin in admin1:
                score += 50

            if feature in admin_feature_bonus:
                score += 30

            if pop:
                score += 20

            if any(tok in name for tok in noise_tokens) and not any(tok in query for tok in noise_tokens):
                score -= 60

            return score

        ranked = sorted(
            results,
            key=lambda r: (score_result(r), r.get("population") or 0),
            reverse=True,
        )
        best = ranked[0]
        return best, score_result(best)

    seen = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        q = quote_plus(cand)
        country = "&countryCode=CN" if is_chinese else ""
        url = (
            "https://geocoding-api.open-meteo.com/v1/search?"
            f"name={q}&count=10&language=zh&format=json{country}"
        )
        data = fetch_json(url)
        results = data.get("results") or []
        if results:
            best, confidence = pick_best_result(results, cand)
            if is_chinese and confidence < 40 and cand != candidates[-1]:
                continue
            return best

    raise RuntimeError(f"city not found: {city}")


def query_weather(city: str) -> str:
    place = geocode_city(city)
    lat = place["latitude"]
    lon = place["longitude"]
    tz = place.get("timezone", "auto")
    name = place.get("name", city)
    admin1 = place.get("admin1", "")
    country = place.get("country", "")

    url = (
        "https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}&current_weather=true&timezone=auto"
    )
    data = fetch_json(url)
    cw = data.get("current_weather") or {}
    if not cw:
        raise RuntimeError("weather data unavailable")

    temp = cw.get("temperature")
    wind = cw.get("windspeed")
    wcode = cw.get("weathercode")
    wdesc = WEATHER_CODE_MAP.get(wcode, f"天气码 {wcode}")
    tm = cw.get("time", "")
    loc = " / ".join(x for x in [name, admin1, country] if x)
    return (
        f"天气 | {loc}\n"
        f"时间: {tm} ({tz})\n"
        f"现象: {wdesc}\n"
        f"气温: {temp}°C\n"
        f"风速: {wind} km/h"
    )


def query_world_time(target: str) -> str:
    tz = target
    if "/" not in target:
        place = geocode_city(target)
        tz = place.get("timezone")
        if not tz:
            raise RuntimeError(f"timezone unavailable for city: {target}")

    safe_tz = quote_plus(tz)

    try:
        data = fetch_json(f"https://worldtimeapi.org/api/timezone/{safe_tz}")
        dt = data.get("datetime", "")
        offset = data.get("utc_offset", "")
        day = data.get("day_of_week")
        if dt:
            return f"时间 | {tz}\n当前: {dt}\nUTC偏移: {offset}\n星期: {day}"
    except Exception:
        pass

    data = fetch_json(f"https://timeapi.io/api/Time/current/zone?timeZone={safe_tz}")
    dt = data.get("dateTime", "")
    offset = data.get("timeZone")
    day = data.get("dayOfWeek")
    if not dt:
        raise RuntimeError("time data unavailable")
    return f"时间 | {tz}\n当前: {dt}\n时区: {offset}\n星期: {day}"


def extract_city_from_text(text: str) -> str | None:
    t = text.strip()
    bad_parts = ["查不了", "不能", "不会", "是不是", "之前", "说过", "忽悠", "骗人", "你查", "说查"]

    def normalize_candidate(raw: str) -> str | None:
        cand = raw.strip()
        cand = re.sub(r"^(在|帮我|给我|请问|我想|我想问|想问|看下|查下|查一下)", "", cand)
        cand = re.sub(r"(这边|那里|这儿|那儿)$", "", cand)
        cand = re.sub(r"[的啊呀吧嘛呢哈哦啦]$", "", cand)
        cand = re.sub(r"(天气|气温|温度|湿度|下雨|时间|几点|现在)$", "", cand)
        cand = cand.strip()
        if not cand or len(cand) < 2 or len(cand) > 16:
            return None
        if any(bp in cand for bp in bad_parts):
            return None

        non_location_tokens = [
            "房价", "数据", "录入", "功能", "时候", "时间", "现在", "给我", "给你", "我要", "你要", "你现在", "我现在",
        ]
        if any(tok in cand for tok in non_location_tokens):
            return None

        if "上海" in cand and "闵行" in cand and "区" not in cand:
            return "上海市闵行区"

        return cand

    tz_match = re.search(r"([A-Za-z]+/[A-Za-z_]+)", t)
    if tz_match:
        return tz_match.group(1)

    loc_match = re.search(r"([\u4e00-\u9fff]{2,16}(?:省|市|区|县|州|盟|旗))", t)
    if loc_match:
        norm = normalize_candidate(loc_match.group(1))
        if norm:
            return norm

    of_match = re.search(r"([\u4e00-\u9fff]{2,16})的(?:天气|气温|温度|湿度|下雨|时间|几点)", t)
    if of_match:
        norm = normalize_candidate(of_match.group(1))
        if norm:
            return norm

    cleaned = re.sub(r"[\s，。！？!?,：:；;]", "", t)
    cleaned = re.sub(
        r"现在|当前|请问|一下|告诉我|我想|查询|几点了?|时间是?多少|时间|天气|怎么样|如何|多少|吗|呢",
        "",
        cleaned,
    )

    short_match = re.search(r"([\u4e00-\u9fff]{2,4})(?:天气|气温|下雨|时间|几点)", t)
    if short_match:
        norm = normalize_candidate(short_match.group(1))
        if norm:
            return norm

    broad_match = re.search(r"([\u4e00-\u9fff]{2,16})(?:天气|气温|温度|湿度|下雨|时间|几点)", t)
    if broad_match:
        norm = normalize_candidate(broad_match.group(1))
        if norm:
            return norm

    city_match = re.search(r"([\u4e00-\u9fff]{2,20})", cleaned)
    if city_match:
        norm = normalize_candidate(city_match.group(1))
        if norm:
            return norm
    return None


def is_time_query_text(text: str) -> bool:
    t = text.strip().lower()
    if not t:
        return False

    if re.search(r"\btime\b", t):
        return True

    direct = ["现在几点", "几点了", "当前时间", "世界时间", "本地时间"]
    if any(k in text for k in direct):
        return True

    if re.search(r"(现在|当前|此刻).{0,8}(时间|几点)", text):
        return True
    if re.search(r"([\u4e00-\u9fff]{2,12}|[A-Za-z]+/[A-Za-z_]+).{0,6}(现在)?(时间|几点)", text):
        if len(text.strip()) <= 22:
            return True

    if re.search(r"房价|数据|录入|更新时间|上架时间|创建时间", text):
        return False

    if "时间" in text and len(text.strip()) <= 12 and re.search(r"吗|呢|？|\?|多少|几", text):
        return True

    return False


def is_weather_query_text(text: str) -> bool:
    if not re.search(r"天气|温度|下雨|weather|气温|湿度", text.lower()):
        return False

    if re.search(r"查不了|不能查|会不会查|能不能查|你之前|你不是|是不是说过|骗|忽悠", text):
        return False

    return True


def detect_builtin_intent(text: str) -> tuple[str, str | None] | None:
    has_time = is_time_query_text(text)
    has_weather = is_weather_query_text(text)
    city = extract_city_from_text(text)

    if has_weather:
        return ("weather", city)
    if has_time:
        return ("time", city)
    return None
