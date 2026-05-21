"""统一的环境配置加载模块。

该模块负责读取 .env 环境变量，并输出强类型运行配置，
供 LangGraph 工作流与工具函数统一使用。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

from dotenv import load_dotenv


load_dotenv()


@dataclass(slots=True)
class Settings:
    """Application settings loaded from environment variables."""

    deepseek_api_key: str
    llm_base_url: str
    llm_model: str
    rss_feeds: List[str]
    max_news_items: int
    smtp_host: str
    smtp_port: int
    smtp_username: str
    smtp_password: str
    smtp_use_tls: bool
    email_from: str
    email_to: str
    email_subject: str



def _parse_csv(value: str) -> List[str]:
    return [x.strip() for x in value.split(",") if x.strip()]



def _parse_bool(value: str, default: bool = True) -> bool:
    if not value:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}



def get_settings() -> Settings:
    return Settings(
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", ""),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
        llm_model=os.getenv("LLM_MODEL", "deepseek-chat"),
        rss_feeds=_parse_csv(os.getenv("RSS_FEEDS", "")),
        max_news_items=int(os.getenv("MAX_NEWS_ITEMS", "8")),
        smtp_host=os.getenv("SMTP_HOST", ""),
        smtp_port=int(os.getenv("SMTP_PORT", "587")),
        smtp_username=os.getenv("SMTP_USERNAME", ""),
        smtp_password=os.getenv("SMTP_PASSWORD", ""),
        smtp_use_tls=_parse_bool(os.getenv("SMTP_USE_TLS", "true")),
        email_from=os.getenv("EMAIL_FROM", ""),
        email_to=os.getenv("EMAIL_TO", ""),
        email_subject=os.getenv("EMAIL_SUBJECT", "Daily News Digest"),
    )
