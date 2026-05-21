"""新闻采集工具：抓取 RSS 条目并提取正文文本。"""

from __future__ import annotations

from typing import Iterable, List

import feedparser
import requests
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_fixed

from news_agent.models import NewsItem


@retry(stop=stop_after_attempt(3), wait=wait_fixed(1))
def _get(url: str, timeout: int = 15) -> requests.Response:
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return response



def fetch_rss_items(feed_urls: Iterable[str], max_items: int = 8) -> List[NewsItem]:
    items: List[NewsItem] = []
    for feed_url in feed_urls:
        parsed = feedparser.parse(feed_url)
        source = parsed.feed.get("title", feed_url)
        for entry in parsed.entries:
            item = NewsItem(
                title=entry.get("title", "(no title)"),
                link=entry.get("link", ""),
                source=source,
                published=entry.get("published", ""),
            )
            items.append(item)
            if len(items) >= max_items:
                return items
    return items



def extract_article_text(url: str, max_chars: int = 2500) -> str:
    if not url:
        return ""
    try:
        html = _get(url).text
        soup = BeautifulSoup(html, "html.parser")
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        text = "\n".join([p for p in paragraphs if p])
        return text[:max_chars]
    except Exception:
        return ""



def enrich_news_content(items: List[NewsItem]) -> List[NewsItem]:
    enriched: List[NewsItem] = []
    for item in items:
        data = item.model_copy()
        data.content = extract_article_text(item.link)
        enriched.append(data)
    return enriched
