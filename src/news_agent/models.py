"""新闻记录与邮件载荷的共享数据模型。"""

from pydantic import BaseModel, Field


class NewsItem(BaseModel):
    """Normalized news item used across tools and graph state."""

    title: str = Field(..., description="News title")
    link: str = Field(..., description="Article URL")
    source: str = Field(..., description="News source")
    published: str = Field(default="", description="Published time string")
    content: str = Field(default="", description="Extracted plain text content")


class DigestEmail(BaseModel):
    """Digest email payload."""

    subject: str
    body: str
