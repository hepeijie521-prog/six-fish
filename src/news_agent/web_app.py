"""Web 服务入口：供 Nginx 反向代理访问新闻自动化流程。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from news_agent.graph.workflow import build_workflow


app = FastAPI(title="News Agent Web", version="0.1.0")
workflow = build_workflow()
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "web_static"
UPLOAD_DIR = Path("/tmp/news-agent-uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class RunRequest(BaseModel):
    """流程执行请求。"""

    request: str = Field(..., description="用户自然语言需求")



def _initial_state(user_request: str) -> Dict[str, Any]:
    return {
        "user_request": user_request,
        "intent": "full_run",
        "route_reason": "",
        "target_email": "",
        "source_file": "",
        "output_file": "",
        "news_items": [],
        "digest_text": "",
        "email_sent": False,
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/api/run")
def run_workflow(payload: RunRequest) -> Dict[str, Any]:
    result = workflow.invoke(_initial_state(payload.request))
    return {
        "intent": result.get("intent", ""),
        "route_reason": result.get("route_reason", ""),
        "digest_text": result.get("digest_text", ""),
        "email_sent": bool(result.get("email_sent", False)),
        "target_email": result.get("target_email", ""),
        "source_file": result.get("source_file", ""),
        "output_file": result.get("output_file", ""),
        "news_count": len(result.get("news_items", []) or []),
    }


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)) -> Dict[str, Any]:
    """上传文件到服务器临时目录，并返回可用于转换的服务器路径。"""
    name = (file.filename or "").strip()
    suffix = Path(name).suffix.lower()
    if suffix not in {".docx", ".pdf"}:
        raise HTTPException(status_code=400, detail="仅支持 .docx 或 .pdf 文件")

    safe_name = Path(name).name
    target = UPLOAD_DIR / safe_name
    content = await file.read()
    target.write_bytes(content)

    return {
        "ok": True,
        "filename": safe_name,
        "size": len(content),
        "server_path": str(target),
    }
