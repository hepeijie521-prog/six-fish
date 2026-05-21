"""终端聊天入口：通过自然语言驱动新闻工作流。"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

# 兼容“直接运行文件”场景：自动把 src 加入模块搜索路径。
if __package__ in {None, ""}:
    src_path = Path(__file__).resolve().parents[1]
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

from news_agent.graph.workflow import build_workflow


WELCOME = """
新闻助手已启动。
你可以直接输入需求，例如：
- 抓取新闻并总结
- 只总结，不发邮件
- 只抓取新闻
- 分析后发邮件
- 翻译后附原文并发邮件
- 把 /home/ubuntu/a.docx 转成 pdf 发到 demo@qq.com
- 把 /home/ubuntu/a.pdf 转成 word 发到 demo@qq.com

命令：
- exit / quit：退出
- clear：清屏
""".strip()

# 默认关闭落盘，保持 chat 入口只做“请求提交+结果展示”。
AUTO_SAVE_REPORTS = os.getenv("CHAT_AUTO_SAVE_REPORTS", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def _workspace_root() -> Path:
    """返回项目根目录路径。"""
    return Path(__file__).resolve().parents[2]


def _save_run_artifacts(result: dict) -> tuple[str, str]:
    """将本次执行结果落盘，便于复盘和二次处理。"""
    reports_dir = _workspace_root() / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    md_path = reports_dir / f"digest_{ts}.md"
    json_path = reports_dir / f"news_{ts}.json"

    digest = str(result.get("digest_text", "") or "")
    intent = str(result.get("intent", "") or "")
    reason = str(result.get("route_reason", "") or "")
    email_sent = bool(result.get("email_sent", False))

    md_text = (
        "# 新闻执行结果\n\n"
        f"- 时间: {datetime.now().isoformat(timespec='seconds')}\n"
        f"- 意图: {intent}\n"
        f"- 路由原因: {reason}\n"
        f"- 邮件是否发送: {email_sent}\n\n"
        "## 摘要内容\n\n"
        f"{digest if digest else '(无摘要输出)'}\n"
    )
    md_path.write_text(md_text, encoding="utf-8")

    raw_items = result.get("news_items", []) or []
    items_payload = []
    for item in raw_items:
        if hasattr(item, "model_dump"):
            items_payload.append(item.model_dump())
        elif isinstance(item, dict):
            items_payload.append(item)
        else:
            items_payload.append({"raw": str(item)})

    json_path.write_text(
        json.dumps(items_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return str(md_path), str(json_path)



def _print_result(result: dict) -> None:
    """打印一次执行结果，方便在终端快速查看。"""
    print("\n=== ROUTE ===")
    print(result.get("intent", ""), "|", result.get("route_reason", ""))

    print("\n=== DIGEST ===")
    digest = result.get("digest_text", "")
    print(digest if digest else "(无摘要输出)")

    print("\n=== EMAIL SENT ===")
    print(result.get("email_sent", False))

    if AUTO_SAVE_REPORTS:
        md_path, json_path = _save_run_artifacts(result)
        print("\n=== FILES ===")
        print("摘要文件:", md_path)
        print("新闻明细:", json_path)
    print()



def _clear_screen() -> None:
    os.system("cls" if os.name == "nt" else "clear")



def main() -> None:
    """启动终端聊天循环，每条消息触发一次工作流执行。"""
    app = build_workflow()
    print(WELCOME)

    while True:
        try:
            user_text = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break

        if not user_text:
            continue

        if user_text.lower() in {"exit", "quit"}:
            print("已退出。")
            break

        if user_text.lower() == "clear":
            _clear_screen()
            print(WELCOME)
            continue

        state = {
            "user_request": user_text,
            "intent": "full_run",
            "route_reason": "",
            "target_email": "",
            "source_file": "",
            "output_file": "",
            "news_items": [],
            "digest_text": "",
            "email_sent": False,
        }

        try:
            result = app.invoke(state)
            _print_result(result)
        except Exception as exc:
            print("\n执行失败：", str(exc))


if __name__ == "__main__":
    main()
