"""应用入口：执行端到端新闻工作流。"""

from __future__ import annotations

import argparse

from news_agent.graph.workflow import build_workflow



def main() -> None:
    parser = argparse.ArgumentParser(description="新闻工作流入口")
    parser.add_argument(
        "--request",
        default="请抓取新闻、总结并发送邮件",
        help="用户请求，用于 Router 节点意图判定",
    )
    args = parser.parse_args()

    app = build_workflow()
    result = app.invoke(
        {
            "user_request": args.request,
            "intent": "full_run",
            "route_reason": "",
            "target_email": "",
            "source_file": "",
            "output_file": "",
            "news_items": [],
            "digest_text": "",
            "email_sent": False,
        }
    )

    print("=== ROUTE ===")
    print(result.get("intent", ""), "|", result.get("route_reason", ""))

    print("=== DIGEST ===")
    print(result.get("digest_text", ""))
    print("=== EMAIL SENT ===")
    print(result.get("email_sent", False))


if __name__ == "__main__":
    main()
