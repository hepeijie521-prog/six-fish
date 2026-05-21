"""最小 LLM 连通性测试：发送一句话并打印模型回复。"""

from __future__ import annotations

from news_agent.llm import build_llm



def main() -> None:
    llm = build_llm(temperature=0.1)
    reply = llm.invoke("请用一句中文说明你已连接成功。")
    print(reply.content if hasattr(reply, "content") else str(reply))


if __name__ == "__main__":
    main()
