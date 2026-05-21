# LangChain Seek: News Automation Starter

这是一个基于 LangChain + LangGraph 的自动化项目骨架，目标流程是：
1. 抓取新闻（RSS + 网页正文）
2. 交给 LLM 做摘要与行动建议
3. 发送邮件
4. 支持文档转换并发送附件（Word <-> PDF）

## 1) 已完成初始化
- 已创建 Python 虚拟环境：`.venv`
- 已安装核心依赖：`langchain`, `langgraph`, `langchain-openai` 等
- 已创建可运行的最小工作流代码

## 2) 目录结构

```text
.
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
└── src
    └── news_agent
        ├── __init__.py
        ├── app.py
        ├── config.py
        ├── llm.py
        ├── llm_smoke_test.py
        ├── models.py
        ├── chat_cli.py
        ├── graph
        │   ├── __init__.py
        │   └── workflow.py
        └── tools
            ├── __init__.py
          ├── document_converter.py
            ├── email_sender.py
            └── news_fetcher.py
```

## 3) 每个文件的作用说明

- `.env.example`
  - 环境变量模板，包含 LLM、RSS、SMTP 配置项。
- `.gitignore`
  - 忽略虚拟环境、缓存和敏感 `.env` 文件。
- `requirements.txt`
  - 项目依赖清单。
- `src/news_agent/__init__.py`
  - 包初始化文件。
- `src/news_agent/config.py`
  - 读取与解析环境变量，集中管理项目配置。
- `src/news_agent/models.py`
  - 定义 `NewsItem`、`DigestEmail` 等数据模型。
- `src/news_agent/llm.py`
  - 统一创建 LLM 客户端，供路由与总结节点复用。
- `src/news_agent/llm_smoke_test.py`
  - 最小 LLM 连通性测试脚本。
- `src/news_agent/tools/news_fetcher.py`
  - 新闻抓取工具：解析 RSS、抓取正文、内容补全。
- `src/news_agent/tools/email_sender.py`
  - 邮件发送工具：通过 SMTP 发送正文或附件邮件。
- `src/news_agent/tools/document_converter.py`
  - 文档转换工具：支持 Word 转 PDF、PDF 转 Word。
- `src/news_agent/graph/workflow.py`
  - LangGraph 工作流定义：支持新闻路由、翻译、原文发送、文档转换发送。
- `src/news_agent/app.py`
  - 项目运行入口，执行工作流并打印结果。
- `src/news_agent/chat_cli.py`
  - 终端聊天入口，支持自然语言触发不同流程分支。
- `src/news_agent/tools/__init__.py`
  - 工具子包初始化文件。
- `src/news_agent/graph/__init__.py`
  - 图工作流子包初始化文件。

## 4) 快速开始

1. 复制环境变量模板并填写：

```bash
cp .env.example .env
```

2. 运行项目：

```bash
PYTHONPATH=src .venv/bin/python -m news_agent.app
```

## 5) 必填配置说明

- `DEEPSEEK_API_KEY`：LLM 调用密钥（必填）
- `RSS_FEEDS`：RSS 列表，逗号分隔
- `SMTP_HOST`, `EMAIL_FROM`, `EMAIL_TO`：邮件发送关键字段

## 6) 下一步建议

- 增加新闻去重与关键词过滤。
- 把工具升级为 LangChain Tool（支持更细粒度 tool calling）。
- 增加定时调度（cron / APScheduler）。
- 增加测试与日志追踪（LangSmith 可选）。

## 7) 文档转换与动态收件人

你可以在请求中直接给出文件和邮箱，系统会自动路由：

- `把 /tmp/a.docx 转成 pdf 发到 demo@qq.com`
  - 路由: `convert_word_to_pdf_and_email`
  - 流程: 文档转换 -> 附件发信

- `把 /tmp/a.pdf 转成 word 发到 demo@qq.com`
  - 路由: `convert_pdf_to_word_and_email`
  - 流程: 文档转换 -> 附件发信

如果请求里给了邮箱，系统会优先使用该邮箱作为收件人；否则回退到 `.env` 里的 `EMAIL_TO`。
