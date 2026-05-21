# wechat-forwarder

本项目是一个本地终端运行的工程化交易分析助手，支持:

- 多模型路由（聊天、语义识别、分析、推理）
- LangGraph 状态图编排（节点化调用）
- Excel 交易字段抽取
- TG-RAG 流水线（结构化记录 -> 四元组 -> 向量索引 -> 图谱）
- Neo4j 图谱同步与导出
- 终端内会话记忆接力（summary/history）

核心原则: 先给可验证事实，再给推理，最后给结论与风险条件。

## 功能概览

- 终端对话入口: `scripts/terminal_chat.py`
- 模型调用封装（LangGraph + LangChain）: `src/langchain_runtime.py`
- 模型路由: `src/model_routing.py`
- TG-RAG 运行时: `scripts/tg_rag_runtime.py`
- 工具集（天气/时间/Excel）: `scripts/terminal_tools.py`
- 会话记忆接力: `scripts/memory_relay.py`
- 系统提示与风格规则: `SOUL.md`

## LangGraph 执行流程

当前聊天调用已经升级为 LangGraph 状态图执行，保留原有入口函数不变:

- 入口函数: `invoke_chat_messages(...)`
- 图状态: 模型名、messages、timeout、temperature、base_url、api_key
- 节点: `call_chat_model`（内部通过 LangChain `ChatOpenAI` 执行）
- 返回: 标准化文本 `response`

兼容性说明:

- 你现有上层代码（如 `scripts/chat_llm.py`、`src/model_routing.py`）无需修改调用方式。
- 若运行环境未安装 `langgraph`，会自动回退到直接 LangChain 调用，保证可用性。

## 项目结构

```text
.
├── SOUL.md
├── requirements.txt
├── scripts/
│   ├── terminal_chat.py
│   ├── tg_rag_runtime.py
│   ├── terminal_tools.py
│   └── ...
├── src/
│   ├── langchain_runtime.py
│   └── model_routing.py
├── data/
│   ├── extracted/        # Excel 抽取结果（运行后生成）
│   ├── tg_rag/           # TG-RAG 中间产物与摘要（运行后生成）
│   └── neo4j/            # 本地 Neo4j 数据目录（如启用）
└── memory/
    ├── relay_summary.md
    ├── relay_summary_history.md
    └── YYYY-MM-DD.md
```

## 环境要求

- Python 3.10+
- 可访问 DeepSeek API
- （可选）Neo4j 5.x

## 安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 环境变量配置

在仓库根目录创建 `.env`:

```env
# 必填
DEEPSEEK_API_KEY=your_api_key

# 可选（默认 https://api.deepseek.com）
DEEPSEEK_BASE_URL=https://api.deepseek.com

# 可选：模型路由
DEEPSEEK_CHAT_MODEL=deepseek-chat
DEEPSEEK_REASONING_MODEL=deepseek-reasoner
DEEPSEEK_CHAT_TEMPERATURE=0.3
DEEPSEEK_SEMANTIC_TEMPERATURE=0.2
DEEPSEEK_REASONING_TEMPERATURE=0.1

# 可选：TG-RAG 参数
TG_RAG_REASONER_MAX_ROWS=24
TG_RAG_REASONER_BATCH_SIZE=8
TG_RAG_USE_REMOTE_EMBEDDING=0
TG_RAG_LOCAL_EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
DEEPSEEK_EMBEDDING_MODEL=text-embedding-3-small

# 可选：Neo4j（启用图检索/图导出时需要）
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
```

说明:

- 不配置 `NEO4J_*` 时，部分图相关命令会返回未启用状态。
- `SOUL.md` 会被运行时动态加载，可通过命令热重载。

## 运行

```bash
python scripts/terminal_chat.py
```

启动后输入 `/help` 查看完整命令。

## 常用命令

- `/status` 查看模式、超时、SOUL 指纹、记忆状态
- `/mode <chat|semantic|analysis|reasoner>` 切换路由模式
- `/timeout <seconds>` 设置请求超时
- `/excel <file> [sheet]` 抽取交易字段并写入 `data/extracted/*.json`
- `/tgrag_run [n]` 执行 TG-RAG 全流程
- `/tgrag_status` 查看最近一次 TG-RAG 构建摘要
- `/tgrag_coverage` 查看年份/合约/日期覆盖统计
- `/tgrag_neo4j_sync` 将本地记录同步至 Neo4j
- `/tgrag_dump [n]` 导出 Neo4j 中文字段 JSON
- `/tgrag_viz [n]` 导出本地图关系 HTML
- `/tgrag_ask <question>` 通过图检索 + 推理回答问题

## 典型使用流程

1. 启动终端助手

```bash
python scripts/terminal_chat.py
```

2. 从 Excel 抽取结构化字段

```text
/excel ./path/to/your.xlsx
```

3. 运行 TG-RAG 流水线

```text
/tgrag_run
```

4. 查询状态与覆盖度

```text
/tgrag_status
/tgrag_coverage
```

5. 发起问答

```text
/tgrag_ask 螺纹钢在2024年1月走势如何？
```

## 产物说明

TG-RAG 运行后会生成以下关键文件:

- `data/tg_rag/merged_records.json`
- `data/tg_rag/quadruples.json`
- `data/tg_rag/embedding_index.json`
- `data/tg_rag/run_summary.json`
- `data/tg_rag/graph_view.html`（执行 `/tgrag_viz` 后）
- `data/tg_rag/neo4j_dump_zh.json`（执行 `/tgrag_dump` 后）

## 上传 GitHub 前建议

- 确保 `.env` 不要提交到仓库。
- 视仓库体积决定是否忽略 `data/neo4j/` 与大体积中间产物。
- 在仓库首页补充示例输入输出截图（推荐）。
- 若准备开源，补充 `LICENSE` 文件与贡献说明。

## 已知说明

- 本仓库当前未包含 `LICENSE` 文件，请按你的开源策略自行添加。
- 若启用本地向量模型，请确认相关依赖与运行环境已满足。