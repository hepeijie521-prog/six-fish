# memory/README.md

memory 目录是会话与记忆系统的父文档入口。

## 文档层级

- 父文档（入口）
  - memory/README.md（本文件）

- 子文档（长期层）
  - ../MEMORY.md（长期记忆与稳定约定）

- 子文档（接力层）
  - relay_summary.md（当前接力摘要，下一段会话直接继承）
  - relay_summary_history.md（摘要版本历史，含触发原因与分段来源）
  - relay_summary_counter.txt（全局版本计数器）

- 子文档（日志层）
  - YYYY-MM-DD.md（每日会话与关键事实）

## 使用约定

- 每次会话启动先读本文件，再按层级读取子文档。
- 长期稳定结论写入 ../MEMORY.md。
- 阶段性上下文仅写入 relay_summary.md 与 relay_summary_history.md。
- 不把完整流水账回灌到长期层，避免噪音累积。
