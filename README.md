# Multi-Agent Research Assistant

面试项目：生产级多智能体投研助手（LangGraph 状态编排 + RAG + MCP 工具 + supervisor 多 Agent + 可复现评测 + 人工介入/断点续跑）。

## 已实现

- **阶段一 · 框架基础**：手写 StateGraph（意图→规划→分派→汇聚→审核）、审核回边限次、超时重试、trace 埋点、Fake 模型。
- **阶段二 · RAG + MCP**：300 篇 2026 真实公告（4550 chunks）；pgvector + BM25 + RRF + bge rerank + Query Router；无证据拒答与引用溯源；69 条四类 golden set（dev/test 分层）+ 真 LLM judge（faithfulness / correctness）+ FinQA 通用性评测。
- **阶段三 · 多 Agent 协作**：手写 supervisor 循环 + data/research/analysis 三个 specialist + 统一 AgentMessage 协议 + handoff 轨迹 + step/token 预算/超时降级；MCP 工具走 FastMCP 真协议；21 条工具意图评测。
- **阶段四 · 可靠性与人工介入**：`interrupt()` 人工确认（主图 `human_confirm` + supervisor `human_review`：approve / reject 退回重做 / 终拒）、`PostgresSaver` 跨进程断点续跑（独立 schema `agent_runtime`，不可用降级 MemorySaver）、`task_id` 级幂等账本（claim/complete/fail + 租约）。

## 运行

```bash
uv sync                                      # 基础依赖
uv sync --extra rag-local --extra rerank      # 本地 embedding + rerank 模型
uv run python -m src.main                     # 阶段一：三条状态机路径演示（自动 approve）
uv run python -m src.multi_agent_demo         # 阶段三/四：supervisor 多 Agent + 人工确认演示
uv run python -m src.rag_demo --query "..."   # 阶段二：检索/引用演示
uv run python -m src.hitl_demo start --question "分析某基金的风险敞口"   # 阶段四：跨进程挂起
uv run python -m src.hitl_demo resume --thread-id <ID> --decision approve   # 新进程恢复
uv run pytest                                 # 47 passed, 1 skipped

# 评测
uv run python eval/evaluate.py --split test   # 自建 golden set（正式报告）
uv run python eval/eval_finqa.py --n 50       # 公开 FinQA 通用性
uv run python eval/evaluate_tools.py          # MCP 工具意图/实体/路径评测
```

需要 pgvector：`cd deploy && docker compose up -d pgvector`（阶段二业务表与阶段四 `agent_runtime` schema 自动创建）。

## 设计文档

- `docs/多智能体投研助手-面试项目设计方案.md`：整体方案
- `docs/01-framework.md`：阶段一实现思路
- `docs/02-rag-mcp.md`：阶段二 RAG + MCP 全过程与评测
- `docs/03-mcp-tools-plan.md`：阶段三 MCP 工具方案与实现
- `docs/04-eval-system.md`：评测体系说明（golden set / dev-test / 指标词典 / lookup-calc）
- `docs/05-multi-agent.md`：阶段三 supervisor 多 Agent 协作实现
- `docs/06-reliability-hitl.md`：阶段四 interrupt 人工确认 / PostgresSaver 断点续跑 / 幂等账本
- `docs/02-deepagents-comparison-plan.md`：DeepAgents 对比方案（未实现）

> 本项目为求职面试作品，不构成任何投资建议。
