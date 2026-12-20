# 阶段三：supervisor 多 Agent 协作（实现记录）

> 2026-12-20 · 对应代码 `src/graph/multi_agent.py`、`tests/test_multi_agent.py`、`src/multi_agent_demo.py`
>
> 状态：**已实现**手写 supervisor + 三个 specialist（data / research / analysis）+ 统一 AgentMessage 协议 + handoff 轨迹 + step/token 预算 + 单 Agent 超时降级。DeepAgents 对比模块仍为方案（见 `docs/02-deepagents-comparison-plan.md`），尚未实现。

---

## 1. 为什么手写 supervisor，而不是直接用 langgraph-supervisor / swarm

- **控制流可审计**：supervisor 是唯一决策点，派发规则确定、连线固定，整条轨迹（谁把什么任务交给谁、结果如何）可完整记录。金融投研场景要求可解释、可追责。
- **可测试**：三个 specialist 注入式（`build_supervisor_graph(agents=...)`），用假 Agent 就能确定性验证控制流（重试、预算、超时），不依赖 MCP 网络与向量库。
- **与主线一致**：阶段一/二都是确定性编排（fake/模板可复现）；生产把 plan 规则换成 LLM planner 时，协议与图结构不变。

**supervisor vs swarm 取舍（面试口径）**

| | supervisor（本项目） | swarm |
|---|---|---|
| 调度 | 中心节点统一分派 | Agent 之间直接 handoff |
| 可控性 | 高：步数/预算/重试集中限制 | 低：轨迹由模型自主决定，易跑飞 |
| 可审计 | 每次移交都有结构化记录 | 移交链路分散在消息里 |
| 延迟/灵活度 | 多一跳、灵活度一般 | 低延迟、适合开放式探索 |
| 适用 | 强合规、需引用溯源、需人工介入 | 探索式、任务边界模糊 |

金融投研 → 选 supervisor：宁可多一次中心调度，也要能回答「证据从哪来、谁做的、超预算怎么收场」。

## 2. 拓扑

```
START → supervisor ─┬─ data     ─┐
                    ├─ research ─┤→ supervisor（每个 specialist 执行完都回到中心再决策）
                    ├─ analysis ─┘
                    └─ finalize → END
```

**确定性计划**（`make_plan`，按 intent 决定 specialist 顺序）：

| intent | specialist 顺序 |
|---|---|
| `rag` | research → analysis |
| `tool_structured` / `tool_event` | data → analysis |
| `mixed` | data → research → analysis |

实体解析在 supervisor 首次进入时完成（复用 `resolve_company` / `resolve_by_company`），解析失败不猜代码，`data` Agent 直接返回 error 消息。

## 3. 统一 AgentMessage 协议与 handoff

**AgentMessage**（写入 `state["agent_messages"]`，不用自由文本互传）：

| 字段 | 含义 |
|---|---|
| `task_id` | 对应 subtask id（`t1`/`t2`/…），supervisor 靠它判断任务进度 |
| `role` | `data` / `research` / `analysis` |
| `content` | 该 Agent 的结构化文本产出 |
| `evidence` | 证据列表（citation/doc_id/source），供最终回答引用溯源 |
| `status` | `ok` / `error` / `timeout`；**supervisor 只看 status 决策**，不解析 content |
| `tokens` | token 估算（计入全局预算） |
| `elapsed_ms` | 本次执行耗时 |

**handoff 记录**（`state["handoffs"]`，逐步追加，可回放）：

```json
{"from": "supervisor", "to": "data", "task_id": "t1", "reason": "assign"}
{"from": "data", "to": "supervisor", "task_id": "t1", "reason": "result", "status": "ok"}
{"from": "supervisor", "to": "finalize", "task_id": "", "reason": "all_subtasks_done"}
```

`reason` 取值：`assign` / `retry` / `result` / `all_subtasks_done` / `budget_exceeded`。

**supervisor 决策规则**：
1. 按 plan 顺序找第一个未完成的子任务 → 派发（reason=assign）；
2. 若最后一条消息 `status=error` 且已派发次数 ≤ `max_agent_retries`（默认 1）→ 重试（reason=retry）；重试耗尽则跳过，继续下一个子任务；
3. `ok` / `timeout` 视为该子任务结束（**timeout 不重试**，避免在慢依赖上反复烧预算）；
4. 全部子任务结束 → finalize；
5. 派发前检查预算，超限 → 直接 finalize 并标 `degraded=True`。

## 4. 防跑飞：三件套 + 降级

| 约束 | 默认值 | 实现 |
|---|---|---|
| 全局 step 上限 | `MULTI_AGENT_STEP_LIMIT=6` | 每次 specialist 执行 `step_count += 1`；supervisor 派发前检查 `step_count >= step_limit` |
| 全局 token 预算 | `MULTI_AGENT_TOKEN_BUDGET=4000` | `estimate_tokens`：非 ASCII 字符按 1 token、ASCII 4 字符 1 token（近似、零依赖）；消息正文+引用计入 |
| 单 Agent 超时 | `AGENT_TIMEOUT_SECONDS=30` | `asyncio.wait_for(fn(state), timeout)`；超时写 `status=timeout` 消息，不抛异常 |
| 单子任务重试 | `MAX_AGENT_RETRIES=1` | 按 `task_id` 计派发次数，防无限重试 |

**降级行为**：任一步超限 → `degraded=True`，handoff 记 `supervisor → finalize (budget_exceeded)`，最终回答**基于已完成步骤拼装**，并追加「本次因预算/步数超限提前终止，以上为基于已完成步骤的降级回答」——不静默失败、不死循环、不抛异常。

**Agent 异常**：节点包装统一捕获异常 → 转成 `status=error` 的 AgentMessage，不让单个 Agent 拖垮整张图。

> 实测发现：RAG Agent 冷启动（首次加载 embedding + reranker 模型）要 ~28s，初版 15s 超时把正常请求误杀成 timeout。已把默认 `AGENT_TIMEOUT_SECONDS` 调到 30s——**超时阈值必须覆盖冷启动，否则降级机制会把正常慢请求当故障**。生产更稳的做法是启动预热 + 首请求宽限。

## 5. 三个 specialist

| Agent | 实现 | 证据 |
|---|---|---|
| `data_agent` | 通过 **FastMCP Client** 真协议调用 `TOOL_PLAN` 里的工具（复用 `research.py` 的同一份计划：行情/股东户数/财务/公告检索），日期参数从问题抽取 | 工具结果 + `mcp:tool_name` 来源 |
| `research_agent` | 通过 MCP `search_documents` 检索公告，返回 Top 引用 | `doc_id` / `citation` |
| `analysis_agent` | **只汇总上游 status=ok 的消息**，合并证据；不引入新事实、不做主观判断（模板，未接 LLM） | 合并上游 evidence 去重（最多 8 条） |

finalize 额外处理：降级说明、`subjective` 标记时的「仅客观数据、不做主观判断」声明、引用去重拼接。

## 6. 文件与改动

| 文件 | 改动 |
|---|---|
| `src/graph/multi_agent.py` | 新增：supervisor 图、AgentMessage、handoff、预算/超时/降级、三个真实 Agent、`run_supervisor` |
| `src/graph/state.py` | 新增阶段三字段（agent_messages/handoffs/step_count/step_limit/token_used/token_budget/agent_attempts/current_task_id/next_agent/degraded）；补 `resolve_error`（**踩坑**：字段未声明会被 LangGraph state channel 丢弃，测试当场抓出） |
| `src/config/settings.py` | 新增 4 个多 Agent 约束配置 |
| `src/graph/research.py` | `_TOOL_PLAN` → `TOOL_PLAN`（供 multi_agent 复用，行为不变） |
| `src/multi_agent_demo.py` | 新增演示入口（含 `--step-limit` / `--token-budget` 现场演示降级） |
| `tests/test_multi_agent.py` | 新增 9 个控制流测试 |
| `.env.example` | 补 4 个配置项说明 |

## 7. 运行与实测记录

```bash
uv run python -m src.multi_agent_demo                                # 三个典型问题
uv run python -m src.multi_agent_demo --question "银信科技股价是多少？"
uv run python -m src.multi_agent_demo --question "…" --step-limit 0   # 现场演示预算降级
```

真实 pgvector + MCP 环境实测（2026-12-20）：

| 问题 | intent | 路径 | step / token | 结果 |
|---|---|---|---|---|
| 银信科技股价是多少？ | tool_structured | data → analysis | 2 / 251 | 东财行情接口 `Remote end closed` 降级（如实写「不可用」），股东户数/财务真实返回；degraded=False |
| 银信科技2025年年度报告的审计意见是什么？ | rag | research → analysis | 2 / 325 | 冷启动 27.9s（超时 30s 内）；命中 5 条公告证据；degraded=False |
| 银信科技营收同比和业务进展如何？ | mixed | data → research → analysis | 3 / 639 | 三 Agent 全 ok；工具数据与公告引用合并；degraded=False |
| 同上 + `--step-limit 0` | mixed | 直接 finalize | 0 / 0 | handoff `supervisor→finalize(budget_exceeded)`、degraded=True、回答含降级说明 |

## 8. 测试

`tests/test_multi_agent.py`（9 个，全部通过；全套 **32 passed / 1 skipped**）：

- plan 按 intent 映射 specialist 顺序；
- mixed 完整 handoff 轨迹 + AgentMessage 字段契约；
- 失败重试一次后成功；重试耗尽跳过并继续后续子任务；
- step 上限触发降级收尾；token 预算超限触发降级；
- 单 Agent 超时不挂起、标 timeout、不重试、后续照常；
- 未识别公司时写入 `resolve_error` 且不崩溃；
- `estimate_tokens` 单调性。

## 9. 诚实边界与生产差距

- **planner 是确定性规则**，不是 LLM 动态拆解；好处是可复现、可测试，代价是复杂开放问题拆解能力有限。生产换 LLM planner 时协议与图不变，但需要另建规划评测。
- **analysis_agent 是模板汇总**，不做数值计算与结论推断（数值推理评测在阶段二 `eval/` 独立做）。
- **token 是字符近似估算**，不是真实 tokenizer/计费口径；生产应换模型 tokenizer 与账单口径。
- **串行执行**：mixed 的 data 与 research 本可并行（设计方案的 `Send` fan-out），当前按顺序执行以简化 budget 记账；并行化需要处理 reducer 合并与并发预算扣减。
- ~~**checkpointer 仍是 MemorySaver**（内存，进程退出即丢）；PostgresSaver 断点续跑属阶段四。~~ **阶段四已补齐**：默认 `PostgresSaver` 跨进程断点续跑 + `human_review` 真 `interrupt()` + specialist 幂等账本，见 `docs/06-reliability-hitl.md`。
- **无 LangSmith/OTel 可视化**：当前 trace 是字符串 + 结构化 handoffs，可回放但需自己做视图。
- **DeepAgents / AutoGen 对比未实现**：前者只有方案（`docs/02-deepagents-comparison-plan.md`），后者已归档（继任者 Microsoft Agent Framework）。

## 10. 下一步

1. ~~**阶段四（可靠性 + 人工介入）**：`interrupt()` 人工确认、`Command(resume=...)`、PostgresSaver 断点续跑、task_id 幂等。~~ ✅ 已完成，见 `docs/06-reliability-hitl.md`；supervisor 图新增 `human_review`（approve / reject 退回重做 / 终拒）与幂等账本。
2. **DeepAgents 对比模块**：`experiments/` 隔离 + `compare` 可选依赖 + 真模型 key（目前环境未装 `deepagents`）。
3. 可选优化：mixed 用 `Send` 并行 fan-out；planner 切 LLM；LangSmith trace。

---

*本文档为求职面试项目实现记录，不构成任何投资建议。*
