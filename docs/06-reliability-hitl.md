# 阶段四：可靠性与人工介入（interrupt / PostgresSaver / 幂等）

> 目标：把「人工确认」从占位变成真挂起-恢复，把状态从内存搬到 Postgres 支持跨进程断点续跑，
> 并给 specialist 加 `task_id` 级幂等账本，防止续跑/重放/退回重做导致重复副作用。
>
> 验证结果：`uv run pytest` **47 passed, 1 skipped**（新增 `tests/test_stage4.py` 15 个测试）；
> 真实 Postgres 上跨 3 个独立进程完成「挂起 → 退回重做 → 再挂起 → 通过」全流程。

## 1. 三件事与职责边界

| 机制 | 解决什么 | 关键组件 | 状态存哪 |
|---|---|---|---|
| `interrupt()` 人工确认 | 关键决策点暂停，等人给 `approve/reject` | 主图 `human_confirm`、supervisor 图 `human_review` | 由 checkpointer 持久化挂起点 |
| PostgresSaver 断点续跑 | 进程退出/重启后从挂起点继续 | `src/graph/checkpoint.py`（连接池 + `PostgresSaver` + `ThreadedCheckpointer`） | Postgres `agent_runtime` schema |
| task_id 幂等账本 | 重复提交/重放不重复触发 specialist 副作用 | `src/graph/idempotency.py`（`claim → complete/fail` + 租约） | Postgres `agent_task_ledger` 或内存 |

三者是正交的：**checkpointer 保证「能恢复到哪」**，**interrupt 决定「什么时候停」**，**幂等账本保证「重放不重复干活」**。

## 2. 状态机（两张图）

### 2.1 主图（阶段一骨架 + 人工确认回边）

```mermaid
stateDiagram-v2
    [*] --> intent --> plan --> dispatch --> aggregate --> review
    review --> human_confirm: pass
    review --> increment_retry: retry（retry_count < max_retries）
    review --> human_confirm: escalate（retry_count 达上限）
    increment_retry --> aggregate
    human_confirm --> [*]: approve
    human_confirm --> increment_retry: reject 且 retry_count < max_retries
    human_confirm --> [*]: reject 且预算用尽（rejection_final）
```

- `human_confirm` 挂起载荷：`question / draft_preview / review_status / review_note / retry_count / escalated / options`。
- 恢复载荷：`"approve"` / `"reject"`，或 `{"decision": "approve|reject", "feedback": "...", "approver": "..."}`。
- 拒绝时若 `retry_count < max_retries`：置 `review_status="fail"` → `increment_retry` → `aggregate` 打「【修订】」标记重做 → 再审核 → 再次挂起确认；预算用尽则 `rejection_final=True`、`review_status="rejected"`，不再回边（**有界**）。
- 升级路径（`escalated=True`）：自动审核连续失败达上限后转人工裁决，人工通过则写回 `review_status="pass"` 并记录裁决意见。

### 2.2 supervisor 多 Agent 图（阶段三 + 人工审核 / 退回重做）

```mermaid
stateDiagram-v2
    [*] --> supervisor
    supervisor --> data: 派发 t1
    supervisor --> research: 派发 t2
    supervisor --> analysis: 派发 t3
    data --> supervisor
    research --> supervisor
    analysis --> supervisor
    supervisor --> human_review: 全部子任务结束 / 预算降级
    human_review --> finalize: approve（或免审批路径 auto_approved）
    human_review --> supervisor: reject 且 rework_count ≤ max_review_retries
    human_review --> finalize: reject 且重做次数用尽（rejection_final）
    finalize --> [*]
```

- `human_review` 挂起载荷：`intent_type / company / stock_code / round / degraded / step_count / step_limit / token_used / token_budget / agent_summary / draft_preview`。
- 需要人工确认的条件：`require_approval`（默认 `HUMAN_APPROVAL_REQUIRED=true`）**或**本轮 `degraded=True`（预算/步数/超时降级收尾必须人工确认，即使配置关闭强制审批）。
- 退回重做：清空 `agent_messages` / `agent_attempts` / `degraded`，`rework_count += 1` 回到 `supervisor` 重跑计划；**`step_count` / `token_used` 保持累计不清零**（防止借重做逃预算）。`max_review_retries=1` 时最多退回 1 次，第 2 次拒绝即终拒，回答带「【人工审核未通过，报告未发布】」前缀并保留被退回草稿供审计。

## 3. interrupt 的挂起点与恢复语义（面试必讲）

1. **挂起点在节点内部**：`human_confirm_node` / `human_review_node` 调 `interrupt(payload)` 时抛出内部中断，LangGraph 把「下一节点 = 该节点、待处理 interrupt、当时 state」写入 checkpoint，`invoke` 返回 state + `__interrupt__`，其中 payload 供前端/审批系统展示。
2. **恢复是重跑整个节点**：`Command(resume=...)` 后 LangGraph **从该节点开头重新执行**，`interrupt(payload)` 这次返回 resume 值，节点才继续往下执行。因此：
   - `interrupt()` 之前**不能有任何副作用**（写库、发消息、调外部接口），只能读 state 组装 payload；节点必须幂等。
   - 我们在 `human_review` 里连 `_record` / `_append_handoff` 都放在 `interrupt()` 之后，避免重放时重复写轨迹。
3. **state 如何延续**：checkpoint 保存完整 channel values；resume 时以其为基础继续写入（`human_decision` / `human_feedback` / `approved_by` / `human_decision` 等字段落入 state，并通过 `AgentState` 显式声明，否则会被 state channel 丢弃）。
4. **无效 resume 的处理（真实踩坑）**：
   - 最初在节点里对非法 decision `raise ValueError`。结果任务进入失败态，旧 resume 值卡在 checkpoint 中，之后再发合法的 `Command(resume="approve")` 仍反复抛旧值对应异常，无法自愈。
   - 改为：带 `validation_error` 的 payload **重新 `interrupt()` 询问**（最多 3 次，仍无效按拒绝处理），不抛异常、不破坏 checkpoint。测试 `test_invalid_resume_reasks_then_accepts_valid_decision` 覆盖。
5. **恢复接口是 `graph.invoke(Command(resume=...), config={"configurable": {"thread_id": tid}})`**；`graph.get_state(cfg)` 可随时查看 `snap.next`（下一节点）与 `snap.tasks[].interrupts`（待处理挂起载荷）。

## 4. PostgresSaver：持久化 checkpointer

### 4.1 实现（`src/graph/checkpoint.py`）

- **复用同一个 Postgres 实例**（阶段二 pgvector 容器），但用独立 schema `agent_runtime` 隔离 LangGraph 表，不污染业务表 `document_chunks`：
  - `checkpoints` / `checkpoint_blobs` / `checkpoint_writes` / `checkpoint_migrations` + 幂等表 `agent_task_ledger`。
- 连接方式：`psycopg_pool.ConnectionPool`，`options="-c search_path=agent_runtime"`（经 `make_conninfo` 合并），`autocommit=True`、`prepare_threshold=0`、`row_factory=dict_row`；首次 `PostgresSaver.setup()` 幂等建表/迁移。
- **后端切换与降级**：`CHECKPOINT_BACKEND=postgres`（默认）/`memory`。Postgres 不可用时自动降级 `MemorySaver` 并打 `warning`（日志明确「本次运行断点仅存内存」），保证开发/单测不因数据库未启动而崩。
- **`ThreadedCheckpointer`（真实踩坑）**：`PostgresSaver` 是同步实现，`aget_tuple` 等异步方法直接抛 `NotImplementedError`；而 supervisor 图是 async（`ainvoke` + async 节点）。没有引入 AsyncConnectionPool（会与事件循环绑定，测试里多个 `asyncio.run` 及模块导入期建图都麻烦），而是写了一个 `BaseCheckpointSaver` 适配器：同步方法直接委托，异步方法用 `asyncio.to_thread` 委托到线程池——一套连接池同时服务 sync 主图与 async supervisor 图。
- 生命周期：进程级单例；`close_pools()` 关闭连接池并清缓存（测试可用它模拟「进程退出」）；`atexit` 注册清理。

### 4.2 跨进程验证

`src/hitl_demo.py` 刻意拆成 `start` / `resume` 两个子命令、不同进程执行：

```bash
uv run python -m src.hitl_demo start --question "分析某基金的风险敞口"
# → 停在 human_confirm，打印 thread_id + interrupt payload 后退出
uv run python -m src.hitl_demo resume --thread-id <ID> --decision reject --feedback "请补充风险敞口测算" --approver bob
# → 新进程从 Postgres get_state 读回挂起状态；退回重做后再次挂起（retry_count=1、草稿含【修订】）
uv run python -m src.hitl_demo resume --thread-id <ID> --decision approve --feedback "修订可接受" --approver bob
# → 通过，review_status=pass、rework_count=1
```

真实运行摘要（2026-12-20，本地 Postgres）：

- `start` → `next=('human_confirm',)`，payload `stage=review_passed`、`options=["approve","reject"]`；
- 进程 2 `reject` → 输出新挂起载荷：`draft_chars` 104→119、含「【修订】已根据审核意见补充」、`retry_count=1`；
- 进程 3 `approve` → 完成：`review_status=pass human_decision=approve approved_by=bob retry_count=1 rework_count=1`；
- 强制重做路径 `start` → 挂起 `stage=escalated, retry_count=2`；`resume --decision reject` → `rejection_final=True`、`review_status=rejected`、轨迹 `human_confirm: reject_final`，无回边死循环。
- 落库核对：`agent_runtime` 下 5 张表；`checkpoints` 共 174 行 / 14 个 thread；`agent_task_ledger` 有 `research/done`、`analysis/done` 记录（来自 supervisor 真实运行）。

> 注：checkpointer 负责的是**图状态**（含挂起 interrupt）的持久化；`src/main.py` 与 `src/multi_agent_demo.py` 仍保留一次性运行入口，其中多 Agent 演示默认每问一个随机 thread，并自动按 `--decision` 恢复挂起。

## 5. 幂等账本：防重复副作用

### 5.1 幂等键与状态机

```
幂等键 = thread_id : rework_round : task_id : role
例：hitl-xxx:r0:t1:data
```

- 同一逻辑任务重复提交 → 同一键，`claim` 返回 `done` + 缓存结果，specialist **不再执行**；节点返回 `deduplicated=True` 的消息，追加 `idempotent_hits`，不增加 `step_count` / `token_used`（没有真实计算消耗）。
- 人工退回重做时 `rework_count` 递增 → **新键**（`r1`），允许真正重新执行（有意的新轮次），不会误用旧轮次缓存。
- 只有 `status == "ok"` 才 `complete` 写缓存；`error` / `timeout` 调 `fail` 释放记录，允许后续重试重新 `claim`。
- 账本 `claim` 发现 `running` → 返回 `error` 消息（「幂等锁占用」）交给 supervisor 重试；超时租约（`IDEMPOTENCY_LEASE_SECONDS=120`）防止执行方崩溃后永久锁死。

### 5.2 关键 SQL（`PostgresLedger`）

```sql
-- 原子抢占：插入成功 = 本次执行；冲突 = 已有人执行/完成
INSERT INTO agent_task_ledger (idem_key, thread_id, task_id, role, status)
VALUES (%s, %s, %s, %s, 'running')
ON CONFLICT (idem_key) DO NOTHING
RETURNING idem_key;

-- 冲突后查状态：done 直接复用 result；running 且租约过期则条件抢占
SELECT status, result, EXTRACT(EPOCH FROM (now() - updated_at))
FROM agent_task_ledger WHERE idem_key = %s;

UPDATE agent_task_ledger SET updated_at = now()
WHERE idem_key = %s AND status = 'running'
  AND updated_at < now() - make_interval(secs => %s)
RETURNING idem_key;

-- 成功写入结果 / 失败释放
UPDATE agent_task_ledger SET status='done', result=%s, updated_at=now() WHERE idem_key=%s;
DELETE FROM agent_task_ledger WHERE idem_key=%s AND status='running';
```

- 异步节点里通过 `asyncio.to_thread` 调同步账本方法，避免阻塞事件循环。
- `IDEMPOTENCY_BACKEND=memory` 用 `MemoryLedger`（单测/降级）；Postgres 不可用自动降级并 warning（明确「进程退出即丢，不属于持久幂等」）。

## 6. 配置项（`.env.example` 已同步）

| 变量 | 默认 | 说明 |
|---|---|---|
| `CHECKPOINT_BACKEND` | `postgres` | `postgres`=PostgresSaver；`memory`=MemorySaver |
| `CHECKPOINT_SCHEMA` | `agent_runtime` | LangGraph 表与幂等表所在 schema（白名单校验防注入） |
| `PG_POOL_MAX_SIZE` | `5` | 连接池上限 |
| `PG_CONNECT_TIMEOUT_SECONDS` | `3` | 建池连接超时（超时即降级 MemorySaver） |
| `HUMAN_APPROVAL_REQUIRED` | `true` | supervisor 交付前是否强制人工确认（`degraded` 时无论如何都确认） |
| `MAX_REVIEW_RETRIES` | `1` | supervisor 人工退回重做最大轮数 |
| `IDEMPOTENCY_BACKEND` | `postgres` | 幂等账本后端 |
| `IDEMPOTENCY_LEASE_SECONDS` | `120` | `running` 锁租约 |

## 7. 文件与改动

| 文件 | 改动 |
|---|---|
| `src/graph/checkpoint.py` | 新增：PostgresSaver 连接池/schema 隔离/降级、`ThreadedCheckpointer` 异步适配、`close_pools` |
| `src/graph/idempotency.py` | 新增：`MemoryLedger`、`PostgresLedger`（claim/complete/fail + 租约）、`get_ledger/reset_ledger` |
| `src/graph/state.py` | 新增阶段四字段：`human_decision / human_feedback / approved_by / escalated / rework_count / rejection_final / idempotent_hits` |
| `src/graph/nodes.py` | `human_confirm_node` 改真 `interrupt()`：approve / reject（有额度回退重做、预算尽终拒）、无效 resume 重问 |
| `src/graph/router.py` | 新增 `REWORK / DONE` 与 `route_after_human_confirm` |
| `src/graph/builder.py` | 默认 checkpointer 走 `get_checkpointer()`；human_confirm 后条件边：通过结束 / 退回 `increment_retry` |
| `src/graph/multi_agent.py` | 新增 `human_review` 节点与路由（approve/reject→rework/终拒）、specialist 包装接幂等账本、默认 async 持久化 checkpointer、`run_supervisor_async` 支持自动恢复 |
| `src/config/settings.py` | 新增 8 个阶段四配置项 |
| `src/hitl_demo.py` | 新增跨进程 start/resume 演示入口 |
| `src/main.py`、`src/multi_agent_demo.py` | 适配真实 interrupt（自动/按参数恢复），演示输出人工确认与降级/重做信息 |
| `tests/test_graph.py`、`tests/test_multi_agent.py` | 适配 interrupt、注入 MemorySaver/MemoryLedger、更新 handoff 断言 |
| `tests/test_stage4.py` | 新增 15 个测试（控制流 + PG 集成） |
| `pyproject.toml` / `uv.lock` / `.env.example` | 新增 `langgraph-checkpoint-postgres`、`psycopg-pool` 与阶段四配置样例 |

## 8. 测试

`uv run pytest`：**47 passed, 1 skipped**（skip 为原有需要本地 300 篇语料/模型的用例）。阶段四新增 15 个：

**主图人工确认**（MemorySaver）
- 挂起载荷字段完整 + `get_state` 可见 `next=('human_confirm',)` + approve 恢复；
- reject 退回重做（`retry_count=1`、`rework_count=1`、草稿含【修订】）→ 再次挂起 → approve；
- 升级人工后 reject → 终拒 `rejected`，不无限回边；
- 无效 resume 不抛异常、带 `validation_error` 重问、随后合法 resume 可完成。

**supervisor 人工审核**（MemorySaver + MemoryLedger）
- 挂起载荷含 `agent_summary / draft_preview / round / step_count`，approve 恢复后 handoff 含 `approved`；
- reject 退回：三个 specialist 重跑（调用次数 3→6）、`rework_count=1`、`step_count=6` 不清零、第二轮挂起 `round=2`；
- 第二次 reject → 终拒且回答带「未发布」审计前缀，不再挂起；
- `require_approval=False` 时正常路径自动通过、降级路径仍强制人工确认；
- 幂等：同 thread 重复提交，specialist 调用次数不变、`idempotent_hits` 3 条、`deduplicated=True`、step/token 不增；失败 specialist 释放账本后可重试成功；
- `MemoryLedger` 单元语义（acquired/running/done/fail）。

**Postgres 集成**（需本地 PG，否则 skip）
- 主图：挂起后 `close_pools()` 丢弃图/连接，重新建图 `get_state` 仍见挂起点并 resume 完成；直连 PG 核对 `checkpoints` 行数；
- 账本：`complete` 后 `close_pools()`+`reset_ledger()` 重建实例仍能读到 done 缓存；清理测试行；
- supervisor：async 图在 PG 上挂起 → 模拟重启 → 重建图 resume，specialist 不重跑。

## 9. 面试口径与诚实边界

**要讲清的三点**
1. 挂起点与恢复语义：节点重跑、interrupt 前必须无副作用；人工拒绝是「有界回边」：rework 与自动 retry 分别有上限，终拒为显式终态而非异常。
2. 持久化细节：PostgresSaver 的表/schema、thread_id 作用、sync saver 与 async 图的适配取舍（线程池委托而非双连接池）。
3. 幂等与重做的关系：幂等键含 `rework_round`，所以「重放」不重复副作用，「有意退回重做」能真正重算；失败释放、租约回收。

**当前诚实边界**
- `approver` 只是传入字符串，**没有接 SSO/RBAC 与独立审计表**；生产应在 API 层鉴权并把审批事件写审计日志（当前只存在 state/handoff/trace 里）。
- 幂等账本解决的是「同一逻辑任务的重复执行」，`running` 冲突时返回可重试错误，**不是严格的分布式互斥锁**；租约时钟依赖数据库 `now()`；未做多租户隔离。
- Postgres 不可用会**静默降级 MemorySaver**（打 warning），生产应改成 fail-fast 或显式健康检查；checkpoint 表未配置清理/归档策略。
- 没有 Web 审批 UI / 消息通知，演示走 CLI（`src/hitl_demo.py`）；生产需要审批队列、超时升级、催办。
- supervisor 的 planner 仍是确定性规则；`analysis_agent` 仍是模板汇总；token 是字符近似；mixed 仍串行（`Send` 并行未做）；没有 LangSmith/OTel 可视化。
- 跨进程续跑已用真实多进程验证，但没有做并发压力/故障注入测试。

## 10. 复现命令

```bash
uv sync
cd deploy && docker compose up -d pgvector && cd ..   # 本地 Postgres（阶段二表 + 阶段四 schema 自动建）

uv run pytest                                          # 47 passed, 1 skipped
uv run python -m src.main                              # 主图三条路径（自动 approve）
uv run python -m src.hitl_demo start --question "分析某基金的风险敞口"
uv run python -m src.hitl_demo resume --thread-id <ID> --decision reject --feedback "补充测算" --approver bob
uv run python -m src.hitl_demo resume --thread-id <ID> --decision approve --approver bob

uv run python -m src.multi_agent_demo --question "银信科技2025年年度报告的审计意见是什么？"
uv run python -m src.multi_agent_demo --decision reject --feedback "口径需复核" --no-approval
```

---

*本文档为求职面试项目实现记录，不构成任何投资建议。*
