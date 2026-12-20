# 阶段一实现思路：LangGraph 框架基础

> 目标：手搭一个带条件分支和循环的最小状态图，配好配置、日志、超时重试和测试——不是教程 demo，是带生产化意识的骨架。
> 验证结果：`uv run pytest` 3 passed；`uv run python -m src.main` 三条路径轨迹均正确。

## 1. 技术选型与取舍

| 决策 | 选择 | 理由 |
|---|---|---|
| 包管理 | uv | 快、锁文件可复现 |
| LLM | Fake 模型 | 可复现、零 key；输入决定输出，三条路径可被测试稳定触发 |
| Trace | 仅埋点（structlog + trace_id） | 阶段一先把上下文打通，阶段四接 LangSmith |
| 状态类型 | TypedDict（非 MessagesState） | 除消息外还要携带任务/证据/审核/重试等结构化字段 |
| checkpointer | MemorySaver | 阶段一内存版验证断点续跑；阶段四已默认切换 PostgresSaver（见 `06-reliability-hitl.md`） |

## 2. 图拓扑

```
START → intent → plan → dispatch → aggregate → review
                                      ↑          │
                                      │    route_after_review
                                      │    ├─ pass     → human_confirm → END
                                      │    ├─ retry    → increment_retry ─┘（回边）
                                      │    └─ escalate → human_confirm → END
```

审核回边是核心：`conditional_edge` 返回 pass/retry/escalate 三路；retry 经 `increment_retry` 递增计数后回到 aggregate 重新汇聚。计数封顶（max_retries=2）后走 escalate 出口，保证不死循环。

## 3. 关键实现点

- **状态契约（state.py）**：`AgentState` 定义 10 个字段；`messages` 用 `add_messages` reducer 追加，其余字段覆盖。
- **节点装饰（nodes.py）**：每个节点的核心逻辑统一套 `with_timeout`（ThreadPoolExecutor 软超时）+ `retry_with_backoff`（指数退避+抖动）。只有一个节点函数该装饰器工厂，避免重复。
- **trace 传播（retry.py）**：`trace_id` 用 `contextvars` 传播，`trace_context` 上下文管理器固定一次调用链的 id；structlog 的 processor 自动注入，实现全链路日志关联。
- **Fake 模型（fake_llm.py）**：刻意做成"输入关键词决定输出"——含"一次重做"触发一次回边后通过，"强制重做"持续失败触发上限升级，其余一次通过。这是选 Fake 的核心价值：路径可复现。

## 4. 三条验证路径

| 问题 | 预期 | 实测 |
|---|---|---|
| 分析某基金的风险敞口 | pass，retry=0 | ✓ 审核通过，重试 0 |
| 一次重做：对比两只基金 | pass，retry=1 | ✓ 修订后通过，重试 1 |
| 强制重做：生成季度报告 | 达上限升级，retry=2 | ✓ 升级人工裁决，重试封顶 2 |

轨迹里 `increment_retry` 出现次数 == 上限，证明无死循环。

## 5. 已知取舍与阶段四待办

- `with_timeout` 用线程池软超时，无法强杀线程；受控节点够用，真强杀留到阶段四沙箱。
- ~~`human_confirm` 阶段一是自动放行的占位；阶段四接真 `interrupt()` + `Command(resume=...)` 实现人工挂起恢复。~~ **阶段四已落地**：`human_confirm` 已改为真 `interrupt()`（approve / reject 退回重做 / 预算用尽终拒），默认 PostgresSaver 持久化，演示见 `src/hitl_demo.py` 与 `docs/06-reliability-hitl.md`。
- `trace` 是字符串列表；阶段三换 LangSmith span 做可视化回放。
- Fake 模型阶段二/三替换为真实 LLM，节点接口不变。

## 6. 运行方式

```bash
uv sync
uv run pytest                   # 3 passed
uv run python -m src.main       # 三条路径演示
```

---

*本阶段为求职面试作品，不构成任何投资建议。*
