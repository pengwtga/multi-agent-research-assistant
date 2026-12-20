"""StateGraph 组装：把节点和条件边连成完整工作流。

拓扑（阶段四：human_confirm 接真 interrupt() + 回边重做）：
  START → intent → plan → dispatch → aggregate → review
                                      ↑              │
                                      │        route_after_review
                                      │        ├─ pass     → human_confirm ─┬─ approve → END
                                      │        ├─ retry    → increment_retry ─┘
                                      │        └─ escalate → human_confirm ─┬─ approve → END
                                      │                                     └─ reject（有额度）→ increment_retry → aggregate
                                      └── increment_retry → aggregate        └─ reject（预算尽）→ END(rejected)

- human_confirm 用 langgraph 的 interrupt() 挂起，状态由 checkpointer 持久化；
  恢复时用 Command(resume={"decision": "approve"|"reject", "feedback": ..., "approver": ...})。
- checkpointer 默认 PostgresSaver（阶段四），测试/无 PG 时注入或降级 MemorySaver。
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from src.graph import nodes
from src.graph.checkpoint import get_checkpointer
from src.graph.router import (
    DONE,
    ESCALATE,
    PASS,
    RETRY,
    REWORK,
    route_after_human_confirm,
    route_after_review,
)
from src.graph.state import AgentState


def build_graph(checkpointer=None):
    """构建并返回已编译的图。

    checkpointer 为 None 时走 get_checkpointer()（默认 PostgresSaver，不可用降级 MemorySaver）；
    单测显式传 MemorySaver()，避免依赖数据库。
    """
    cp = checkpointer if checkpointer is not None else get_checkpointer()
    builder = StateGraph(AgentState)

    # 注册节点
    builder.add_node("intent", nodes.intent_node)
    builder.add_node("plan", nodes.plan_node)
    builder.add_node("dispatch", nodes.dispatch_node)
    builder.add_node("aggregate", nodes.aggregate_node)
    builder.add_node("review", nodes.review_node)
    builder.add_node("increment_retry", nodes.increment_retry_node)
    builder.add_node("human_confirm", nodes.human_confirm_node)

    # 主链路
    builder.add_edge(START, "intent")
    builder.add_edge("intent", "plan")
    builder.add_edge("plan", "dispatch")
    builder.add_edge("dispatch", "aggregate")
    builder.add_edge("aggregate", "review")

    # 审核后的条件分支
    builder.add_conditional_edges(
        "review",
        route_after_review,
        {
            PASS: "human_confirm",
            RETRY: "increment_retry",
            ESCALATE: "human_confirm",
        },
    )

    # 人工确认后的条件分支：通过结束；拒绝且有余量回退重做；拒绝且预算用尽结束
    builder.add_conditional_edges(
        "human_confirm",
        route_after_human_confirm,
        {
            REWORK: "increment_retry",
            DONE: END,
        },
    )

    # 回边：修订后重新汇聚
    builder.add_edge("increment_retry", "aggregate")

    return builder.compile(checkpointer=cp)


# 模块级默认图，供 main.py 复用；默认使用持久化 checkpointer
graph = build_graph()
