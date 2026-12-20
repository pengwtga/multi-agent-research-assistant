"""supervisor 多 Agent 控制流测试：注入假 specialist，验证 handoff / 重试 / 预算 / 超时。

不依赖 MCP 网络与向量库：真实 agent 的连通性由端到端演示与工具评测覆盖，
这里只测编排控制流本身（确定性、可复现）。
"""
from __future__ import annotations

import asyncio
import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.graph.idempotency import MemoryLedger
from src.graph.multi_agent import build_supervisor_graph, estimate_tokens, make_plan

MIXED_Q = "银信科技营收同比和业务进展如何？"      # 结构化词 + 事件词 → mixed
TOOL_Q = "银信科技股价是多少？"                 # 强结构化 → tool_structured
RAG_Q = "公司公告的担保事项有哪些？"             # 无工具词 → rag


def _build(**kwargs):
    """测试统一注入 MemorySaver + MemoryLedger，不依赖 Postgres。"""
    kwargs.setdefault("checkpointer", MemorySaver())
    kwargs.setdefault("ledger", MemoryLedger())
    return build_supervisor_graph(**kwargs)


def _ok(role: str, content: str | None = None, calls: list | None = None):
    async def fn(state):
        if calls is not None:
            calls.append(role)
        return {
            "status": "ok",
            "content": content or f"{role} 结果",
            "evidence": [{"citation": f"{role}-引用"}],
        }

    return fn


async def _run(graph, question: str) -> dict:
    """跑到结束：遇到人工确认 interrupt 自动 approve（阶段四默认需要人工确认）。"""
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = await graph.ainvoke(
        {"question": question, "trace": [], "handoffs": [], "agent_messages": []},
        config=cfg,
    )
    for _ in range(5):
        if "__interrupt__" not in result:
            break
        result = await graph.ainvoke(
            Command(resume={"decision": "approve", "approver": "pytest", "feedback": ""}),
            config=cfg,
        )
    return result


def test_plan_maps_intent_to_specialist_order():
    assert [t["role"] for t in make_plan("rag", "q")] == ["research", "analysis"]
    assert [t["role"] for t in make_plan("tool_structured", "q")] == ["data", "analysis"]
    assert [t["role"] for t in make_plan("tool_event", "q")] == ["data", "analysis"]
    assert [t["role"] for t in make_plan("mixed", "q")] == ["data", "research", "analysis"]
    assert [t["id"] for t in make_plan("mixed", "q")] == ["t1", "t2", "t3"]


def test_mixed_plan_handoff_order_and_protocol():
    """mixed：data → research → analysis，全链路 handoff 可追溯，消息协议字段齐全。"""
    calls: list[str] = []
    graph = _build(
        agents={"data": _ok("data", calls=calls), "research": _ok("research", calls=calls),
                "analysis": _ok("analysis", "综合分析结果", calls=calls)}
    )
    result = asyncio.run(_run(graph, MIXED_Q))

    assert calls == ["data", "research", "analysis"]
    assert result["intent_type"] == "mixed"
    assert result["degraded"] is False
    assert result["step_count"] == 3

    # 移交轨迹：supervisor 派发 → specialist 回执 → … → human_review → finalize
    pairs = [(h["from"], h["to"]) for h in result["handoffs"]]
    assert pairs == [
        ("supervisor", "data"), ("data", "supervisor"),
        ("supervisor", "research"), ("research", "supervisor"),
        ("supervisor", "analysis"), ("analysis", "supervisor"),
        ("supervisor", "human_review"), ("human_review", "finalize"),
    ]
    for h in result["handoffs"]:
        assert {"from", "to", "task_id", "reason"} <= set(h) | {"status"}

    # 统一消息协议
    msgs = result["agent_messages"]
    assert [m["task_id"] for m in msgs] == ["t1", "t2", "t3"]
    assert [m["role"] for m in msgs] == ["data", "research", "analysis"]
    for m in msgs:
        assert {"task_id", "role", "content", "evidence", "status"} <= set(m)
        assert m["status"] == "ok"
        assert isinstance(m["evidence"], list)
        assert m["tokens"] > 0 and m["elapsed_ms"] >= 0

    assert "综合分析结果" in result["answer"]
    assert "引用：" in result["answer"]


def test_failed_agent_retried_once_then_succeeds():
    calls: list[int] = []

    async def flaky(state):
        calls.append(1)
        if len(calls) == 1:
            return {"status": "error", "content": "上游超时", "evidence": []}
        return {"status": "ok", "content": "重试成功", "evidence": [{"citation": "c1"}]}

    graph = _build(
        agents={"data": flaky, "analysis": _ok("analysis", "分析收尾")}
    )
    result = asyncio.run(_run(graph, TOOL_Q))

    assert result["intent_type"] == "tool_structured"
    assert len(calls) == 2
    t1 = [m for m in result["agent_messages"] if m["task_id"] == "t1"]
    assert [m["status"] for m in t1] == ["error", "ok"]
    assert any(h.get("reason") == "retry" and h.get("to") == "data" for h in result["handoffs"])
    assert result["step_count"] == 3  # 2 次 data + 1 次 analysis
    assert "分析收尾" in result["answer"]


def test_retry_exhausted_then_continues_to_next_subtask():
    calls: list[int] = []

    async def always_fail(state):
        calls.append(1)
        return {"status": "error", "content": "持续失败", "evidence": []}

    graph = _build(
        agents={"data": always_fail, "analysis": _ok("analysis", "仅基于剩余信息")}
    )
    result = asyncio.run(_run(graph, TOOL_Q))

    # 1 次首派 + max_agent_retries(默认 1) 次重试 = 2 次，之后跳过 data 继续 analysis
    assert len(calls) == 2
    t1 = [m for m in result["agent_messages"] if m["task_id"] == "t1"]
    assert len(t1) == 2 and all(m["status"] == "error" for m in t1)
    assert any(m["role"] == "analysis" for m in result["agent_messages"])
    assert result["degraded"] is False
    assert "仅基于剩余信息" in result["answer"]


def test_step_limit_degrades_and_stops_loop():
    """step 上限=1：mixed 三步计划只跑完 data，下一步被预算检查拦下 → 降级收尾。"""
    graph = _build(
        agents={"data": _ok("data", "已有数据"), "research": _ok("research"), "analysis": _ok("analysis")},
        step_limit=1,
    )
    result = asyncio.run(_run(graph, MIXED_Q))

    assert result["degraded"] is True
    assert result["step_count"] == 1
    assert [m["role"] for m in result["agent_messages"]] == ["data"]
    budget = [h for h in result["handoffs"] if h["reason"] == "budget_exceeded"]
    assert budget and budget[-1]["to"] == "human_review"
    assert result["human_decision"] == "approve"  # 降级也经过人工确认
    assert "已有数据" in result["answer"]
    assert "降级回答" in result["answer"]


def test_token_budget_degrades_after_exceeding():
    """token 预算=10：第一步长输出即超预算，下一步不派发、降级收尾。"""

    async def verbose(state):
        return {"status": "ok", "content": "长" * 50, "evidence": []}

    graph = _build(
        agents={"data": verbose, "analysis": _ok("analysis")},
        token_budget=10,
    )
    result = asyncio.run(_run(graph, TOOL_Q))

    assert result["degraded"] is True
    assert result["token_used"] > 10
    assert result["step_count"] == 1
    assert [m["role"] for m in result["agent_messages"]] == ["data"]
    assert any(
        h["reason"] == "budget_exceeded" and h["to"] == "human_review"
        for h in result["handoffs"]
    )


def test_agent_timeout_does_not_hang_and_marks_timeout():
    async def slow(state):
        await asyncio.sleep(1.0)
        return {"status": "ok", "content": "太慢了", "evidence": []}

    graph = _build(
        agents={"research": slow, "analysis": _ok("analysis", "超时后的兜底分析")},
        agent_timeout=0.05,
    )
    result = asyncio.run(_run(graph, RAG_Q))

    msgs = result["agent_messages"]
    assert msgs[0]["role"] == "research" and msgs[0]["status"] == "timeout"
    # 超时不重试（避免在慢依赖上反复烧预算），直接走下一步
    assert len([m for m in msgs if m["role"] == "research"]) == 1
    assert msgs[-1]["role"] == "analysis" and msgs[-1]["status"] == "ok"
    assert result["step_count"] == 2
    assert result["degraded"] is False
    assert "超时后的兜底分析" in result["answer"]


def test_unknown_company_sets_resolve_error_without_crash():
    graph = _build(
        agents={"research": _ok("research"), "analysis": _ok("analysis")}
    )
    result = asyncio.run(_run(graph, "公司公告的担保事项有哪些？"))

    assert result["stock_code"] == ""
    assert result["resolve_error"]
    assert result["intent_type"] == "rag"


def test_estimate_tokens_monotonic():
    assert estimate_tokens("") == 0
    assert estimate_tokens("你好") == 2
    assert estimate_tokens("abcdefgh") == 2
    assert estimate_tokens("a" * 100) > estimate_tokens("a" * 10)
