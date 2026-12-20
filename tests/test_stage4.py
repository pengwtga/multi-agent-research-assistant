"""阶段四测试：interrupt 人工确认 / 退回重做 / 终拒、PostgresSaver 断点续跑、幂等账本。

分两层：
- 控制流层（MemorySaver + MemoryLedger）：确定性验证状态机每个分支，不依赖数据库；
- 持久化层（PostgresSaver + PostgresLedger）：需要本地 Postgres 可用，否则 skip；
  通过 close_pools() 丢弃内存中的图/连接再重建，模拟「进程重启后从 Postgres 续跑」。
"""
from __future__ import annotations

import asyncio
import uuid

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.config.settings import get_settings
from src.graph.builder import build_graph
from src.graph.idempotency import MemoryLedger, PostgresLedger, get_ledger, reset_ledger
from src.graph.multi_agent import build_supervisor_graph

MIXED_Q = "银信科技营收同比和业务进展如何？"  # mixed → data, research, analysis


def _ok(role: str, content: str | None = None, calls: list | None = None):
    async def fn(state):
        if calls is not None:
            calls.append(role)
        return {
            "status": "ok",
            "content": content or f"{role}结果",
            "evidence": [{"citation": f"{role}-cite"}],
        }

    return fn


def _pg_available() -> bool:
    import psycopg

    try:
        with psycopg.connect(get_settings().pg_dsn, connect_timeout=2) as conn:
            conn.execute("SELECT 1").fetchone()
        return True
    except Exception:
        return False


HAS_PG = _pg_available()


# ================= 一、主图人工确认（阶段一图 + interrupt）=================
def _main_graph():
    return build_graph(checkpointer=MemorySaver())


def _start_main(question: str):
    g = _main_graph()
    cfg = {"configurable": {"thread_id": f"stage4-{uuid.uuid4().hex}"}}
    result = g.invoke(
        {"question": question, "review_status": "pending", "retry_count": 0}, config=cfg
    )
    return g, cfg, result


def test_main_pauses_with_payload_and_resumes_on_approve():
    g, cfg, result = _start_main("分析某基金的风险敞口")
    assert "__interrupt__" in result
    intr = result["__interrupt__"][0]
    payload = intr.value
    assert payload["type"] == "human_confirm"
    assert payload["stage"] == "review_passed"
    assert payload["review_status"] == "pass"
    assert payload["draft_preview"] and "【分析】" in payload["draft_preview"]
    assert payload["options"] == ["approve", "reject"]

    # 挂起时状态已持久化：get_state 能看到下一节点与待处理 interrupt
    snap = g.get_state(cfg)
    assert snap.next == ("human_confirm",)
    assert snap.tasks and snap.tasks[0].interrupts

    done = g.invoke(
        Command(resume={"decision": "approve", "feedback": "同意发布", "approver": "alice"}),
        config=cfg,
    )
    assert done["review_status"] == "pass"
    assert done["human_decision"] == "approve"
    assert done["approved_by"] == "alice"
    assert done["human_feedback"] == "同意发布"
    assert "__interrupt__" not in done


def test_main_human_reject_triggers_rework_then_second_confirm():
    g, cfg, result = _start_main("分析某基金的风险敞口")
    assert "__interrupt__" in result

    # 人工退回：还有自动重试额度 → review=fail → increment_retry → aggregate(打【修订】) → review pass → 再次挂起
    again = g.invoke(
        Command(resume={"decision": "reject", "feedback": "请补充风险敞口测算", "approver": "bob"}),
        config=cfg,
    )
    assert "__interrupt__" in again, "退回重做后应再次停在人工确认"
    assert again["retry_count"] == 1
    assert again["rework_count"] == 1
    assert again["rejection_final"] is False
    assert "【修订】" in again["draft"]
    assert again["review_status"] == "pass"
    payload2 = again["__interrupt__"][0].value
    assert payload2["retry_count"] == 1 and payload2["stage"] == "review_passed"
    trace = " ".join(again["trace"])
    assert "human_confirm: reject→rework(1)" in trace
    assert "increment_retry: count=1" in trace

    final = g.invoke(
        Command(resume={"decision": "approve", "feedback": "修订可接受", "approver": "bob"}),
        config=cfg,
    )
    assert "__interrupt__" not in final
    assert final["review_status"] == "pass"
    assert final["human_decision"] == "approve"
    assert "【修订】" in final["draft"]


def test_main_escalated_reject_is_final_without_loop():
    # 强制重做：自动审核永远 fail → 达上限升级人工
    g, cfg, result = _start_main("强制重做：生成季度报告")
    assert "__interrupt__" in result
    payload = result["__interrupt__"][0].value
    assert payload["stage"] == "escalated" and payload["escalated"] is True
    assert payload["retry_count"] == get_settings().max_retries

    # 重试预算已用尽时人工拒绝 → 终拒，不再回边
    final = g.invoke(
        Command(resume={"decision": "reject", "feedback": "质量不合格", "approver": "carol"}),
        config=cfg,
    )
    assert "__interrupt__" not in final
    assert final["review_status"] == "rejected"
    assert final["rejection_final"] is True
    assert "人工拒绝" in final["review_note"]
    assert sum("increment_retry" in t for t in final["trace"]) == get_settings().max_retries


def test_invalid_resume_reasks_then_accepts_valid_decision():
    g, cfg, result = _start_main("分析某基金的风险敞口")
    assert "__interrupt__" in result
    # 非法 decision：不抛异常（不把任务留在失败态），带 validation_error 重新挂起等人重新输入
    again = g.invoke(Command(resume={"decision": "maybe"}), config=cfg)
    assert "__interrupt__" in again
    reask = again["__interrupt__"][0].value
    assert reask["type"] == "human_confirm"
    assert "validation_error" in reask and "maybe" in reask["validation_error"]
    # 重新给合法 decision 后正常继续
    ok = g.invoke(Command(resume="approve"), config=cfg)
    assert ok["review_status"] == "pass"
    assert ok["human_decision"] == "approve"


# ================= 二、supervisor 图人工确认 + 退回重做 =================
def _sup(**kwargs):
    kwargs.setdefault("checkpointer", MemorySaver())
    kwargs.setdefault("ledger", MemoryLedger())
    return build_supervisor_graph(**kwargs)


def _sup_cfg(tid: str | None = None):
    return {"configurable": {"thread_id": tid or f"stage4-sup-{uuid.uuid4().hex}"}}


def test_supervisor_pauses_at_human_review_with_payload():
    graph = _sup(
        agents={"data": _ok("data"), "research": _ok("research"), "analysis": _ok("analysis", "综合分析")}
    )
    cfg = _sup_cfg()
    result = asyncio.run(
        graph.ainvoke(
            {"question": MIXED_Q, "trace": [], "handoffs": [], "agent_messages": []}, config=cfg
        )
    )
    assert "__interrupt__" in result
    payload = result["__interrupt__"][0].value
    assert payload["type"] == "supervisor_human_review"
    assert payload["intent_type"] == "mixed"
    assert payload["round"] == 1
    assert payload["step_count"] == 3
    assert [a["role"] for a in payload["agent_summary"]] == ["data", "research", "analysis"]
    assert payload["draft_preview"] == "综合分析"
    assert payload["degraded"] is False

    snap = graph.get_state(cfg)
    assert snap.next == ("human_review",)

    final = asyncio.run(
        graph.ainvoke(
            Command(resume={"decision": "approve", "feedback": "ok", "approver": "alice"}), config=cfg
        )
    )
    assert "__interrupt__" not in final
    assert final["human_decision"] == "approve"
    assert final["approved_by"] == "alice"
    assert "综合分析" in final["answer"]
    assert final["handoffs"][-1] == {
        "from": "human_review",
        "to": "finalize",
        "task_id": "",
        "reason": "approved",
        "status": "approve",
    }


def test_supervisor_human_reject_reworks_all_specialists_then_approve():
    calls: list[str] = []
    graph = _sup(
        agents={
            "data": _ok("data", "数据v", calls),
            "research": _ok("research", "研报v", calls),
            "analysis": _ok("analysis", "综合分析v", calls),
        }
    )
    cfg = _sup_cfg()
    first = asyncio.run(
        graph.ainvoke(
            {"question": MIXED_Q, "trace": [], "handoffs": [], "agent_messages": []}, config=cfg
        )
    )
    assert "__interrupt__" in first and calls == ["data", "research", "analysis"]

    # 人工退回 → supervisor 重跑三个 specialist（刷新增的 rework 轮次 + 新幂等键）
    second = asyncio.run(
        graph.ainvoke(
            Command(resume={"decision": "reject", "feedback": "重新核对口径", "approver": "bob"}),
            config=cfg,
        )
    )
    assert "__interrupt__" in second, "退回重做后应再次停在人工审核"
    assert calls == ["data", "research", "analysis"] * 2
    assert second["rework_count"] == 1
    assert second["rejection_final"] is False
    assert second["step_count"] == 6  # 预算累计，不因重做清零
    payload2 = second["__interrupt__"][0].value
    assert payload2["round"] == 2
    assert [m["role"] for m in second["agent_messages"]] == ["data", "research", "analysis"]
    reasons = [(h["from"], h["to"], h["reason"]) for h in second["handoffs"]]
    assert ("human_review", "supervisor", "rework_requested") in reasons

    final = asyncio.run(
        graph.ainvoke(Command(resume={"decision": "approve", "approver": "bob"}), config=cfg)
    )
    assert "__interrupt__" not in final
    assert final["human_decision"] == "approve"
    assert "综合分析v" in final["answer"]
    assert final["handoffs"][-1]["reason"] == "approved"


def test_supervisor_second_reject_is_final():
    calls: list[str] = []
    graph = _sup(
        agents={
            "data": _ok("data", calls=calls),
            "research": _ok("research", calls=calls),
            "analysis": _ok("analysis", "草稿结论", calls),
        }
    )
    cfg = _sup_cfg()
    asyncio.run(
        graph.ainvoke(
            {"question": MIXED_Q, "trace": [], "handoffs": [], "agent_messages": []}, config=cfg
        )
    )
    asyncio.run(graph.ainvoke(Command(resume={"decision": "reject", "feedback": "第一次退回"}), config=cfg))
    # 第二次也拒绝：max_review_retries=1 → 终拒，不再挂起、不再重做
    final = asyncio.run(
        graph.ainvoke(Command(resume={"decision": "reject", "feedback": "仍不合格"}), config=cfg)
    )
    assert "__interrupt__" not in final
    assert final["rejection_final"] is True
    assert final["rework_count"] == 2
    assert final["human_decision"] == "reject"
    assert len(calls) == 6
    assert "【人工审核未通过，报告未发布】" in final["answer"]
    assert "仍不合格" in final["answer"]


def test_supervisor_degraded_still_requires_approval_even_if_config_off():
    """require_approval=False 时正常路径免确认，但降级（degraded）必须强制人工确认。"""
    graph = _sup(
        agents={"data": _ok("data", "部分数据"), "analysis": _ok("analysis", "兜底分析")},
        require_approval=False,
        step_limit=1,
    )
    cfg = _sup_cfg()
    question = "银信科技股价是多少？"  # tool_structured → data, analysis
    result = asyncio.run(
        graph.ainvoke(
            {"question": question, "trace": [], "handoffs": [], "agent_messages": []}, config=cfg
        )
    )
    assert "__interrupt__" in result, "降级结果必须经人工确认"
    payload = result["__interrupt__"][0].value
    assert payload["degraded"] is True
    final = asyncio.run(graph.ainvoke(Command(resume="approve"), config=cfg))
    assert final["degraded"] is True
    assert "降级回答" in final["answer"]


def test_supervisor_auto_approve_when_not_required_and_not_degraded():
    graph = _sup(
        agents={"research": _ok("research", "公告检索ok"), "analysis": _ok("analysis", "综合分析")},
        require_approval=False,
    )
    cfg = _sup_cfg()
    result = asyncio.run(
        graph.ainvoke(
            {"question": "公司公告的担保事项有哪些？", "trace": [], "handoffs": [], "agent_messages": []},
            config=cfg,
        )
    )
    assert "__interrupt__" not in result
    assert result["human_decision"] == "approve"
    assert result["approved_by"] == "auto"
    assert result["handoffs"][-1]["reason"] == "auto_approved"
    assert "综合分析" in result["answer"]


# ================= 三、幂等账本 =================
def test_memory_ledger_claim_complete_fail_semantics():
    ledger = MemoryLedger()
    assert ledger.claim("k1").status == "acquired"
    assert ledger.claim("k1").status == "running"  # 执行中：其他调用不得重复执行
    ledger.complete("k1", {"content": "done"})
    hit = ledger.claim("k1")
    assert hit.status == "done" and hit.result == {"content": "done"}

    assert ledger.claim("k2").status == "acquired"
    ledger.fail("k2")  # 失败释放，允许重试重新抢占
    assert ledger.claim("k2").status == "acquired"


def test_supervisor_replay_hits_idempotent_cache_without_rerunning_specialists():
    """同一 thread_id 重复提交：specials 不再被调用，直接复用缓存结果。"""
    calls: list[str] = []
    agents = {
        "data": _ok("data", "数据v", calls),
        "research": _ok("research", "研报v", calls),
        "analysis": _ok("analysis", "综合分析v", calls),
    }
    ledger = MemoryLedger()
    thread_id = f"stage4-idem-{uuid.uuid4().hex}"
    cfg = _sup_cfg(thread_id)

    def fresh_initial() -> dict:  # 每次都是全新的可变容器，避免上一轮状态污染下一轮
        return {"question": MIXED_Q, "trace": [], "handoffs": [], "agent_messages": []}

    graph1 = build_supervisor_graph(agents=agents, checkpointer=MemorySaver(), ledger=ledger)
    first = asyncio.run(graph1.ainvoke(fresh_initial(), config=cfg))
    assert "__interrupt__" in first
    done1 = asyncio.run(graph1.ainvoke(Command(resume="approve"), config=cfg))
    assert done1["human_decision"] == "approve"
    assert calls == ["data", "research", "analysis"]
    assert not done1["idempotent_hits"]

    # 模拟重复提交：新图实例（新 MemorySaver 即无旧 checkpoint 缓存）但共享同一持久幂等账本
    graph2 = build_supervisor_graph(agents=agents, checkpointer=MemorySaver(), ledger=ledger)
    second = asyncio.run(graph2.ainvoke(fresh_initial(), config=cfg))
    assert calls == ["data", "research", "analysis"], "命中幂等缓存时不得再次触发 specialist"
    assert len(second["idempotent_hits"]) == 3
    assert all(k.startswith(thread_id) for k in second["idempotent_hits"])
    assert all(m.get("deduplicated") is True for m in second["agent_messages"])
    assert second["step_count"] == 0 and second["token_used"] == 0
    reasons = [h["reason"] for h in second["handoffs"]]
    assert reasons.count("idempotent_cache_hit") == 3
    done2 = asyncio.run(graph2.ainvoke(Command(resume="approve"), config=cfg))
    assert "综合分析v" in done2["answer"]


def test_failed_specialist_releases_ledger_for_retry():
    calls: list[int] = []

    async def flaky(state):
        calls.append(1)
        if len(calls) == 1:
            return {"status": "error", "content": "第一次失败", "evidence": []}
        return {"status": "ok", "content": "第二次成功", "evidence": []}

    ledger = MemoryLedger()
    graph = build_supervisor_graph(
        agents={"data": flaky, "analysis": _ok("analysis", "收尾")},
        checkpointer=MemorySaver(),
        ledger=ledger,
        require_approval=False,
    )
    cfg = _sup_cfg()
    result = asyncio.run(
        graph.ainvoke(
            {"question": "银信科技股价是多少？", "trace": [], "handoffs": [], "agent_messages": []},
            config=cfg,
        )
    )
    assert len(calls) == 2, "失败后应释放账本，重试能再次执行"
    assert result["idempotent_hits"] == []
    assert any(m["content"] == "第二次成功" for m in result["agent_messages"])


# ================= 四、Postgres 持久化（需要本地 PG，否则 skip）=================
@pytest.mark.skipif(not HAS_PG, reason="本地 Postgres 未启动")
def test_postgres_checkpointer_resumes_across_pool_restart():
    import psycopg

    from src.graph import checkpoint as cp

    cp.close_pools()
    settings = get_settings()
    tid = f"pytest-pg-{uuid.uuid4().hex}"
    cfg = {"configurable": {"thread_id": tid}}

    g1 = build_graph()  # 默认 get_checkpointer() → PostgresSaver
    paused = g1.invoke(
        {"question": "分析某基金的风险敞口", "review_status": "pending", "retry_count": 0},
        config=cfg,
    )
    assert "__interrupt__" in paused

    # 丢弃内存中的图与连接池，模拟进程退出；重新建图只能从 Postgres 读回状态
    cp.close_pools()
    g2 = build_graph()
    snap = g2.get_state(cfg)
    assert snap.next == ("human_confirm",)
    assert snap.tasks and snap.tasks[0].interrupts

    resumed = g2.invoke(
        Command(resume={"decision": "approve", "approver": "pytest-pg"}), config=cfg
    )
    assert resumed["review_status"] == "pass"
    assert resumed["approved_by"] == "pytest-pg"

    # 直连 Postgres 核对 checkpoint 行确实落库
    with psycopg.connect(settings.pg_dsn, autocommit=True) as conn:
        conn.execute(f'SET search_path TO "{settings.checkpoint_schema}"')
        cnt = conn.execute(
            "SELECT count(*) FROM checkpoints WHERE thread_id = %s", (tid,)
        ).fetchone()[0]
    assert cnt >= 2
    cp.close_pools()


@pytest.mark.skipif(not HAS_PG, reason="本地 Postgres 未启动")
def test_postgres_ledger_persists_done_result_across_restart():
    import psycopg

    from src.graph import checkpoint as cp

    cp.close_pools()
    reset_ledger()
    ledger1 = get_ledger()
    assert isinstance(ledger1, PostgresLedger)

    key = f"pytest-ledger-{uuid.uuid4().hex}"
    assert ledger1.claim(key, {"thread_id": "t", "task_id": "t1", "role": "data"}).status == "acquired"
    assert ledger1.claim(key).status == "running"
    msg = {"task_id": "t1", "role": "data", "content": "缓存结果", "status": "ok", "tokens": 3}
    ledger1.complete(key, msg)
    assert ledger1.claim(key).result["content"] == "缓存结果"

    # 丢弃连接池与单例，重建后仍能从 Postgres 读到 done 记录
    cp.close_pools()
    reset_ledger()
    ledger2 = get_ledger()
    hit = ledger2.claim(key)
    assert hit.status == "done" and hit.result["content"] == "缓存结果"

    settings = get_settings()
    with psycopg.connect(settings.pg_dsn, autocommit=True) as conn:
        conn.execute(f'SET search_path TO "{settings.checkpoint_schema}"')
        conn.execute("DELETE FROM agent_task_ledger WHERE idem_key = %s", (key,))
    cp.close_pools()
    reset_ledger()


@pytest.mark.skipif(not HAS_PG, reason="本地 Postgres 未启动")
def test_supervisor_graph_resumes_from_postgres_after_restart():
    from src.graph import checkpoint as cp

    cp.close_pools()
    calls: list[str] = []
    agents = {
        "data": _ok("data", "数据v", calls),
        "research": _ok("research", "研报v", calls),
        "analysis": _ok("analysis", "综合分析v", calls),
    }
    tid = f"pytest-sup-pg-{uuid.uuid4().hex}"
    cfg = {"configurable": {"thread_id": tid}}
    initial = {"question": MIXED_Q, "trace": [], "handoffs": [], "agent_messages": []}

    g1 = build_supervisor_graph(
        agents=agents, checkpointer=None, ledger=MemoryLedger(), require_approval=True
    )
    paused = asyncio.run(g1.ainvoke(initial, config=cfg))
    assert "__interrupt__" in paused
    payload = paused["__interrupt__"][0].value
    assert payload["type"] == "supervisor_human_review"

    cp.close_pools()  # 模拟进程重启
    g2 = build_supervisor_graph(
        agents=agents, checkpointer=None, ledger=MemoryLedger(), require_approval=True
    )
    snap = g2.get_state(cfg)
    assert snap.next == ("human_review",)
    resumed = asyncio.run(
        g2.ainvoke(Command(resume={"decision": "approve", "approver": "pg"}), config=cfg)
    )
    assert "__interrupt__" not in resumed
    assert resumed["human_decision"] == "approve"
    assert "综合分析v" in resumed["answer"]
    assert calls == ["data", "research", "analysis"], "恢复后不应重跑已完成 specialist"
    cp.close_pools()
