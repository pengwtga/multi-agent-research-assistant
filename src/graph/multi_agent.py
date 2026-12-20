"""阶段三/四 supervisor 多 Agent 协作图（手写 supervisor + 统一 AgentMessage 协议 + 人工确认 + 幂等）。

拓扑（supervisor 循环，独立于阶段一骨架图与研究图）：
  START → supervisor ─┬─ data     ─┐
                      ├─ research ─┤→ supervisor（每个 specialist 执行完都回到 supervisor 再决策）
                      ├─ analysis ─┘
                      └─ human_review（interrupt 人工确认）─┬─ approve → finalize → END
                                                            ├─ reject  → supervisor（退回重做，有上限）
                                                            └─ reject 且重做用尽 → finalize(rejected) → END

设计要点（面试可讲）：
- supervisor 是唯一决策点：按 plan 生成的 subtasks 顺序分派；每次 handoff 都写轨迹，
  连线固定、决策逻辑集中，可读可测，避免「Agent 互相自由对话跑飞」。
- handoff 消息协议统一（AgentMessage：task_id / role / content / evidence / status），
  不传自由文本；supervisor 只根据 status（ok/error/timeout）决定重试、继续或降级。
- 防跑飞三件套：全局 step 上限、token 预算、单 Agent 超时；任一超限 → 降级收尾，
  在 answer 中明示降级，不静默失败、不死循环。
- 每个 specialist 注入式设计（build_supervisor_graph(agents=...)）：测试注入假 Agent
  验证控制流，真实运行走 FastMCP Client / RAG 检索，二者接口一致。
- 阶段四：human_review 用 interrupt() 挂起，checkpointer 持久化（默认 PostgresSaver）；
  每个 specialist 外面包幂等账本（claim → 执行 → complete/fail），重复提交不重复触发副作用。
"""
from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Awaitable, Callable

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from src.config.settings import get_settings
from src.graph.checkpoint import get_async_checkpointer
from src.graph.idempotency import get_ledger
from src.graph.intent_router import route_intent
from src.graph.state import AgentState
from src.mcp_server.entity import resolve_by_company, resolve_company
from src.observability.logging import get_logger

log = get_logger(__name__)

AgentFn = Callable[[AgentState], Awaitable[dict]]
AgentNode = Callable[[AgentState], Awaitable[AgentState]]

ROLE_LABELS = {"data": "数据Agent", "research": "研报Agent", "analysis": "分析Agent"}

# 意图 → specialist 执行顺序（analysis 永远收尾做综合）
_INTENT_ROLES: dict[str, list[str]] = {
    "rag": ["research", "analysis"],
    "tool_structured": ["data", "analysis"],
    "tool_event": ["data", "analysis"],
    "mixed": ["data", "research", "analysis"],
}


# ===== 消息协议与工具函数 =====
def estimate_tokens(text: str) -> int:
    """轻量 token 估算：非 ASCII 字符按 1 token，ASCII 按 4 字符 1 token。

    用于预算控制——不追求与具体 tokenizer 一致，只要求可复现、零依赖、单调。
    """
    if not text:
        return 0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    ascii_chars = len(text) - non_ascii
    return non_ascii + (ascii_chars + 3) // 4


def make_message(
    task_id: str,
    role: str,
    content: str,
    evidence: list[dict] | None = None,
    status: str = "ok",
) -> dict:
    """构造统一 AgentMessage 协议消息。"""
    return {
        "task_id": task_id,
        "role": role,
        "content": content,
        "evidence": evidence or [],
        "status": status,
    }


def make_plan(intent_type: str, question: str) -> list[dict]:
    """确定性任务规划：按意图决定要哪些 specialist（不调 LLM，可复现）。"""
    roles = _INTENT_ROLES.get(intent_type, ["research", "analysis"])
    return [
        {"id": f"t{i}", "role": role, "query": question}
        for i, role in enumerate(roles, start=1)
    ]


def _record(state: AgentState, name: str, detail: str = "") -> None:
    entry = f"{name}" + (f": {detail}" if detail else "")
    state.setdefault("trace", []).append(entry)
    log.info("multi_agent.node", node=name, detail=detail)


def _append_handoff(
    state: AgentState, src: str, dst: str, task_id: str, reason: str, status: str = ""
) -> None:
    rec = {"from": src, "to": dst, "task_id": task_id or "", "reason": reason}
    if status:
        rec["status"] = status
    state.setdefault("handoffs", []).append(rec)


def _init_budget(state: AgentState, step_limit: int, token_budget: int) -> None:
    """初始化预算与轨迹字段（幂等，供 supervisor 与 agent 包装节点共用）。"""
    state.setdefault("trace", [])
    state.setdefault("agent_messages", [])
    state.setdefault("handoffs", [])
    state.setdefault("agent_attempts", {})
    state.setdefault("step_count", 0)
    state.setdefault("token_used", 0)
    state.setdefault("degraded", False)
    state.setdefault("idempotent_hits", [])
    state.setdefault("rework_count", 0)
    if "step_limit" not in state:
        state["step_limit"] = step_limit
    if "token_budget" not in state:
        state["token_budget"] = token_budget


# ===== 真实 specialist 实现（走真 MCP 协议）=====
def _extract_tool_args(tool_name: str, code: str, question: str) -> dict:
    if tool_name == "search_announcements":
        return {"code": code, "topic": question, "top_k": 5}
    if tool_name == "get_shareholder_count":
        args: dict = {"code": code}
        m = re.search(r"(20\d{2})[年-]?(\d{1,2})[月-]?(\d{1,2})", question)
        if m:
            args["date"] = f"{m.group(1)}{int(m.group(2)):02d}{int(m.group(3)):02d}"
        return args
    return {"code": code}


async def _call_mcp_tool(name: str, args: dict) -> dict:
    from fastmcp import Client
    from src.mcp_server.tools import mcp

    async with Client(mcp) as client:
        resp = await client.call_tool(name, args)
        return resp.structured_content or {"error_code": "TOOL_ERROR", "message": "empty"}


def _format_tool_data(name: str, d: dict) -> str:
    if name == "get_stock_quote":
        return (
            f"{d.get('name')} 最新价 {d.get('price')} 元，涨跌幅 {d.get('change_pct')}%，"
            f"市盈率 {d.get('pe')}，总市值 {d.get('mkt_cap_yi')} 亿元。"
        )
    if name == "get_shareholder_count":
        ratio, change = d.get("holder_num_ratio"), d.get("holder_num_change")
        delta = (f"较上期 {float(ratio):.2f}%" if ratio is not None
                 else f"较上期变化 {change} 户")
        return f"截至 {d.get('end_date')}，股东户数 {d.get('holder_num')} 户（{delta}）。"
    if name == "get_financial_indicators":
        return (
            f"{d.get('report_date')} 报告期：营收 {d.get('revenue')} 元，"
            f"净利润 {d.get('net_profit')} 元，毛利率 {d.get('gross_margin')}%，"
            f"营收同比 {d.get('revenue_yoy')}%。"
        )
    if name == "search_announcements":
        ev = d.get("results", [])
        if not ev:
            return "未检索到该公司的相关公告。"
        titles = "；".join(x.get("citation", x.get("doc_id", "")) for x in ev[:3])
        return f"相关公告：{titles}。"
    return str(d)


async def data_agent(state: AgentState) -> dict:
    """数据 Agent：通过 FastMCP Client 调结构化/事件工具，结果转成一条 AgentMessage。"""
    code = state.get("stock_code", "")
    if not code:
        return {
            "status": "error",
            "content": f"实体解析失败：{state.get('resolve_error', '未识别到公司')}",
            "evidence": [],
        }
    from src.graph.research import TOOL_PLAN

    tool_names = TOOL_PLAN.get(state.get("intent_type", "tool_structured"), [])
    lines: list[str] = []
    evidence: list[dict] = []
    any_ok = False
    for name in tool_names:
        args = _extract_tool_args(name, code, state["question"])
        data = await _call_mcp_tool(name, args)
        if data.get("error_code") != "OK":
            lines.append(f"{name} 不可用：{data.get('message', data.get('error_code'))}")
            continue
        any_ok = True
        lines.append(_format_tool_data(name, data))
        if name == "search_announcements":
            for r in data.get("results", [])[:5]:
                evidence.append({
                    "source": "announcement",
                    "doc_id": r.get("doc_id"),
                    "citation": r.get("citation"),
                })
        else:
            evidence.append({
                "source": f"mcp:{name}",
                "citation": f"{data.get('name') or code}·{name}",
            })
    return {
        "status": "ok" if any_ok else "error",
        "content": "\n".join(lines) if lines else "未取得任何可用数据。",
        "evidence": evidence,
    }


async def research_agent(state: AgentState) -> dict:
    """研报/公告 Agent：通过 MCP search_documents 检索公告证据并带引用返回。"""
    data = await _call_mcp_tool(
        "search_documents",
        {"query": state["question"], "top_k": get_settings().top_k},
    )
    if data.get("error_code") != "OK":
        return {
            "status": "error",
            "content": f"检索不可用：{data.get('message', data.get('error_code'))}",
            "evidence": [],
        }
    results = data.get("results", [])
    if not results:
        return {"status": "error", "content": "知识库未检索到相关公告证据。", "evidence": []}
    evidence = [
        {"doc_id": r.get("doc_id"), "citation": r.get("citation"), "source": r.get("source")}
        for r in results[:5]
    ]
    cites = "；".join((e.get("citation") or e.get("doc_id") or "") for e in evidence[:3])
    return {
        "status": "ok",
        "content": f"检索到 {len(results)} 条公告证据，Top 引用：{cites}",
        "evidence": evidence,
    }


async def analysis_agent(state: AgentState) -> dict:
    """分析 Agent：只基于上游 ok 的消息汇总（不引入新事实），并合并证据。"""
    upstream = [
        m for m in state.get("agent_messages", [])
        if m.get("role") in ("data", "research") and m.get("status") == "ok"
    ]
    if not upstream:
        return {"status": "error", "content": "无可用上游结果，无法综合分析。", "evidence": []}
    parts = [f"[{ROLE_LABELS.get(m['role'], m['role'])}] {m.get('content', '')}" for m in upstream]
    evidence: list[dict] = []
    for m in upstream:
        for ev in m.get("evidence", []):
            if ev not in evidence:
                evidence.append(ev)
    content = (
        "综合要点：\n" + "\n".join(parts)
        + "\n结论：以上为工具与公告证据的客观汇总，未加入主观判断。"
    )
    return {"status": "ok", "content": content, "evidence": evidence[:8]}


DEFAULT_AGENTS: dict[str, AgentFn] = {
    "data": data_agent,
    "research": research_agent,
    "analysis": analysis_agent,
}


# ===== supervisor 节点（唯一决策点）=====
def _make_supervisor(step_limit: int, token_budget: int):
    def supervisor_node(state: AgentState) -> AgentState:
        _init_budget(state, step_limit, token_budget)

        # 首次进入：意图分流 + 实体解析 + 生成计划
        if not state.get("subtasks"):
            d = route_intent(state["question"])
            state["intent_type"], state["subjective"] = d.intent, d.subjective
            company = state.get("company", "")
            res = resolve_by_company(company) if company else resolve_company(state["question"])
            if res["error_code"] == "OK":
                state["company"] = company or res["company"]
                state["stock_code"] = res["code"]
            else:
                state["stock_code"] = ""
                state["resolve_error"] = res["message"]
            state["subtasks"] = make_plan(state["intent_type"], state["question"])
            _record(
                state,
                "supervisor.plan",
                f"{state['intent_type']} → {[t['role'] for t in state['subtasks']]}",
            )

        msgs = state.get("agent_messages", [])
        retries_max = get_settings().max_agent_retries

        # 选下一个子任务：未执行 → 失败且未超重试上限 → 重试；否则跳过
        chosen = None
        reason = "assign"
        for task in state["subtasks"]:
            tid = task["id"]
            task_msgs = [m for m in msgs if m.get("task_id") == tid]
            if not task_msgs:
                chosen, reason = task, "assign"
                break
            last = task_msgs[-1]
            if last.get("status") == "error":
                attempts = state["agent_attempts"].get(tid, 0)
                if attempts <= retries_max:
                    chosen, reason = task, "retry"
                    break
                continue  # 重试耗尽：跳过，继续下一个子任务
            # ok / timeout：该任务已结束

        if chosen is None:
            state["next_agent"] = "human_review"
            _append_handoff(state, "supervisor", "human_review", "", "all_subtasks_done")
            _record(state, "supervisor.done", "all subtasks done")
            return state

        # 防跑飞：派发前检查全局步数与 token 预算，超限即降级收尾
        if state["step_count"] >= state["step_limit"] or state["token_used"] >= state["token_budget"]:
            state["degraded"] = True
            state["next_agent"] = "human_review"
            _append_handoff(state, "supervisor", "human_review", chosen["id"], "budget_exceeded")
            _record(
                state,
                "supervisor.budget",
                f"step={state['step_count']}/{state['step_limit']} "
                f"token={state['token_used']}/{state['token_budget']}",
            )
            return state

        state["next_agent"] = chosen["role"]
        state["current_task_id"] = chosen["id"]
        state["agent_attempts"][chosen["id"]] = state["agent_attempts"].get(chosen["id"], 0) + 1
        _append_handoff(state, "supervisor", chosen["role"], chosen["id"], reason)
        _record(state, "supervisor.dispatch", f"{chosen['role']} {chosen['id']} ({reason})")
        return state

    return supervisor_node


# ===== specialist 包装：幂等账本 + 超时守卫 + token 记账 + 回执 handoff =====
def _idem_key(state: AgentState, config: RunnableConfig | None, task_id: str, role: str) -> str:
    """幂等键 = thread_id : rework_round : task_id : role。

    同一会话同一轮同一子任务重复提交 → 同一键，命中 done 缓存不再触发 specialist；
    人工退回重做时 rework_count 递增 → 新键，属于有意的新执行轮次。
    """
    thread_id = str(((config or {}).get("configurable") or {}).get("thread_id", "default"))
    round_no = int(state.get("rework_count", 0) or 0)
    return f"{thread_id}:r{round_no}:{task_id}:{role}"


def _wrap_agent(
    role: str,
    fn: AgentFn,
    timeout: float,
    step_limit: int,
    token_budget: int,
    ledger=None,
) -> AgentNode:
    async def node(state: AgentState, config: RunnableConfig) -> AgentState:
        _init_budget(state, step_limit, token_budget)
        task_id = state.get("current_task_id", "")
        key = _idem_key(state, config, task_id, role)
        thread_id = str(((config or {}).get("configurable") or {}).get("thread_id", "default"))
        store = ledger if ledger is not None else get_ledger()

        # 1) claim：已 done → 复用缓存结果（不重复触发副作用）；running → 并发执行中，报错交给 supervisor 重试
        claim = await asyncio.to_thread(
            store.claim, key, {"thread_id": thread_id, "task_id": task_id, "role": role}
        )
        if claim.status == "done" and claim.result:
            msg = dict(claim.result)
            msg["deduplicated"] = True
            state["agent_messages"].append(msg)
            state["idempotent_hits"].append(key)
            _append_handoff(state, role, "supervisor", task_id, "idempotent_cache_hit", status=msg.get("status", "ok"))
            _record(state, f"agent.{role}.cache_hit", f"key={key}")
            return state
        if claim.status == "running":
            msg = make_message(
                task_id=task_id,
                role=role,
                content="幂等锁占用：同一逻辑任务正在其他执行中，未重复触发副作用。",
                evidence=[],
                status="error",
            )
            msg["tokens"] = 0
            msg["elapsed_ms"] = 0
            state["agent_messages"].append(msg)
            state["step_count"] += 1
            _append_handoff(state, role, "supervisor", task_id, "idempotency_in_flight", status="error")
            _record(state, f"agent.{role}", "idempotency_in_flight")
            return state

        # 2) acquired：真正执行（注意 interrupt 重放语义——specialist 与账本配合保证不重复副作用）
        t0 = time.time()
        try:
            raw = await asyncio.wait_for(fn(state), timeout=timeout)
        except asyncio.TimeoutError:
            raw = {
                "status": "timeout",
                "content": f"{ROLE_LABELS.get(role, role)}超时（>{timeout:g}s）",
                "evidence": [],
            }
        except Exception as e:  # Agent 内部异常不拖垮整张图
            raw = {
                "status": "error",
                "content": f"{ROLE_LABELS.get(role, role)}异常：{e}",
                "evidence": [],
            }

        msg = make_message(
            task_id=task_id,
            role=role,
            content=raw.get("content", ""),
            evidence=raw.get("evidence", []) or [],
            status=raw.get("status", "ok"),
        )
        ev_text = " ".join(str(e.get("citation", "")) for e in msg["evidence"] if isinstance(e, dict))
        msg["tokens"] = estimate_tokens(msg["content"] + " " + ev_text)
        msg["elapsed_ms"] = round((time.time() - t0) * 1000)

        state["agent_messages"].append(msg)
        state["step_count"] += 1
        state["token_used"] += msg["tokens"]
        _append_handoff(state, role, "supervisor", task_id, "result", status=msg["status"])
        _record(
            state,
            f"agent.{role}",
            f"status={msg['status']} tokens={msg['tokens']} {msg['elapsed_ms']}ms",
        )

        # 3) 只有成功才写缓存；失败/超时释放记录，允许 supervisor 重试重新 claim
        if msg["status"] == "ok":
            await asyncio.to_thread(store.complete, key, {k: v for k, v in msg.items() if k != "deduplicated"})
        else:
            await asyncio.to_thread(store.fail, key)
        return state

    return node


# ===== 阶段四：人工确认节点（interrupt 挂起 + Command(resume) 恢复）=====
def _parse_decision(resume) -> tuple[str, str, str]:
    """解析人工决策；非法值返回 decision="" 由调用方重新挂起询问（不抛异常）。"""
    if isinstance(resume, str):
        return resume.strip().lower(), "", ""
    if isinstance(resume, dict):
        return (
            str(resume.get("decision", "")).strip().lower(),
            str(resume.get("feedback", "") or ""),
            str(resume.get("approver", "") or ""),
        )
    return "", "", ""


def _draft_from_messages(state: AgentState) -> str:
    """从 specialist 消息组装草稿正文（finalize 与人工确认预览共用）。"""
    msgs = state.get("agent_messages", [])
    analysis_msgs = [m for m in msgs if m.get("role") == "analysis" and m.get("status") == "ok"]
    if analysis_msgs:
        return analysis_msgs[-1]["content"]
    ok_msgs = [m for m in msgs if m.get("status") == "ok"]
    if ok_msgs:
        return "\n".join(
            f"[{ROLE_LABELS.get(m.get('role'), m.get('role'))}] {m.get('content', '')}"
            for m in ok_msgs
        )
    return "暂无可用于回答的数据或证据。"


def _make_human_review(require_approval: bool, max_review_retries: int):
    def human_review_node(state: AgentState) -> AgentState:
        from langgraph.types import interrupt

        # 注意：resume 后本节点从头重跑，interrupt() 之前只能做只读 state 组装，不能有副作用
        settings = get_settings()
        _init_budget(state, state.get("step_limit", settings.multi_agent_step_limit),
                     state.get("token_budget", settings.multi_agent_token_budget))
        msgs = state.get("agent_messages", [])

        # 需要人工确认的条件：配置强制确认，或本轮发生降级收尾（超预算/超时重试用尽）
        needs_approval = bool(require_approval or state.get("degraded"))
        if not needs_approval:
            state["human_decision"] = "approve"
            state["approved_by"] = "auto"
            _append_handoff(state, "human_review", "finalize", "", "auto_approved")
            _record(state, "human_review", "auto_approved")
            return state

        base_payload = {
            "type": "supervisor_human_review",
            "question": state.get("question", ""),
            "intent_type": state.get("intent_type", ""),
            "company": state.get("company", ""),
            "stock_code": state.get("stock_code", ""),
            "round": int(state.get("rework_count", 0) or 0) + 1,
            "degraded": bool(state.get("degraded")),
            "step_count": state.get("step_count", 0),
            "step_limit": state.get("step_limit", 0),
            "token_used": state.get("token_used", 0),
            "token_budget": state.get("token_budget", 0),
            "agent_summary": [
                {"role": m.get("role"), "task_id": m.get("task_id"), "status": m.get("status")}
                for m in msgs
            ],
            "draft_preview": _draft_from_messages(state)[:800],
            "options": ["approve", "reject"],
        }
        resume = interrupt(base_payload)
        decision, feedback, approver = _parse_decision(resume)
        # 无效 resume：不抛异常，带 validation_error 重新挂起（与主图 human_confirm 同策略）
        for attempt in range(1, 4):
            if decision in ("approve", "reject"):
                break
            resume = interrupt(
                {
                    **base_payload,
                    "validation_error": (
                        f"第 {attempt} 次输入无效：{resume!r}，需为 approve / reject 或含 decision 的字典"
                    ),
                }
            )
            decision, feedback, approver = _parse_decision(resume)
        if decision not in ("approve", "reject"):
            decision, feedback, approver = "reject", "人工连续 3 次输入无效，按拒绝处理", ""

        state["human_decision"] = decision
        state["human_feedback"] = feedback
        state["approved_by"] = approver

        if decision == "approve":
            _append_handoff(state, "human_review", "finalize", "", "approved", status="approve")
            _record(
                state,
                "human_review",
                f"approve by={approver or '-'} round={base_payload['round']}",
            )
            return state

        # ===== 人工拒绝 =====
        state["rework_count"] = int(state.get("rework_count", 0) or 0) + 1
        if state["rework_count"] <= max_review_retries:
            # 退回重做：清空 specialist 消息与重试计数；step/token 预算保持累计（防借重做逃预算）
            state["agent_messages"] = []
            state["agent_attempts"] = {}
            state["degraded"] = False
            state["rejection_final"] = False
            state["next_agent"] = ""
            _append_handoff(state, "human_review", "supervisor", "", "rework_requested", status="reject")
            _record(
                state,
                "human_review",
                f"reject→rework({state['rework_count']}) by={approver or '-'}",
            )
        else:
            state["rejection_final"] = True
            _append_handoff(state, "human_review", "finalize", "", "rejected_final", status="reject")
            _record(state, "human_review", f"reject_final by={approver or '-'}")
        return state

    return human_review_node


def _route_from_human_review(state: AgentState) -> str:
    if state.get("human_decision") == "reject" and not state.get("rejection_final"):
        return "rework"
    return "finalize"


# ===== 收尾：组装最终回答（含降级/主观克制/引用/终拒标记）=====
def finalize_node(state: AgentState) -> AgentState:
    msgs = state.get("agent_messages", [])
    body = _draft_from_messages(state)

    if state.get("rejection_final"):
        feedback = state.get("human_feedback") or "未填写意见"
        body = (
            f"【人工审核未通过，报告未发布】审批意见：{feedback}\n"
            "（以下为被退回的草稿，仅供审计）\n" + body
        )
    if state.get("degraded"):
        body += "\n\n说明：本次因预算/步数超限提前终止，以上为基于已完成步骤的降级回答。"
    if state.get("subjective"):
        body += (
            "\n说明：以上仅为客观数据，涉及主观判断/预测的部分不给出确定结论，"
            "请以公司正式披露为准。"
        )

    citations: list[str] = []
    for m in msgs:
        for ev in m.get("evidence", []):
            if isinstance(ev, dict):
                c = ev.get("citation")
                if c and c not in citations:
                    citations.append(c)
    if citations:
        body += "\n\n引用：" + "；".join(citations[:5])

    state["answer"] = body
    state["draft"] = body
    _record(state, "finalize", f"degraded={bool(state.get('degraded'))} messages={len(msgs)}")
    return state


def _route_from_supervisor(state: AgentState) -> str:
    return state.get("next_agent", "human_review")


# ===== 组装图 =====
def build_supervisor_graph(
    agents: dict[str, AgentFn] | None = None,
    *,
    step_limit: int | None = None,
    token_budget: int | None = None,
    agent_timeout: float | None = None,
    checkpointer=None,
    ledger=None,
    require_approval: bool | None = None,
    max_review_retries: int | None = None,
):
    """构建 supervisor 图。可注入 agents / 预算 / 超时 / checkpointer / 幂等账本 / 人工确认策略。

    - checkpointer 默认 PostgresSaver（阶段四），单测注入 MemorySaver。
    - ledger 默认持久化幂等账本（Postgres），单测注入 MemoryLedger。
    - require_approval 默认读 settings.human_approval_required；降级（degraded）时强制人工确认。
    """
    settings = get_settings()
    merged = {**DEFAULT_AGENTS, **(agents or {})}
    limit = settings.multi_agent_step_limit if step_limit is None else step_limit
    budget = settings.multi_agent_token_budget if token_budget is None else token_budget
    timeout = settings.agent_timeout_seconds if agent_timeout is None else agent_timeout
    need_approval = (
        settings.human_approval_required if require_approval is None else require_approval
    )
    review_retries = (
        settings.max_review_retries if max_review_retries is None else max_review_retries
    )
    store = ledger if ledger is not None else get_ledger()
    cp = checkpointer if checkpointer is not None else get_async_checkpointer()

    builder = StateGraph(AgentState)
    builder.add_node("supervisor", _make_supervisor(limit, budget))
    for role in ("data", "research", "analysis"):
        builder.add_node(
            role, _wrap_agent(role, merged[role], timeout, limit, budget, ledger=store)
        )
    builder.add_node("human_review", _make_human_review(need_approval, review_retries))
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        _route_from_supervisor,
        {
            "data": "data",
            "research": "research",
            "analysis": "analysis",
            "human_review": "human_review",
        },
    )
    for role in ("data", "research", "analysis"):
        builder.add_edge(role, "supervisor")
    builder.add_conditional_edges(
        "human_review",
        _route_from_human_review,
        {"rework": "supervisor", "finalize": "finalize"},
    )
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=cp)


# 默认图（与阶段一 graph、research_graph 并列，互不影响）
supervisor_graph = build_supervisor_graph()


async def run_supervisor_async(
    question: str,
    company: str = "",
    *,
    decision: str = "approve",
    feedback: str = "",
    approver: str = "auto",
) -> dict:
    """异步入口：自动处理人工确认挂起（默认 approve；decision=reject 可演示退回/终拒）。"""
    import uuid

    from langgraph.types import Command

    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    result = await supervisor_graph.ainvoke(
        {"question": question, "company": company}, config=config
    )
    for _ in range(5):  # 最多人工确认 5 次，防异常循环
        if "__interrupt__" not in result:
            break
        result = await supervisor_graph.ainvoke(
            Command(resume={"decision": decision, "feedback": feedback, "approver": approver}),
            config=config,
        )
    return result


def run_supervisor(question: str, company: str = "") -> dict:
    """同步入口：跑一次 supervisor 多 Agent 流程，返回最终 state。"""
    return asyncio.run(run_supervisor_async(question, company))
