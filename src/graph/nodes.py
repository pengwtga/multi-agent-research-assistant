"""图节点：每个节点做一件事，带超时/重试/轨迹记录。

设计取舍：
- 节点是纯函数式地读写 state，不持有内部状态，方便单测和并行化。
- 每个节点用 with_timeout + retry_with_backoff 包裹核心逻辑，体现生产化意识。
- 每个节点往 state["trace"] 追加一条，便于事后回放（阶段一先做字符串轨迹，
  阶段三换成 LangSmith span）。
"""
from __future__ import annotations

import time

from src.common.retry import new_task_id, retry_with_backoff, with_timeout
from src.config.settings import get_settings
from src.graph import fake_llm
from src.graph.state import AgentState
from src.observability.logging import get_logger

log = get_logger(__name__)


def _decorate(fn):
    """统一套上超时 + 重试。设成工厂以便读取配置。"""
    settings = get_settings()

    retry = retry_with_backoff(
        attempts=2,
        base_delay=0.05,
        exceptions=(Exception,),
    )
    timeout = with_timeout(settings.node_timeout_seconds)
    return retry(timeout(fn))


def _record(state: AgentState, name: str, detail: str = "") -> None:
    entry = f"{name}" + (f": {detail}" if detail else "")
    state.setdefault("trace", []).append(entry)
    log.info("node.executed", node=name, detail=detail)


# ===== 1. 意图识别 =====
def intent_node(state: AgentState) -> AgentState:
    @_decorate
    def _run():
        return fake_llm.mock_intent(state["question"])

    state["intent"] = _run()
    _record(state, "intent", state["intent"])
    return state


# ===== 2. 任务规划 =====
def plan_node(state: AgentState) -> AgentState:
    @_decorate
    def _run():
        return fake_llm.mock_plan(state["question"])

    state["subtasks"] = _run()
    _record(state, "plan", f"{len(state['subtasks'])} subtasks")
    return state


# ===== 3. 分派（阶段一串行执行三个 Agent；阶段三改并行 Send）=====
def dispatch_node(state: AgentState) -> AgentState:
    results = dict(state.get("results", {}))
    for task in state["subtasks"]:
        role = task["role"]

        @_decorate
        def _run(q=task["query"], r=role):
            # 模拟一点耗时，让超时/重试机制有真实意义
            time.sleep(0.01)
            return fake_llm.mock_agent_result(r, q)

        results[role] = _run()
        state["current_role"] = role
        _record(state, f"agent.{role}")
    state["results"] = results
    return state


# ===== 4. 汇聚 =====
def aggregate_node(state: AgentState) -> AgentState:
    @_decorate
    def _run():
        parts = [f"### {role}\n{text}" for role, text in state["results"].items()]
        # 若审核曾要求修订，打上标记供 review 桩识别
        if state.get("review_status") == "fail":
            parts.append("【修订】已根据审核意见补充")
        return "\n\n".join(parts)

    state["draft"] = _run()
    _record(state, "aggregate")
    return state


# ===== 5. 审核 =====
def review_node(state: AgentState) -> AgentState:
    @_decorate
    def _run():
        return fake_llm.mock_review(state["draft"], state["question"])

    status, note = _run()
    state["review_status"] = status
    state["review_note"] = note
    _record(state, "review", status)
    return state


# ===== 6. 人工确认（阶段四：真 interrupt() 挂起 + Command(resume=...) 恢复）=====
# 重要：interrupt() 恢复时会把整个节点函数从头重跑一遍，interrupt() 才返回 resume 值。
# 因此 interrupt() 之前不能有副作用（写库/发请求/改外部状态），节点必须是幂等的；
# 这里 interrupt() 之前只读 state 组装 payload。
def human_confirm_node(state: AgentState) -> AgentState:
    from langgraph.types import interrupt

    settings = get_settings()
    escalated = state.get("review_status") == "fail"  # escalate 出口进来时仍为 fail
    base_payload = {
        "type": "human_confirm",
        "stage": "escalated" if escalated else "review_passed",
        "question": state.get("question", ""),
        "draft_preview": state.get("draft", "")[:500],
        "draft_chars": len(state.get("draft", "")),
        "review_status": state.get("review_status", ""),
        "review_note": state.get("review_note", ""),
        "retry_count": state.get("retry_count", 0),
        "escalated": escalated,
        "options": ["approve", "reject"],
    }

    def _parse(value) -> tuple[str, str, str]:
        if isinstance(value, str):
            return value.strip().lower(), "", ""
        if isinstance(value, dict):
            return (
                str(value.get("decision", "")).strip().lower(),
                str(value.get("feedback", "") or ""),
                str(value.get("approver", "") or ""),
            )
        return "", "", ""

    resume = interrupt(base_payload)
    decision, feedback, approver = _parse(resume)
    # 无效 resume 不抛异常（异常会把任务留在失败态，旧 resume 值卡在 checkpoint 里）；
    # 改为带 validation_error 重新挂起，等人重新给合法决策。最多重问 3 次后按拒绝处理。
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
        decision, feedback, approver = _parse(resume)
    if decision not in ("approve", "reject"):
        decision, feedback, approver = "reject", "人工连续 3 次输入无效，按拒绝处理", ""

    state["human_decision"] = decision
    state["human_feedback"] = feedback
    state["approved_by"] = approver

    if decision == "approve":
        state["escalated"] = escalated
        if escalated:
            # 达重试上限后的人工裁决：置为 pass 并记录裁决意见
            state["review_status"] = "pass"
            state["review_note"] = (
                f"达到重试上限，已升级人工裁决：通过（{approver or '人工'}）"
                + (f"；意见：{feedback}" if feedback else "")
            )
        _record(state, "human_confirm", f"approve by={approver or '-'}")
        return state

    # ===== 人工拒绝 =====
    state["escalated"] = escalated
    state["rework_count"] = state.get("rework_count", 0) + 1
    if state.get("retry_count", 0) < settings.max_retries:
        # 还有自动重试额度：置回 fail 让 aggregate 打【修订】标记后回边重做
        state["rejection_final"] = False
        state["review_status"] = "fail"
        state["review_note"] = f"人工退回（第 {state['rework_count']} 次）：{feedback or '未填写意见'}"
        _record(
            state,
            "human_confirm",
            f"reject→rework({state['rework_count']}) by={approver or '-'}",
        )
    else:
        # 重试预算已用尽：终拒，不再回边，避免死循环
        state["rejection_final"] = True
        state["review_status"] = "rejected"
        state["review_note"] = f"人工拒绝且自动重试预算已用尽：{feedback or '未填写意见'}"
        _record(state, "human_confirm", f"reject_final by={approver or '-'}")
    return state


# ===== 7. 递增重试计数（回边时调用，防止无限循环）=====
def increment_retry_node(state: AgentState) -> AgentState:
    state["retry_count"] = state.get("retry_count", 0) + 1
    _record(state, "increment_retry", f"count={state['retry_count']}")
    return state
