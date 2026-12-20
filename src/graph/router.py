"""条件路由：审核节点的出口，决定 pass / 回退重做 / 超限升级。

这是"审核回边"的核心。超限后不再回退，转升级出口（阶段一直接进人工确认，
阶段四接真 interrupt 等待人工裁决），从而保证图不会死循环。
"""
from __future__ import annotations

from src.config.settings import get_settings
from src.graph.state import AgentState

PASS = "pass"
RETRY = "retry"
ESCALATE = "escalate"

# 人工确认之后的出口
REWORK = "rework"   # 人工退回：经 increment_retry 回边重做
DONE = "done"       # 人工通过 / 重做预算用尽终拒：结束


def route_after_review(state: AgentState) -> str:
    """审核后路由：
    - pass：通过，进人工确认
    - retry：不通过且未超限，回退重新汇聚修订
    - escalate：不通过且已超限，升级人工处理，停止自动循环
    """
    if state.get("review_status") == "pass":
        return PASS
    max_retries = get_settings().max_retries
    if state.get("retry_count", 0) < max_retries:
        return RETRY
    return ESCALATE


def route_after_human_confirm(state: AgentState) -> str:
    """人工确认后路由：
    - 人工通过（approve）→ 结束；
    - 人工拒绝且仍有自动重试额度（rejection_final 为假）→ 回退重做；
    - 人工拒绝且重试预算已用尽（rejection_final 为真）→ 结束（review_status=rejected）。
    """
    if state.get("human_decision") == "reject" and not state.get("rejection_final"):
        return REWORK
    return DONE
