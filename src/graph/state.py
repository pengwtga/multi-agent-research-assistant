"""AgentState：贯穿整张图的状态契约。

用 TypedDict 而非 MessagesState，因为除了对话消息还要携带任务拆解、证据、
审核结论、重试计数等结构化字段——这是投研助手区别于普通聊天 Agent 的关键。
"""
from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langgraph.graph.message import add_messages


class SubTask(TypedDict):
    """单个子任务：由规划节点产出，分派给对应 Agent。"""

    id: str
    role: str  # data / research / analysis
    query: str


class AgentState(TypedDict, total=False):
    """全局状态。所有节点读写同一份，字段含义见注释。"""

    # 对话消息（用 add_messages reducer 追加而非覆盖）
    messages: Annotated[list[Any], add_messages]

    # 用户输入与意图
    question: str
    intent: str

    # 任务规划与分派
    subtasks: list[SubTask]
    current_role: str

    # 各 Agent 产出（role -> 结果文本）
    results: dict[str, str]

    # 汇总与审核
    draft: str
    review_status: str  # pending / pass / fail
    review_note: str

    # 可靠性字段
    retry_count: int  # 回退重做次数，防死循环
    trace_id: str

    # 可观测：节点执行轨迹
    trace: list[str]

    # ===== 阶段三：意图分流 + 工具调用 =====
    intent_type: str          # rag / tool_structured / tool_event / mixed
    subjective: bool          # 是否含主观评价（需要回答克制）
    company: str              # 解析出的公司名
    stock_code: str           # 解析出的 6 位代码
    resolve_error: str        # 实体解析失败原因（未声明会被 LangGraph state 丢弃）
    tool_calls: list[dict]    # 工具调用记录 [{tool, args, error_code, elapsed_ms}]
    tool_results: list[dict]  # 工具返回的结构化结果
    evidence: list[dict]      # RAG 证据片段
    answer: str               # 最终自然语言回答（模板拼接；无 LLM 时）

    # ===== 阶段三：supervisor 多 Agent 协作 =====
    # 统一消息协议：每条 AgentMessage = {task_id, role, content, evidence, status, tokens, elapsed_ms}
    # status 取值：ok / error / timeout；supervisor 只看 status 决定重试/继续/降级，不解析自由文本
    agent_messages: list[dict]
    handoffs: list[dict]      # 移交轨迹 [{from, to, task_id, reason[, status]}]
    current_task_id: str      # supervisor 当前分派的子任务 id
    step_count: int           # 已执行 specialist 步数（全局，防跑飞）
    step_limit: int           # 步数上限
    token_used: int           # 已消耗 token（字符近似估算）
    token_budget: int         # token 预算
    agent_attempts: dict[str, int]  # task_id -> 已派发次数（重试上限控制）
    next_agent: str           # supervisor 决策出口：data / research / analysis / human_review
    degraded: bool            # 是否因预算/步数超限降级为「部分结果直接回答」

    # ===== 阶段四：人工介入（interrupt/resume）=====
    human_decision: str       # "" 未决 / approve / reject（resume 时写入）
    human_feedback: str       # 人工审批意见
    approved_by: str          # 审批人标识（演示用字符串；生产应接 SSO 身份）
    escalated: bool           # 是否因自动重试耗尽升级到人工
    rework_count: int         # 人工退回重做次数（与自动审核 retry_count 独立计数）
    rejection_final: bool     # 人工最终拒绝（重做预算用尽），不再回退

    # ===== 阶段四：幂等 =====
    idempotent_hits: list[str]  # 命中幂等缓存的逻辑任务键（本轮未重复触发 specialist 副作用）
