"""阶段三研究图：RAG + MCP 工具混合编排（独立于阶段一骨架图）。

拓扑：
  START → classify → resolve → route_by_intent
                                  ├─ rag            → rag_node ─────────┐
                                  ├─ tool_structured → tool_node ───────┤
                                  ├─ tool_event      → tool_node ───────┤
                                  └─ mixed           → tool_node → rag_node ┤
                                                                          ↓
                                                                     compose → END

关键点（面试可讲）：
- 工具节点通过 FastMCP Client 走**真 MCP 协议**（list_tools/call_tool），不是 import 函数直调。
- 实体解析先行，解析失败走澄清分支，不猜代码。
- subjective 标记驱动回答克制：工具只给客观事实，主观判断不硬答。
- 每个节点写 trace，复用 trace_id 全链路可追溯。
- 无真 LLM，回答用模板拼接（compose），faithfulness 待 judge 接入。
"""
from __future__ import annotations

import asyncio
import time

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.config.settings import get_settings
from src.graph.intent_router import route_intent
from src.graph.state import AgentState
from src.mcp_server.entity import resolve_by_company, resolve_company
from src.observability.logging import get_logger
from src.rag.retriever import HybridRetriever

log = get_logger(__name__)

# 各意图要调用的 MCP 工具名 + 参数构造（multi_agent 的数据 Agent 复用同一份计划）
TOOL_PLAN: dict[str, list[str]] = {
    "tool_structured": ["get_stock_quote", "get_shareholder_count", "get_financial_indicators"],
    "tool_event": ["search_announcements"],
    "mixed": ["get_shareholder_count", "get_financial_indicators", "search_announcements"],
}


def _record(state: AgentState, name: str, detail: str = "") -> None:
    state.setdefault("trace", []).append(f"{name}" + (f": {detail}" if detail else ""))
    log.info("research.node", node=name, detail=detail)


# ===== 1. 意图分流 =====
def classify_node(state: AgentState) -> AgentState:
    d = route_intent(state["question"])
    state["intent_type"] = d.intent
    state["subjective"] = d.subjective
    _record(state, "classify", f"{d.intent}/subjective={d.subjective}")
    return state


# ===== 2. 实体解析（优先用外部传入 company，否则从文本扫描）=====
def resolve_node(state: AgentState) -> AgentState:
    company = state.get("company", "")
    result = resolve_by_company(company) if company else resolve_company(state["question"])
    if result["error_code"] == "OK":
        state["company"] = company or result["company"]
        state["stock_code"] = result["code"]
        _record(state, "resolve", f"{state['company']}->{state['stock_code']}")
    else:
        # 不猜代码：记录失败，后续工具节点会返回 AMBIGUOUS_ENTITY
        state["stock_code"] = ""
        state["resolve_error"] = result["message"]
        _record(state, "resolve", f"FAILED: {result['error_code']}")
    return state


# ===== 3. 条件边：按意图分流 =====
def route_by_intent(state: AgentState) -> str:
    return state.get("intent_type", "rag")


# ===== 4. 工具节点：FastMCP Client 真协议调用 =====
async def tool_node(state: AgentState) -> AgentState:
    from fastmcp import Client
    from src.mcp_server.tools import mcp

    tools_to_call = TOOL_PLAN.get(state["intent_type"], [])
    code = state.get("stock_code", "")
    topic = state.get("question", "")
    calls: list[dict] = []
    results: list[dict] = []

    if not code:
        err = {"error_code": "AMBIGUOUS_ENTITY", "message": state.get("resolve_error", "实体解析失败")}
        state["tool_results"] = [err]
        _record(state, "tool", "skipped: no stock_code")
        return state

    async with Client(mcp) as client:
        for tool_name in tools_to_call:
            if tool_name == "search_announcements":
                args = {"code": code, "topic": topic, "top_k": 5}
            elif tool_name == "get_shareholder_count":
                args = {"code": code}
                # 抽取问题里的日期（如"截止1130"/"2026年11月30日"）
                import re
                m = re.search(r"(20\d{2})[年-]?(\d{1,2})[月-]?(\d{1,2})", topic)
                if m:
                    args["date"] = f"{m.group(1)}{int(m.group(2)):02d}{int(m.group(3)):02d}"
            else:
                args = {"code": code}

            t0 = time.time()
            try:
                resp = await client.call_tool(tool_name, args)
                data = resp.structured_content or {"error_code": "TOOL_ERROR", "message": "empty"}
            except Exception as e:
                data = {"error_code": "TOOL_ERROR", "message": str(e)}
            elapsed_ms = round((time.time() - t0) * 1000)
            calls.append({"tool": tool_name, "args": args,
                          "error_code": data.get("error_code"), "elapsed_ms": elapsed_ms})
            results.append({"tool": tool_name, "data": data})
            _record(state, f"tool.{tool_name}", f"{data.get('error_code')} {elapsed_ms}ms")

    state["tool_calls"] = calls
    state["tool_results"] = results
    return state


# ===== 5. RAG 节点 =====
async def rag_node(state: AgentState) -> AgentState:
    from fastmcp import Client
    from src.mcp_server.tools import mcp

    async with Client(mcp) as client:
        resp = await client.call_tool(
            "search_documents",
            {"query": state["question"], "top_k": get_settings().top_k},
        )
        data = resp.structured_content or {}
    state["evidence"] = data.get("results", [])
    _record(state, "rag", f"{len(state['evidence'])} chunks")
    return state


# ===== 6. 回答拼装（无 LLM，模板）=====
def compose_node(state: AgentState) -> AgentState:
    parts: list[str] = []
    # 工具结果转自然语言
    for item in state.get("tool_results", []):
        d = item["data"]
        name = item["tool"]
        if d.get("error_code") != "OK":
            parts.append(f"（{name} 不可用：{d.get('message', d.get('error_code'))}）")
            continue
        if name == "get_stock_quote":
            parts.append(
                f"{d.get('name')} 最新价 {d.get('price')} 元，涨跌幅 {d.get('change_pct')}%，"
                f"市盈率 {d.get('pe')}，总市值 {d.get('mkt_cap_yi')} 亿元。"
            )
        elif name == "get_shareholder_count":
            ratio = d.get("holder_num_ratio")
            change = d.get("holder_num_change")
            delta = (f"较上期 {float(ratio):.2f}%" if ratio is not None
                     else f"较上期变化 {change} 户")
            parts.append(f"截至 {d.get('end_date')}，股东户数 {d.get('holder_num')} 户（{delta}）。")
        elif name == "get_financial_indicators":
            parts.append(
                f"{d.get('report_date')} 报告期：营收 {d.get('revenue')} 元，"
                f"净利润 {d.get('net_profit')} 元，毛利率 {d.get('gross_margin')}%，"
                f"营收同比 {d.get('revenue_yoy')}%。"
            )
        elif name == "search_announcements":
            ev = d.get("results", [])
            if ev:
                titles = "；".join(x.get("citation", x.get("doc_id", "")) for x in ev[:3])
                parts.append(f"相关公告：{titles}。")
            else:
                parts.append("未检索到该公司的相关公告。")
        elif name == "search_ir_replies":
            parts.append(f"（互动易回复：{d.get('message')}）")

    # RAG 证据
    if state.get("evidence"):
        cites = "；".join(x.get("citation", "") for x in state["evidence"][:3])
        parts.append(f"公告证据：{cites}。")

    if not parts:
        parts.append("暂无可用数据回答该问题。")

    # C 类克制：主观问题只给客观事实 + 明确说明
    if state.get("subjective"):
        parts.append("\n说明：以上仅为客观数据，涉及主观判断/预测的部分工具无法给出确定结论，请以公司正式披露为准。")

    state["answer"] = "\n".join(parts)
    _record(state, "compose", f"{len(parts)} parts, subjective={state.get('subjective')}")
    return state


def build_research_graph(checkpointer=None):
    """构建研究图（独立，不影响阶段一 graph）。"""
    builder = StateGraph(AgentState)
    builder.add_node("classify", classify_node)
    builder.add_node("resolve", resolve_node)
    builder.add_node("tool", tool_node)
    builder.add_node("rag", rag_node)
    builder.add_node("compose", compose_node)

    builder.add_edge(START, "classify")
    builder.add_edge("classify", "resolve")
    builder.add_conditional_edges(
        "resolve",
        route_by_intent,
        {
            "rag": "rag",
            "tool_structured": "tool",
            "tool_event": "tool",
            "mixed": "tool",
        },
    )
    # mixed 先工具后 RAG，其余工具后直接 compose
    builder.add_conditional_edges(
        "tool",
        lambda s: "rag" if s.get("intent_type") == "mixed" else "compose",
        {"rag": "rag", "compose": "compose"},
    )
    builder.add_edge("rag", "compose")
    builder.add_edge("compose", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())


research_graph = build_research_graph()


def run_research(question: str, company: str = "") -> dict:
    """同步入口：跑一次研究图，返回最终 state。"""
    import uuid
    return asyncio.run(
        research_graph.ainvoke(
            {"question": question, "company": company, "trace": [], "retry_count": 0},
            config={"configurable": {"thread_id": str(uuid.uuid4())}},
        )
    )
