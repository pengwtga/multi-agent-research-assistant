"""MCP 工具定义：行情/股东户数/财务（真实数据源）+ 文档/公告检索。

设计取舍（面试可讲）：
- FastMCP 按类型注解自动生成 JSON Schema（=工具定义含参数 schema）。
- 工具只依赖 QuoteProvider 接口，不绑死厂商；默认东财（免费可用），可切 Tushare。
- 统一 error_code + 异常降级，上游限流/超时被 provider 收敛为结构化错误，不让 Agent 崩溃。
- 每个工具有 golden 契约用例（tests/test_mcp_tools.py），CI 强制跑，防接口漂移。

数据来源为公开接口，仅供面试项目演示，不构成投资建议。
"""
from __future__ import annotations

from typing import Any

from fastmcp import FastMCP

from src.config.settings import get_settings
from src.mcp_server.providers import QuoteProvider, get_provider
from src.observability.logging import get_logger
from src.rag.retriever import HybridRetriever

log = get_logger(__name__)

mcp = FastMCP("research-assistant-tools")

_provider: QuoteProvider | None = None


def get_provider_instance() -> QuoteProvider:
    """首次调用时按配置建 provider（默认东财）。测试可 set_provider 注入桩。"""
    global _provider
    if _provider is None:
        _provider = get_provider("eastmoney")
    return _provider


def set_provider(provider: QuoteProvider | None) -> None:
    """测试/生产切换数据源（如注入 stub、切 Tushare）。"""
    global _provider
    _provider = provider


def _valid_code(code: str) -> bool:
    return bool(code and code.isdigit() and len(code) == 6)


_retriever: HybridRetriever | None = None


def _get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever


# ===== A 层：结构化数据工具（真实数据）=====
@mcp.tool
def get_stock_quote(code: str) -> dict[str, Any]:
    """查询 A 股实时行情：入参 6 位代码，返回名称/最新价/涨跌幅/市盈率PE/总市值(亿元)。"""
    log.info("mcp.tool_call", tool="get_stock_quote", code=code)
    if not _valid_code(code):
        return {"error_code": "INVALID_CODE", "message": "股票代码必须是 6 位数字"}
    try:
        return get_provider_instance().get_quote(code)
    except Exception as e:  # 不让 Agent 崩溃
        log.error("mcp.tool_error", tool="get_stock_quote", error=str(e))
        return {"error_code": "TOOL_ERROR", "message": str(e)}


@mcp.tool
def get_shareholder_count(code: str, date: str | None = None) -> dict[str, Any]:
    """查询股东户数：入参 6 位代码，date 可选(YYYYMMDD 或 YYYY-MM-DD)。
    不传 date 取最新一期；传入则取 <= 该日最近一期（股东户数为不定期披露，非日频）。"""
    log.info("mcp.tool_call", tool="get_shareholder_count", code=code, date=date)
    if not _valid_code(code):
        return {"error_code": "INVALID_CODE", "message": "股票代码必须是 6 位数字"}
    try:
        return get_provider_instance().get_shareholder_count(code, date)
    except Exception as e:
        log.error("mcp.tool_error", tool="get_shareholder_count", error=str(e))
        return {"error_code": "TOOL_ERROR", "message": str(e)}


@mcp.tool
def get_financial_indicators(code: str, period: str = "latest") -> dict[str, Any]:
    """查询财务指标：入参 6 位代码，返回最新报告期营收/净利润(元)/毛利率(%)/每股收益/营收净利同比(%)。"""
    log.info("mcp.tool_call", tool="get_financial_indicators", code=code)
    if not _valid_code(code):
        return {"error_code": "INVALID_CODE", "message": "股票代码必须是 6 位数字"}
    try:
        return get_provider_instance().get_financials(code, period)
    except Exception as e:
        log.error("mcp.tool_error", tool="get_financial_indicators", error=str(e))
        return {"error_code": "TOOL_ERROR", "message": str(e)}


# ===== 通用：文档检索（阶段二已有）=====
@mcp.tool
def search_documents(query: str, top_k: int = 5) -> dict[str, Any]:
    """检索投研文档库（公告），返回带引用来源的相关片段。用于回答需要证据的问题。"""
    log.info("mcp.tool_call", tool="search_documents", query=query[:30])
    if not query or not query.strip():
        return {"error_code": "EMPTY_QUERY", "message": "查询不能为空"}
    try:
        hits = _get_retriever().retrieve(query, top_k=min(top_k, 10))
        return {
            "error_code": "OK",
            "query": query,
            "has_evidence": len(hits) > 0,
            "results": [h.to_dict() for h in hits],
        }
    except Exception as e:
        log.error("mcp.tool_error", tool="search_documents", error=str(e))
        return {"error_code": "TOOL_ERROR", "message": str(e)}


# ===== B 层：事件/进展检索工具 =====
@mcp.tool
def search_announcements(
    code: str,
    topic: str,
    start_date: str | None = None,
    end_date: str | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """按公司+主题+时间检索公告片段，用于回答定增/诉讼/中标等事件进展问题。
    code 为 6 位代码；topic 为检索主题词；日期格式 YYYY-MM-DD，可选。"""
    log.info("mcp.tool_call", tool="search_announcements", code=code, topic=topic[:20])
    if not _valid_code(code):
        return {"error_code": "INVALID_CODE", "message": "股票代码必须是 6 位数字"}
    if not topic or not topic.strip():
        return {"error_code": "EMPTY_QUERY", "message": "主题不能为空"}
    try:
        # 多召回再按 code + 时间过滤，保证公司锚定（避免省略实体锚定错公司）
        hits = _get_retriever().retrieve(topic, top_k=min(max(top_k * 4, 20), 50))

        def _in_range(h) -> bool:
            if str(h.metadata.get("stock_code", "")) != code:
                return False
            ts = h.metadata.get("date")
            if ts and start_date:
                import datetime as _dt
                d = _dt.datetime.fromtimestamp(ts / 1000).date().isoformat()
                if d < start_date:
                    return False
            if ts and end_date:
                import datetime as _dt
                d = _dt.datetime.fromtimestamp(ts / 1000).date().isoformat()
                if d > end_date:
                    return False
            return True

        filtered = [h for h in hits if _in_range(h)][:top_k]
        return {
            "error_code": "OK",
            "code": code,
            "topic": topic,
            "has_evidence": len(filtered) > 0,
            "note": "按公司代码+时间过滤后的公告片段；事件进展需结合日期判断最新状态",
            "results": [h.to_dict() for h in filtered],
        }
    except Exception as e:
        log.error("mcp.tool_error", tool="search_announcements", error=str(e))
        return {"error_code": "TOOL_ERROR", "message": str(e)}


@mcp.tool
def search_ir_replies(code: str, query: str) -> dict[str, Any]:
    """检索互动易历史回复。当前无稳定公开数据源，显式返回 NOT_AVAILABLE，不编造。
    生产可接巨潮互动易 / 交易所 IR 数据，接口不变。"""
    log.info("mcp.tool_call", tool="search_ir_replies", code=code)
    if not _valid_code(code):
        return {"error_code": "INVALID_CODE", "message": "股票代码必须是 6 位数字"}
    return {
        "error_code": "NOT_AVAILABLE",
        "message": "互动易历史回复无稳定公开数据源，未接入；该问题需人工或交易所 IR 口径确认",
        "code": code,
        "query": query[:200],
    }


if __name__ == "__main__":
    settings = get_settings()
    if settings.mcp_transport == "sse":
        mcp.run(transport="sse", host=settings.mcp_sse_host, port=settings.mcp_sse_port)
    else:
        mcp.run(transport="stdio")
