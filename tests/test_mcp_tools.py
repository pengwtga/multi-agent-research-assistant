"""MCP 工具契约测试：golden 输入/输出，防 schema 漂移与字段错乱。

用注入 stub provider（不依赖东财网络，CI 稳定）。真实连通性另由 eval/evaluate_tools.py 的
"调用成功率"指标覆盖。
"""
from __future__ import annotations

import pytest

from src.mcp_server import tools
from src.mcp_server.providers import QuoteProvider


class StubProvider(QuoteProvider):
    name = "stub"

    def get_quote(self, code: str) -> dict:
        if code == "300231":
            return {
                "error_code": "OK", "code": code, "name": "银信科技",
                "price": 7.74, "change_pct": -1.2, "pe": 28.6,
                "mkt_cap_yi": 34.4, "source": "stub",
            }
        return {"error_code": "NOT_FOUND", "message": f"未找到 {code}"}

    def get_shareholder_count(self, code: str, date: str | None = None) -> dict:
        return {
            "error_code": "OK", "code": code, "name": "银信科技",
            "end_date": "2026-09-30", "holder_num": 51234,
            "holder_num_change": -3.2, "avg_hold_num": 12500,
            "note": "stub", "source": "stub", "date_arg": date,
        }

    def get_financials(self, code: str, period: str = "latest") -> dict:
        return {
            "error_code": "OK", "code": code, "name": "银信科技",
            "report_date": "2026-09-30", "revenue": 1080345723.22,
            "net_profit": 31669344.94, "gross_margin": 17.94,
            "eps": 0.0713, "revenue_yoy": -14.4, "profit_yoy": -39.89,
            "source": "stub",
        }


@pytest.fixture(autouse=True)
def _inject_stub():
    tools.set_provider(StubProvider())
    yield
    tools.set_provider(None)


def test_quote_golden():
    r = tools.get_stock_quote("300231")
    assert r["error_code"] == "OK"
    assert r["name"] == "银信科技"
    assert r["price"] == 7.74
    assert "mkt_cap_yi" in r and "pe" in r


def test_quote_invalid_code():
    r = tools.get_stock_quote("abc")
    assert r["error_code"] == "INVALID_CODE"


def test_quote_not_found():
    assert tools.get_stock_quote("999999")["error_code"] == "NOT_FOUND"


def test_shareholder_count_with_date():
    r = tools.get_shareholder_count("300231", "2026-11-30")
    assert r["error_code"] == "OK"
    assert r["date_arg"] == "2026-11-30"   # 日期参数确实透传到 provider
    assert r["holder_num"] == 51234


def test_financials_fields():
    r = tools.get_financial_indicators("300231")
    assert r["error_code"] == "OK"
    assert r["revenue_yoy"] == -14.4 and r["profit_yoy"] == -39.89


def test_tool_error_degrades(monkeypatch):
    class Boom(QuoteProvider):
        name = "boom"
        def get_quote(self, code): raise RuntimeError("upstream down")
        def get_shareholder_count(self, code, date=None): return {}
        def get_financials(self, code, period="latest"): return {}
    tools.set_provider(Boom())
    r = tools.get_stock_quote("300231")
    assert r["error_code"] == "TOOL_ERROR"
