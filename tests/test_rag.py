"""阶段二单元测试：切分 / 检索拒答 / MCP 工具。

注意：涉及 pgvector 的测试需要 Docker 容器运行；用 hash embedder 避免依赖 torch。
"""
from __future__ import annotations

import pytest

from src.config.settings import Settings
from src.rag.chunking import chunk_document
from src.rag.embeddings import HashEmbedder
from src.rag.retriever import HybridRetriever


def test_chunking_with_overlap():
    """长文档应切成多个 chunk，且带正确元数据。"""
    text = ("第一段内容。" * 60 + "\n\n" + "第二段内容。" * 60 + "\n\n" + "第三段。" * 60)
    chunks = chunk_document(text, doc_id="d1", source="annual_report", title="测试年报",
                            chunk_size=200, overlap=40)
    assert len(chunks) >= 3
    assert chunks[0].doc_id == "d1"
    assert chunks[0].source == "annual_report"
    assert chunks[0].chunk_index == 0
    assert chunks[-1].chunk_index == len(chunks) - 1
    assert "[测试年报" in chunks[0].citation()
    # 元数据追溯
    assert all(c.char_end > c.char_start for c in chunks)


def test_short_document_single_chunk():
    chunks = chunk_document("这是一段很短的文本。", doc_id="d2", chunk_size=500)
    assert len(chunks) == 1
    assert chunks[0].text == "这是一段很短的文本。"


def test_hash_embedder_deterministic():
    e = HashEmbedder(dim=64)
    v1 = e.embed_query("测试文本")
    v2 = e.embed_query("测试文本")
    assert (v1 == v2).all()  # 确定性
    assert v1.shape == (64,)
    assert abs((v1 ** 2).sum() - 1.0) < 1e-5  # 归一化


@pytest.mark.skipif(True, reason="需要 pgvector 容器；端到端检索在 eval/ 脚本中验证")
def test_retriever_no_evidence_rejection():
    """无关查询应触发拒答（依赖已建索引）。"""
    settings = Settings(embedding_provider="hash", min_relevance_score=0.5)
    r = HybridRetriever(settings=settings, embedder=HashEmbedder(512))
    hits = r.retrieve("量子计算火星殖民地")
    assert not r.has_evidence(hits)


def test_query_router_keywords():
    """Query Routing：关键词快速通道应正确分流。"""
    from src.rag.router import QueryRouter

    r = QueryRouter(embedder=HashEmbedder(512))
    # 越界关键词
    out = r.route("今天天气怎么样")
    assert out.route == "out_of_scope"
    # 领域关键词
    ind = r.route("这家公司的营业收入和净利润")
    assert ind.route == "in_domain"


def test_query_router_semantic():
    """语义路由：无关键词的越界问题也应被拦（需 bge，hash 下跳过语义断言）。"""
    from src.rag.router import QueryRouter

    r = QueryRouter(embedder=HashEmbedder(512))
    # hash 语义弱，仅验证接口返回合法 route
    d = r.route("推荐一部好看的科幻电影")
    assert d.route in ("in_domain", "out_of_scope")
    assert hasattr(d, "reason")


def test_mcp_tools_schema():
    """MCP 工具应可调用并返回结构化错误码（注入 stub，不依赖真实行情接口）。

    阶段三起工具接真实 provider，旧的"华远科技/600101 OK"桩断言已失效，
    改用 stub 验证 schema 与错误码约定，真实连通性由 test_mcp_tools.py 覆盖。
    """
    from src.mcp_server import tools
    from src.mcp_server.providers import QuoteProvider

    class Stub(QuoteProvider):
        name = "stub"
        def get_quote(self, code):
            return {"error_code": "OK", "code": code, "name": "银信科技", "price": 7.74} if code == "300231" else {"error_code": "NOT_FOUND"}
        def get_shareholder_count(self, code, date=None):
            return {"error_code": "OK", "code": code, "holder_num": 51234}
        def get_financials(self, code, period="latest"):
            return {"error_code": "OK", "code": code, "revenue": 1.08e9} if code != "999999" else {"error_code": "NOT_FOUND"}

    tools.set_provider(Stub())
    try:
        ok = tools.get_stock_quote("300231")
        assert ok["error_code"] == "OK" and ok["name"] == "银信科技"
        bad = tools.get_stock_quote("abc")
        assert bad["error_code"] == "INVALID_CODE"
        missing = tools.get_financial_indicators("999999")
        assert missing["error_code"] == "NOT_FOUND"
    finally:
        tools.set_provider(None)
