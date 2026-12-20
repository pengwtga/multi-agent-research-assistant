"""真 LLM judge 链路测试（用 httpx.MockTransport 模拟 OpenAI 兼容端点，无需真 key/网络）。

验证：
- llm_client.chat_json：JSON mode 调用 + 容错解析 + 重试
- LLMJudge：faithfulness/correctness 打分与降级
- AnswerGenerator：生成答案 + 无 key 返回 None
- 端到端：evaluate numeric 分支接真 judge 后产出 correctness
"""
from __future__ import annotations

import json

import httpx
import pytest

from src.config.settings import Settings
from eval.llm_client import build_client, chat_json, parse_json_loose
from eval.judge import LLMJudge, AnswerGenerator, HeuristicJudge, get_judge


def _settings(**kw) -> Settings:
    base = dict(
        judge_enabled=True,
        judge_api_key="test-key",
        judge_base_url="https://mock.local/v1",
        judge_model="mock-model",
        judge_max_retries=1,
    )
    base.update(kw)
    return Settings(**base)


def _openai_handler(*, judge_payload: dict | None = None, answer: str | None = None):
    """构造一个符合 OpenAI chat/completions 响应的 mock handler。"""
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        # 断言确实走了 JSON mode（judge 调用）或普通生成（generator 调用）
        is_json_mode = body.get("response_format", {}).get("type") == "json_object"
        if is_json_mode:
            content = json.dumps(judge_payload or {"faithfulness": 0.9, "correctness": 0.8, "reason": "ok"})
        else:
            content = answer if answer is not None else "营业收入 1,862 万元"
        resp_body = {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "model": "mock-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        return httpx.Response(200, json=resp_body)
    return handler


def test_parse_json_loose_variants():
    assert parse_json_loose('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_loose('思考 {"a": 1, "b": 2} 完毕') == {"a": 1, "b": 2}
    with pytest.raises(ValueError):
        parse_json_loose("不是 JSON")


def test_build_client_none_when_disabled():
    assert build_client(Settings(judge_enabled=False)) is None
    assert build_client(_settings()) is not None


def test_judge_real_scores():
    http = httpx.Client(transport=httpx.MockTransport(
        _openai_handler(judge_payload={"faithfulness": 0.75, "correctness": 1.0, "reason": "数值匹配"})
    ))
    client = build_client(_settings(), http_client=http)
    judge = LLMJudge(_settings(), client=client)
    r = judge.judge("营收是多少", ["2025年营业收入1,862万元"], "1,862万元", "1862万元")
    assert r.faithfulness == pytest.approx(0.75)
    assert r.correctness == pytest.approx(1.0)
    assert not r.degraded
    assert judge.usage[0]["prompt_tokens"] == 10


def test_judge_clamps_out_of_range():
    http = httpx.Client(transport=httpx.MockTransport(
        _openai_handler(judge_payload={"faithfulness": 1.9, "correctness": -0.5, "reason": "x"})
    ))
    judge = LLMJudge(_settings(), client=build_client(_settings(), http_client=http))
    r = judge.judge("q", ["ev"], "g", "p")
    assert r.faithfulness == 1.0
    assert r.correctness == 0.0


def test_judge_degrades_on_call_failure():
    def fail(request):
        raise httpx.ConnectError("boom")
    http = httpx.Client(transport=httpx.MockTransport(fail))
    judge = LLMJudge(_settings(judge_max_retries=0), client=build_client(_settings(judge_max_retries=0), http_client=http))
    r = judge.judge("q", ["gold 1862"], "1862", "1862")
    assert r.degraded  # 降级为启发式
    assert r.faithfulness == 1.0


def test_answer_generator_generates_and_skips_without_key():
    http = httpx.Client(transport=httpx.MockTransport(_openai_handler(answer="净利润 3167 万元")))
    gen = AnswerGenerator(_settings(), client=build_client(_settings(), http_client=http))
    out = gen.generate("净利润是多少", ["净利润 3167 万元"])
    assert out == "净利润 3167 万元"

    gen_no_key = AnswerGenerator(Settings(judge_enabled=False))
    assert gen_no_key.generate("q", ["ev"]) is None
    assert not gen_no_key.available


def test_get_judge_selects_correct_impl():
    assert isinstance(get_judge(Settings(judge_enabled=False)), HeuristicJudge)
    j = get_judge(_settings())
    assert isinstance(j, LLMJudge)


def test_numeric_branch_end_to_end_with_mock_llm(monkeypatch):
    """prove: numeric case -> generator 生成 -> judge 判分 -> correctness 入报告。"""
    import eval.evaluate as ev
    from src.rag.retriever import RetrievalHit
    from src.rag.router import RouteDecision

    # 一个最小 golden set：1 条 numeric case
    golden = {
        "meta": {"version": "test", "corpus_fingerprint": "fp"},
        "cases": [{
            "id": "num-test", "category": "numeric", "split": "test",
            "query": "银信科技2025年营业收入是多少", "qtype": "lookup",
            "gold_answer": "1,862万元", "expect_doc_id": "doc-1",
        }],
    }
    monkeypatch.setattr(ev, "load_golden_set", lambda: golden)
    monkeypatch.setattr(ev, "check_fingerprint", lambda g: (True, "ok"))

    # fake retriever：返回含 gold 数值的证据命中
    hit = RetrievalHit(
        text="2025年营业收入1,862万元，同比-14.4%", score=0.9,
        vector_score=0.9, rerank_score=0.9, doc_id="doc-1",
        source="年报", title="2025年报", metadata={"company": "银信科技"},
    )

    class FakeRetriever:
        settings = Settings()
        last_route = RouteDecision(route="in_domain", reason="test", score=1.0)
        def retrieve(self, query, top_k=None):
            return [hit]
        def has_evidence(self, hits):
            return bool(hits)

    # 真 generator + 真 judge，都注入同一个 mock http client
    http = httpx.Client(transport=httpx.MockTransport(_openai_handler(
        judge_payload={"faithfulness": 0.9, "correctness": 1.0, "reason": "数值等价"},
        answer="1,862万元",
    )))
    client = build_client(_settings(), http_client=http)
    judge = LLMJudge(_settings(), client=client)
    generator = AnswerGenerator(_settings(), client=client)

    result = ev.evaluate(
        split="test", judge=judge, generator=generator, retriever=FakeRetriever()
    )
    m = result["metrics"]
    assert m["numeric_cases"] == 1
    assert m["numeric_answer_generated"] == 1
    assert m["numeric_correctness"] == pytest.approx(1.0)
    assert m["numeric_faithfulness"] == pytest.approx(0.9)
    d = result["details"][0]
    assert d["predicted_answer"] == "1,862万元"
    assert d["correctness"] == 1.0
    assert d["judge_degraded"] is False
