"""阶段一/阶段四单元测试：三条状态机路径 + 人工确认挂起/恢复。

- happy path：审核一次通过 → 在 human_confirm 挂起 → 人工 approve → 结束
- 回边路径：审核失败一次，修订后通过 → 人工 approve → 结束
- 重试上限：审核持续失败，达到上限后升级人工 → 人工 approve → 结束
每个用例注入独立 MemorySaver，不依赖 Postgres。
"""
import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.config.settings import get_settings
from src.graph.builder import build_graph
from src.observability.logging import configure_logging


def setup_module(module):
    configure_logging("WARNING")


def _invoke(question: str, decision: str = "approve") -> dict:
    """新图 + 新 MemorySaver + 新 thread，跑到人工确认挂起后 resume。"""
    g = build_graph(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": f"{question}-{uuid.uuid4().hex}"}}
    result = g.invoke(
        {"question": question, "review_status": "pending", "retry_count": 0},
        config=cfg,
    )
    # 阶段四：human_confirm 是真实 interrupt，第一次 invoke 必然挂起
    assert "__interrupt__" in result, "应停在 human_confirm 等待人工确认"
    result = g.invoke(
        Command(resume={"decision": decision, "approver": "pytest", "feedback": ""}),
        config=cfg,
    )
    return result


def test_happy_path_passes_first_review():
    result = _invoke("分析某基金的风险敞口")
    assert result["review_status"] == "pass"
    assert result["retry_count"] == 0
    assert result["human_decision"] == "approve"
    assert result["approved_by"] == "pytest"
    assert "intent" in " ".join(result["trace"])
    assert "human_confirm: approve" in " ".join(result["trace"])
    assert result["draft"]


def test_retry_edge_then_pass():
    result = _invoke("一次重做：对比两只基金")
    assert result["review_status"] == "pass"
    assert result["retry_count"] == 1, "应恰好回退一次后通过"
    assert any("increment_retry" in t for t in result["trace"])
    assert "【修订】" in result["draft"]


def test_retry_limit_escalates_without_infinite_loop():
    result = _invoke("强制重做：生成季度报告")
    max_retries = get_settings().max_retries
    assert result["retry_count"] == max_retries, "重试次数应封顶"
    # 达到上限后经 escalate 出口进人工确认，人工 approve 后置为 pass
    assert result["escalated"] is True
    assert result["review_status"] == "pass"
    assert "人工裁决" in result["review_note"]
    assert any("human_confirm" in t for t in result["trace"])
    # 轨迹里 increment_retry 出现次数 == 上限，证明没有死循环
    assert sum("increment_retry" in t for t in result["trace"]) == max_retries
