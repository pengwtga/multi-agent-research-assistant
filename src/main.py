"""阶段一/四入口：跑通完整流程，打印状态流转轨迹（含人工确认挂起/恢复）。

运行：uv run python -m src.main
说明：human_confirm 已接真 interrupt()，本演示脚本自动以 approve 恢复（便于非交互运行）；
      真实人工挂起/跨进程恢复演示见 `uv run python -m src.hitl_demo`。
"""
from __future__ import annotations

from langgraph.types import Command

from src.common.retry import trace_context
from src.config.settings import get_settings
from src.graph.builder import graph
from src.observability.logging import configure_logging, get_logger

log = get_logger(__name__)


def run(question: str, decision: str = "approve") -> dict:
    """执行一次完整投研流程；遇 interrupt 挂起后以 decision 恢复。"""
    settings = get_settings()
    configure_logging(log_level=settings.log_level, json_output=False)

    with trace_context() as trace_id:
        log.info("workflow.start", question=question, trace_id=trace_id)
        cfg = {"configurable": {"thread_id": trace_id}}
        result = graph.invoke(
            {"question": question, "review_status": "pending", "retry_count": 0},
            config=cfg,
        )
        if "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            log.info("workflow.human_confirm_pending", stage=payload.get("stage"))
            result = graph.invoke(
                Command(resume={"decision": decision, "feedback": "", "approver": "main-demo"}),
                config=cfg,
            )
        log.info("workflow.done", status=result.get("review_status"))
        return result


def _print_trace(result: dict) -> None:
    print("\n===== 执行轨迹 =====")
    for i, entry in enumerate(result.get("trace", []), 1):
        print(f"  {i:>2}. {entry}")
    print(f"\n审核结论：{result.get('review_status')} - {result.get('review_note')}")
    print(f"重试次数：{result.get('retry_count', 0)}  人工确认：{result.get('human_decision')} by {result.get('approved_by') or '-'}")
    print("\n===== 草稿（前 200 字）=====")
    print(result.get("draft", "")[:200])


if __name__ == "__main__":
    demo_questions = [
        "分析某基金的风险敞口",       # happy path
        "一次重做：对比两只基金",      # 回边后成功
        "强制重做：生成季度报告",      # 重试上限后升级人工
    ]
    for q in demo_questions:
        print(f"\n\n########## 问题：{q} ##########")
        _print_trace(run(q))
