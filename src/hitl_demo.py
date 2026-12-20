"""阶段四人工介入演示：真实 interrupt() 挂起 + PostgresSaver 跨进程续跑。

刻意拆成两个子命令、两次独立进程调用，证明状态不在内存里：
    # 进程 1：启动任务，停在 human_confirm（打印 thread_id 与 interrupt payload 后退出）
    uv run python -m src.hitl_demo start --question "分析某基金的风险敞口"

    # 进程 2（新进程）：从 Postgres 读回挂起状态并恢复
    uv run python -m src.hitl_demo resume --thread-id <ID> --decision approve --approver alice
    uv run python -m src.hitl_demo resume --thread-id <ID> --decision reject --feedback "补充风险测算" --approver bob
    # 若退回重做后会再次挂起，按提示再执行一次 resume --decision approve

默认走 PostgresSaver（需本地 Postgres 启动）；加 --memory 可切 MemorySaver（仅同进程有效）。
"""
from __future__ import annotations

import argparse
import json
import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.graph.builder import build_graph
from src.observability.logging import configure_logging

_payload_hint = {
    "review_passed": "审核已通过，等待人工确认是否发布",
    "escalated": "自动重试已达上限，升级人工裁决",
}


def _build(args):
    if getattr(args, "memory", False):
        return build_graph(checkpointer=MemorySaver())
    return build_graph()  # 默认 PostgresSaver（持久化）


def _print_pending(result: dict, thread_id: str) -> None:
    payload = result["__interrupt__"][0].value
    print("\n===== 已挂起，等待人工确认（检查点已持久化到 Postgres）=====")
    print(f"thread_id: {thread_id}")
    print(f"阶段: {payload.get('stage')} — {_payload_hint.get(payload.get('stage'), '')}")
    print(f"验证错误: {payload['validation_error']}" if payload.get("validation_error") else "", end="")
    print("\n挂起载荷（interrupt payload）:")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print("\n继续执行：")
    print(f"  uv run python -m src.hitl_demo resume --thread-id {thread_id} --decision approve")


def cmd_start(args) -> int:
    configure_logging("WARNING")
    graph = _build(args)
    thread_id = args.thread_id or f"hitl-{uuid.uuid4().hex[:12]}"
    cfg = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(
        {"question": args.question, "review_status": "pending", "retry_count": 0}, config=cfg
    )
    if "__interrupt__" not in result:
        print("任务未挂起，已直接结束：", result.get("review_status"))
        return 0
    _print_pending(result, thread_id)
    return 0


def cmd_resume(args) -> int:
    configure_logging("WARNING")
    graph = _build(args)
    cfg = {"configurable": {"thread_id": args.thread_id}}
    snap = graph.get_state(cfg)
    if not snap.values:
        print(f"未找到 thread_id={args.thread_id} 的状态")
        return 1

    print("===== 新进程读取到的持久化状态 =====")
    print(f"thread_id: {args.thread_id}")
    print(f"next: {snap.next}")
    print(
        f"review_status={snap.values.get('review_status')} "
        f"retry_count={snap.values.get('retry_count', 0)} "
        f"rework_count={snap.values.get('rework_count', 0)}"
    )
    for task in snap.tasks:
        for intr in task.interrupts:
            print("待处理 interrupt:", json.dumps(intr.value, ensure_ascii=False)[:300])

    if not snap.next:
        print("该 thread 已执行完成，无需恢复：")
        print((snap.values.get("draft") or "")[:300])
        return 0

    result = graph.invoke(
        Command(
            resume={
                "decision": args.decision,
                "feedback": args.feedback,
                "approver": args.approver,
            }
        ),
        config=cfg,
    )
    if "__interrupt__" in result:
        _print_pending(result, args.thread_id)
        return 0

    print("\n===== 恢复后执行完成 =====")
    print(
        f"review_status={result.get('review_status')} "
        f"human_decision={result.get('human_decision')} "
        f"approved_by={result.get('approved_by') or '-'} "
        f"retry_count={result.get('retry_count', 0)} "
        f"rework_count={result.get('rework_count', 0)} "
        f"rejection_final={result.get('rejection_final', False)}"
    )
    print("review_note:", result.get("review_note"))
    print("trace:")
    for i, entry in enumerate(result.get("trace", []), 1):
        print(f"  {i:>2}. {entry}")
    print("\n最终草稿（前 300 字）:")
    print((result.get("draft") or "")[:300])
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="阶段四 interrupt + PostgresSaver 跨进程续跑演示")
    parser.add_argument("--memory", action="store_true", help="改用 MemorySaver（仅同进程调试）")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_start = sub.add_parser("start", help="启动任务，停在人工确认")
    p_start.add_argument("--question", default="分析某基金的风险敞口")
    p_start.add_argument("--thread-id", default=None)
    p_start.set_defaults(func=cmd_start)

    p_resume = sub.add_parser("resume", help="从 Postgres 读回状态并恢复")
    p_resume.add_argument("--thread-id", required=True)
    p_resume.add_argument("--decision", choices=["approve", "reject"], default="approve")
    p_resume.add_argument("--feedback", default="")
    p_resume.add_argument("--approver", default="reviewer")
    p_resume.set_defaults(func=cmd_resume)

    args = parser.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
