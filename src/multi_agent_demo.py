"""阶段三/四演示入口：supervisor 多 Agent 协作（真实 MCP 工具 + RAG + 分析）+ 人工确认。

跑法：
    uv run python -m src.multi_agent_demo
    uv run python -m src.multi_agent_demo --question "银信科技股价是多少？"
    uv run python -m src.multi_agent_demo --decision reject --feedback "口径需复核"   # 演示人工退回/终拒
    uv run python -m src.multi_agent_demo --no-approval                              # 关闭强制确认

演示看点：
- handoff 轨迹：supervisor 派发 → specialist 回执 → … → human_review → finalize
- 统一 AgentMessage 协议（status/tokens/elapsed_ms）
- 全局 step/token 预算与降级收尾（--step-limit / --token-budget 可现场压小演示）
- 阶段四：human_review 真实 interrupt() 挂起，演示脚本自动按 --decision 恢复；
  PostgresSaver 持久化 + 幂等账本（重复提交命中缓存时 idempotent_hits 非空）
"""
from __future__ import annotations

import argparse
import asyncio
import uuid

from langgraph.types import Command

from src.graph.multi_agent import build_supervisor_graph

DEFAULT_QUESTIONS = [
    "银信科技股价是多少？",                          # tool_structured：data → analysis
    "银信科技2025年年度报告的审计意见是什么？",       # rag：research → analysis
    "银信科技营收同比和业务进展如何？",               # mixed：data → research → analysis
]


def _print_result(question: str, result: dict, pauses: list[dict] | None = None) -> None:
    print(f"\n=== 问题：{question} ===")
    print(
        f"[supervisor] intent={result.get('intent_type')} subjective={result.get('subjective')} "
        f"company={result.get('company') or '-'}({result.get('stock_code') or '-'})"
    )
    if pauses:
        print("\n[人工确认 interrupt 挂起记录]")
        for i, p in enumerate(pauses, 1):
            print(
                f"  {i}. round={p.get('round')} degraded={p.get('degraded')} "
                f"step={p.get('step_count')}/{p.get('step_limit')} "
                f"draft={str(p.get('draft_preview', ''))[:50].replace(chr(10), ' ')}…"
            )
    print(
        f"[人工裁决] decision={result.get('human_decision')} approved_by={result.get('approved_by') or '-'} "
        f"rework={result.get('rework_count', 0)} rejection_final={result.get('rejection_final', False)} "
        f"idempotent_hits={len(result.get('idempotent_hits', []))}"
    )
    print("\n[handoff 轨迹]")
    for i, h in enumerate(result.get("handoffs", []), 1):
        status = f" status={h['status']}" if h.get("status") else ""
        print(f"  {i:>2}. {h['from']} -> {h['to']}  task={h['task_id'] or '-'}  reason={h['reason']}{status}")

    print("\n[AgentMessage]")
    for m in result.get("agent_messages", []):
        print(
            f"  - {m['role']:<8} task={m['task_id']} status={m['status']:<7} "
            f"tokens={m['tokens']:>3} {m['elapsed_ms']:>5}ms  {m['content'][:60].replace(chr(10), ' ')}"
        )

    print(
        f"\n[预算] step={result.get('step_count')}/{result.get('step_limit')} "
        f"token={result.get('token_used')}/{result.get('token_budget')} "
        f"degraded={result.get('degraded')}"
    )
    print("\n[最终回答]\n" + result.get("answer", ""))


def main() -> None:
    parser = argparse.ArgumentParser(description="supervisor 多 Agent 演示")
    parser.add_argument("--question", action="append", help="自定义问题，可多次传入")
    parser.add_argument("--step-limit", type=int, default=None, help="覆盖 step 上限（演示降级用）")
    parser.add_argument("--token-budget", type=int, default=None, help="覆盖 token 预算（演示降级用）")
    parser.add_argument("--decision", choices=["approve", "reject"], default="approve", help="人工审核决策")
    parser.add_argument("--feedback", default="", help="人工审核意见")
    parser.add_argument("--approver", default="demo-reviewer", help="审批人标识")
    parser.add_argument("--no-approval", action="store_true", help="关闭强制人工确认（降级时仍会确认）")
    args = parser.parse_args()

    questions = args.question or DEFAULT_QUESTIONS
    graph = build_supervisor_graph(
        step_limit=args.step_limit,
        token_budget=args.token_budget,
        require_approval=False if args.no_approval else None,
    )

    async def _run_all():
        for q in questions:
            cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
            result = await graph.ainvoke(
                {"question": q, "trace": [], "handoffs": [], "agent_messages": []},
                config=cfg,
            )
            pauses: list[dict] = []
            for _ in range(5):  # 最多人工确认 5 轮，防异常循环
                if "__interrupt__" not in result:
                    break
                pauses.append(result["__interrupt__"][0].value)
                result = await graph.ainvoke(
                    Command(
                        resume={
                            "decision": args.decision,
                            "feedback": args.feedback,
                            "approver": args.approver,
                        }
                    ),
                    config=cfg,
                )
            _print_result(q, result, pauses)

    asyncio.run(_run_all())


if __name__ == "__main__":
    main()
