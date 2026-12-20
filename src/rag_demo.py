"""阶段二演示入口：检索 -> 引用溯源 -> 无证据拒答。

跑法：
    uv run python -m src.rag_demo --query "华远科技的营业收入是多少"
    uv run python -m src.rag_demo --query "2021年研发投入情况" --show-context

这里只做"检索 + 组装带引用上下文"，不做 LLM 生成（阶段三接 Agent 时再生成答案）。
面试重点：能看到每条证据的来源、分数，以及无证据时的拒答。
"""
from __future__ import annotations

import argparse

from src.observability.logging import get_logger
from src.rag.retriever import HybridRetriever

log = get_logger(__name__)


def answer(query: str, show_context: bool = False) -> None:
    retriever = HybridRetriever()
    hits = retriever.retrieve(query)

    print(f"\n=== 查询：{query} ===")
    if retriever.last_route:
        print(f"[路由] route={retriever.last_route.route} reason={retriever.last_route.reason} "
              f"score={retriever.last_route.score:.3f}")
    if not retriever.has_evidence(hits):
        # 无证据拒答：金融场景底线，宁可说不知道也不编造
        print("【拒答】知识库中没有找到足以支撑回答的资料，无法给出可靠结论。")
        return

    print(f"命中 {len(hits)} 条证据：\n")
    for i, h in enumerate(hits, start=1):
        print(f"  证据{i} [rerank={h.rerank_score:.4f} cosine={h.vector_score:.4f}] {h.citation()}")
        print(f"    {h.text[:120].replace(chr(10), ' ')}...\n")

    if show_context:
        print("=== 组装给 LLM 的带引用上下文 ===")
        print(retriever.build_context(hits)[:1500])
        print("...\n")

    # 演示引用溯源：结论必须能指回具体文档
    print("=== 可溯源的答案骨架 ===")
    top = hits[0]
    print(f"依据 {top.citation()}，检索到相关内容。")
    print("（阶段三接 LLM 后，将基于上述带引用上下文生成完整答案，并逐句校验引用。）")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--query", default="华远科技的营业收入是多少")
    p.add_argument("--show-context", action="store_true")
    a = p.parse_args()
    answer(a.query, a.show_context)


if __name__ == "__main__":
    main()
