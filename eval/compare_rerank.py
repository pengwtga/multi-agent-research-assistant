"""A/B 对比：reranker 对排序质量的提升（可复现脚本）。

为什么需要它：全开评测的 recall/MRR 都是 1.0，区分不出 reranker 价值。
更细的对比是：同一查询下，向量余弦排序 vs reranker 排序，谁把真正相关的文档排更前。

跑法（需 pgvector + bge + bge-reranker）：
    uv run python eval/compare_rerank.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.settings import Settings
from src.rag.retriever import HybridRetriever

QUERIES = [
    "运达科技回购注销限制性股票",
    "员工持股计划停牌",
    "募集资金监管协议",
    "公司财务总监辞任",
    "监事会换届",
]


def _summarize(hits):
    return [
        {"rank": i, "score": round(h.rerank_score or h.vector_score, 3),
         "title": h.title[:24], "doc_id": h.doc_id}
        for i, h in enumerate(hits[:3], start=1)
    ]


def main() -> None:
    off = Settings(rerank_enabled=False, routing_enabled=False)
    on = Settings(rerank_enabled=True, routing_enabled=True)

    r_off = HybridRetriever(settings=off)
    r_on = HybridRetriever(settings=on)

    report = []
    print("=== reranker A/B 排序对比 ===\n")
    for q in QUERIES:
        h_off = r_off.retrieve(q)
        h_on = r_on.retrieve(q)
        off_s, on_s = _summarize(h_off), _summarize(h_on)
        top_changed = off_s[0]["doc_id"] != on_s[0]["doc_id"] if off_s and on_s else False
        report.append({"query": q, "without_rerank": off_s, "with_rerank": on_s,
                       "top1_changed": top_changed})
        print(f"查询: {q}")
        print(f"  关(余弦): {[(x['score'], x['title']) for x in off_s]}")
        print(f"  开(rerank): {[(x['score'], x['title']) for x in on_s]}")
        print(f"  top1改变: {top_changed}\n")

    changed = sum(1 for r in report if r["top1_changed"])
    print(f"=== 结论：{changed}/{len(QUERIES)} 个查询 top1 被 reranker 改变 ===")

    out = Path(__file__).parent / "rerank_ab_report.json"
    out.write_text(json.dumps(
        {"queries": report, "top1_changed": changed}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"已写入 {out}")


if __name__ == "__main__":
    main()
