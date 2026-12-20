"""RAG 评测脚本（独立 golden set 版）：读取 eval/golden_set.json -> 检索 -> 分类指标 -> 报告。

golden set 由 eval/build_golden_set.py 生成，分三类 case（分开统计，不混算）：
- relevance：标题派生查询，标注目标 doc -> recall@K / MRR / citation_hit_rate。
- reject：越界提问 -> rejection_accuracy + 路由 out_of_scope 准确率。
- robustness：互动易真实提问 -> 有命中率 / top1 实体锚定率 / 路由 in_domain 率。

评测前校验语料指纹：golden set 绑定的语料若已变更，会告警提示重新生成并重标。

跑法（需 pgvector 容器 + 已建索引）：
    .venv/bin/python eval/build_golden_set.py     # 先生成/确认 golden set
    .venv/bin/python eval/evaluate.py             # 再评测
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.retriever import HybridRetriever
from eval.judge import get_judge, AnswerGenerator, HeuristicJudge

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "corpus.jsonl"
GOLDEN_PATH = Path(__file__).parent / "golden_set.json"
OUT_PATH = Path(__file__).parent / "golden_eval_report.json"


def _corpus_fingerprint(recs: list[dict]) -> str:
    ids = sorted(r["doc_id"] for r in recs)
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()[:16]


def load_golden_set() -> dict:
    if not GOLDEN_PATH.exists():
        raise FileNotFoundError(
            f"未找到 {GOLDEN_PATH}，请先运行：.venv/bin/python eval/build_golden_set.py"
        )
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def check_fingerprint(golden: dict) -> tuple[bool, str]:
    recs = [json.loads(l) for l in CORPUS_PATH.open(encoding="utf-8")]
    current = _corpus_fingerprint(recs)
    expected = golden["meta"].get("corpus_fingerprint", "")
    ok = current == expected
    return ok, f"golden={expected} current={current}"


def evaluate(split: str = "test", *, judge=None, generator=None, retriever=None) -> dict:
    """在指定 split 上评测。默认 test——正式报告只看 test，dev 只用于调参。

    judge/generator/retriever 可注入，便于 mock 测试真实判分链路（不影响默认行为）。
    """
    golden = load_golden_set()
    fp_ok, fp_detail = check_fingerprint(golden)

    all_cases = golden["cases"]
    cases = [c for c in all_cases if c.get("split") == split] if split != "all" else all_cases

    retriever = retriever or HybridRetriever()
    t0 = time.time()

    # 分类计数器
    rel_recall_hits = 0
    rel_rr_sum = 0.0
    rel_total = 0
    citation_ok = 0
    citation_total = 0
    topic_hits: dict[str, list[int]] = defaultdict(list)  # topic -> [found_rank or 0]

    rej_correct = 0
    rej_route_correct = 0
    rej_total = 0

    rob_route_indomain = 0
    rob_has_hit = 0
    rob_top1_same_company = 0
    rob_total = 0
    rob_answerable = 0       # 语料可回答的真 query 数
    rob_answerable_recall = 0  # 可回答子集里 gold doc 被召回的数

    # numeric：数值推理题（evidence 命中 + 真 LLM 生成答案 + 真 LLM 判 faithfulness/correctness）
    num_evidence_hit = 0
    num_faithfulness = 0.0
    num_correctness = 0.0
    num_answer_in_evidence = 0
    num_total = 0
    num_generated = 0  # 成功生成答案的条数（无 key 时为 0，correctness 不统计）

    judge = judge or get_judge()
    generator = generator or AnswerGenerator()

    details: list[dict] = []

    for case in cases:
        category = case["category"]
        query = case["query"]
        hits = retriever.retrieve(query)
        route = retriever.last_route.route if retriever.last_route else "n/a"

        if category == "relevance":
            rel_total += 1
            found_rank = None
            for rank, h in enumerate(hits, start=1):
                if h.doc_id == case["expect_doc_id"]:
                    found_rank = rank
                    break
            if found_rank:
                rel_recall_hits += 1
                rel_rr_sum += 1.0 / found_rank
            topic_hits[case.get("topic", "other")].append(found_rank or 0)
            for h in hits:
                citation_total += 1
                if h.doc_id and h.source and h.citation():
                    citation_ok += 1
            details.append({
                "id": case["id"], "category": category, "query": query,
                "expect_doc": case["expect_doc_id"], "topic": case.get("topic"),
                "found_rank": found_rank, "route": route,
                "top_rerank": round(hits[0].rerank_score, 3) if hits else None,
            })

        elif category == "reject":
            rej_total += 1
            correct = not retriever.has_evidence(hits)
            rej_correct += int(correct)
            route_ok = route == "out_of_scope"
            rej_route_correct += int(route_ok)
            details.append({
                "id": case["id"], "category": category, "query": query,
                "correct": correct, "route": route, "route_ok": route_ok,
            })

        elif category == "robustness":
            rob_total += 1
            rob_route_indomain += int(route == "in_domain")
            rob_has_hit += int(retriever.has_evidence(hits))
            top1_company = hits[0].metadata.get("company") if hits else None
            same = top1_company == case["expect_company"]
            rob_top1_same_company += int(same)
            # 可回答子集：gold doc 是否被召回（真 query 的 recall）
            recalled_gold = False
            if case.get("answerable") and case.get("gold_doc_id"):
                rob_answerable += 1
                recalled_gold = any(h.doc_id == case["gold_doc_id"] for h in hits)
                rob_answerable_recall += int(recalled_gold)
            details.append({
                "id": case["id"], "category": category, "query": query,
                "expect_company": case["expect_company"],
                "top1_company": top1_company, "top1_same": same,
                "answerable": case.get("answerable"),
                "gold_doc_id": case.get("gold_doc_id"),
                "recalled_gold": recalled_gold,
                "need_tool": case.get("need_tool"),
                "n_hits": len(hits), "route": route,
            })

        elif category == "numeric":
            num_total += 1
            gold = case["gold_answer"]
            # evidence 命中：期望 doc 在召回结果里
            ev_hit = any(h.doc_id == case["expect_doc_id"] for h in hits)
            num_evidence_hit += int(ev_hit)
            evidence_texts = [h.text for h in hits]

            # 1) 真生成：基于检索证据让模型作答，替代 predicted=gold 占位。
            #    无 key 时 generator 返回 None -> 用 gold 占位，但 correctness 不统计。
            predicted = generator.generate(query, evidence_texts)
            if predicted is not None:
                num_generated += 1
            pred_for_judge = predicted if predicted is not None else gold

            # 2) 真判分：judge 对 faithfulness / correctness 分别打 0-1 分。
            jr = judge.judge(
                question=query,
                evidence_texts=evidence_texts,
                gold_answer=gold,
                predicted_answer=pred_for_judge,
            )
            num_faithfulness += jr.faithfulness
            if predicted is not None:  # 只有真生成了答案，correctness 才有意义
                num_correctness += jr.correctness
            num_answer_in_evidence += int(jr.faithfulness >= 1.0)
            details.append({
                "id": case["id"], "category": category, "query": query,
                "qtype": case.get("qtype"), "gold_answer": gold,
                "predicted_answer": predicted,
                "evidence_hit": ev_hit, "faithfulness": jr.faithfulness,
                "correctness": jr.correctness if predicted is not None else None,
                "judge_reason": jr.reason, "judge_degraded": jr.degraded,
                "judge": judge.name, "expect_doc": case["expect_doc_id"],
                "route": route, "n_hits": len(hits),
            })

    # 分主题 recall@5
    per_topic = {
        topic: round(sum(1 for r in ranks if r) / len(ranks), 4)
        for topic, ranks in sorted(topic_hits.items())
    }

    metrics = {
        "golden_set_version": golden["meta"].get("version"),
        "eval_split": split,
        "eval_case_count": len(cases),
        "golden_set_size": len(all_cases),
        "fingerprint_match": fp_ok,
        "fingerprint_detail": fp_detail,
        # relevance
        "relevance_cases": rel_total,
        "recall_at_5": round(rel_recall_hits / rel_total, 4) if rel_total else 0,
        "mrr": round(rel_rr_sum / rel_total, 4) if rel_total else 0,
        "citation_hit_rate": round(citation_ok / citation_total, 4) if citation_total else 0,
        "per_topic_recall_at_5": per_topic,
        # reject
        "reject_cases": rej_total,
        "rejection_accuracy": round(rej_correct / rej_total, 4) if rej_total else 0,
        "reject_route_accuracy": round(rej_route_correct / rej_total, 4) if rej_total else 0,
        # robustness
        "robustness_cases": rob_total,
        "robust_route_indomain_rate": round(rob_route_indomain / rob_total, 4) if rob_total else 0,
        "robust_has_hit_rate": round(rob_has_hit / rob_total, 4) if rob_total else 0,
        "robust_top1_same_company_rate": round(rob_top1_same_company / rob_total, 4) if rob_total else 0,
        "robust_answerable_count": rob_answerable,
        "robust_answerable_recall": round(rob_answerable_recall / rob_answerable, 4) if rob_answerable else 0,
        "robust_coverage_note": (
            f"真实 query 中仅 {rob_answerable}/{rob_total} 能被公告语料回答（其余需实时数据/工具）；"
            "可回答子集才算 recall，避免把覆盖不到的题误算成检索失败"
        ),
        # numeric（数值推理：evidence 命中 + 真/启发式 judge）
        "numeric_cases": num_total,
        "numeric_evidence_hit_rate": round(num_evidence_hit / num_total, 4) if num_total else 0,
        "numeric_faithfulness": round(num_faithfulness / num_total, 4) if num_total else 0,
        "numeric_answer_generated": num_generated,
        # correctness 只在真生成了答案时统计，分母用 num_generated 而非 num_total
        "numeric_correctness": (
            round(num_correctness / num_generated, 4) if num_generated else None
        ),
        "generator": generator.name if generator.available else "none(no-key)",
        "judge": judge.name,
        "judge_degraded": isinstance(judge, HeuristicJudge),
        "judge_note": (
            "真模式：AnswerGenerator 基于检索证据生成答案，LLMJudge 判 faithfulness/correctness。"
            "无 key 时降级为启发式（gold 数值是否在证据文本里），此时 predicted=gold 占位、"
            "correctness 不统计（返回 null）。配 JUDGE_ENABLED=true + JUDGE_API_KEY 即切真评测。"
        ),
        "elapsed_sec": round(time.time() - t0, 2),
        "config": {
            "embedding": retriever.settings.embedding_provider,
            "top_k": retriever.settings.top_k,
            "routing_enabled": retriever.settings.routing_enabled,
            "routing_threshold": retriever.settings.routing_threshold,
            "rerank_enabled": retriever.settings.rerank_enabled,
            "rerank_model": retriever.settings.rerank_model if retriever.settings.rerank_enabled else None,
        },
    }
    return {"metrics": metrics, "details": details}


def main() -> None:
    import argparse
    import subprocess

    parser = argparse.ArgumentParser(description="RAG 评测（独立 golden set）")
    parser.add_argument(
        "--split", choices=["dev", "test", "all"], default="test",
        help="dev=调参用 / test=正式报告（默认）/ all=全集诊断",
    )
    args = parser.parse_args()

    # 先生成/刷新 golden set，保证评测基于最新版本
    subprocess.run(
        [sys.executable, str(Path(__file__).parent / "build_golden_set.py")],
        check=True,
    )
    print()

    result = evaluate(split=args.split)
    out = Path(__file__).parent / f"golden_eval_report_{args.split}.json"
    out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"=== RAG 评测（独立 golden set / split={args.split}）===")
    for k, v in result["metrics"].items():
        print(f"  {k}: {v}")
    print(f"\n详细结果已写入 {out}")


if __name__ == "__main__":
    main()
