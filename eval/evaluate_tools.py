"""Tool-calling 评测：对 21 条真实提问测四项指标。

指标（与 RAG recall 分开，不混算）：
1. 意图分流准确率：route_intent 输出 vs 人工标注 expected_intent
2. 主观识别准确率：subjective 标记 vs 人工标注（决定回答克制）
3. 实体解析准确率：公司名 -> 代码是否解析正确（对照 annotated 的 stock_code）
4. 工具路径覆盖率：按意图规划的工具是否命中 expected_tools（用 dry-run 规划，不依赖网络）

另可选 --live：对结构化工具跑一次真实东财调用，测"调用成功率"（受上游限流影响，单独报）。
不构成投资建议。
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.graph.intent_router import route_intent
from src.graph.research import _TOOL_PLAN
from src.mcp_server.entity import resolve_by_company

GOLDEN = Path(__file__).parent / "golden_toolset.json"
OUT = Path(__file__).parent / "tool_eval_report.json"


def evaluate(live: bool = False) -> dict:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    cases = golden["cases"]

    intent_ok = 0
    subj_ok = 0
    entity_ok = 0
    toolpath_ok = 0
    details = []

    for c in cases:
        q = c["question"]
        d = route_intent(q)
        i_ok = d.intent == c["expected_intent"]
        s_ok = d.subjective == c["expected_subjective"]

        er = resolve_by_company(c["company"])
        e_ok = er.get("error_code") == "OK" and er.get("code") == c["stock_code"]

        planned = _TOOL_PLAN.get(d.intent, [])
        expected = set(c["expected_tools"])
        # 覆盖：expected_tools 是否都在规划路径里（规划可多调，但不能漏关键工具）
        t_ok = expected.issubset(set(planned))

        intent_ok += int(i_ok)
        subj_ok += int(s_ok)
        entity_ok += int(e_ok)
        toolpath_ok += int(t_ok)
        details.append({
            "id": c["id"], "category": c["category"], "question": q[:40],
            "exp_intent": c["expected_intent"], "got_intent": d.intent, "intent_ok": i_ok,
            "exp_subj": c["expected_subjective"], "got_subj": d.subjective, "subj_ok": s_ok,
            "exp_code": c["stock_code"], "got_code": er.get("code"), "entity_ok": e_ok,
            "exp_tools": sorted(expected), "planned": planned, "toolpath_ok": t_ok,
        })

    n = len(cases)
    metrics = {
        "golden_set_size": n,
        "intent_accuracy": round(intent_ok / n, 4),
        "subjective_accuracy": round(subj_ok / n, 4),
        "entity_accuracy": round(entity_ok / n, 4),
        "toolpath_coverage": round(toolpath_ok / n, 4),
        "intent_distribution_got": dict(Counter(d["got_intent"] for d in details)),
    }

    # 可选：真实调用成功率（结构化工具，抽前 3 条股东户数题）
    if live:
        from src.mcp_server.providers import get_provider
        provider = get_provider("eastmoney")
        live_results = []
        for c in [x for x in cases if x["expected_intent"] == "tool_structured"][:3]:
            r = provider.get_shareholder_count(c["stock_code"])
            live_results.append({"code": c["stock_code"], "error_code": r.get("error_code")})
        metrics["live_call_success_rate"] = round(
            sum(1 for x in live_results if x["error_code"] == "OK") / len(live_results), 4
        ) if live_results else None
        metrics["live_results"] = live_results

    report = {
        "meta": {
            "note": "意图/主观为人工标注对照，非规则自证；toolpath 用规划路径 dry-run，不依赖网络",
            "live": live,
        },
        "metrics": metrics,
        "details": details,
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="额外跑真实东财调用（受上游限流影响）")
    args = ap.parse_args()
    r = evaluate(live=args.live)
    print("=== Tool-calling 评测（21 条真实提问）===")
    for k, v in r["metrics"].items():
        print(f"  {k}: {v}")
    # 打印意图分流不一致的 case（诊断信号）
    bad = [d for d in r["details"] if not d["intent_ok"]]
    if bad:
        print(f"\n=== 意图分流不一致 {len(bad)} 条（规则待改进）===")
        for d in bad:
            print(f"  {d['id']} [{d['category']}] exp={d['exp_intent']} got={d['got_intent']} | {d['question']}")
    print(f"\n报告: {OUT}")


if __name__ == "__main__":
    main()
