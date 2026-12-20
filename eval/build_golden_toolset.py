"""固化 21 条公告覆盖不了的真实提问为 tool-calling 评测集。

标注口径（重要）：expected_intent 是**人工按语义判定的理想路径**，不是 route_intent 规则的输出，
否则就是拿规则给规则打分（自证）。不一致处正是规则待改进的诊断信号。

数据来源：data/real_queries_annotated.jsonl 里 answerable=false 的 21 条（互动易真实提问）。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "real_queries_annotated.jsonl"
OUT = Path(__file__).parent / "golden_toolset.json"

# 按 answerable=false 条目的顺序逐条人工标注（共 21 条）
# (expected_intent, expected_tools, subjective, category)
ANNOTATIONS = [
    ("tool_structured", ["get_stock_quote"],            True,  "主观-市值"),          # 1 市值缩水怎么看
    ("mixed",          ["search_announcements", "get_financial_indicators"], False, "事件-子公司业务"),  # 2 智算子公司运营/营收
    ("mixed",          ["search_announcements", "get_financial_indicators"], False, "事件-合作收入"),   # 3 华为云合作/收入
    ("tool_structured", ["get_shareholder_count"],      False, "结构化-股东户数"),    # 4 股东户数
    ("mixed",          ["get_financial_indicators", "search_announcements"], True, "主观-撤销ST"),     # 5 撤销ST推进安排
    ("tool_structured", ["get_shareholder_count"],      False, "结构化-股东户数"),    # 6 股东人数
    ("tool_event",     ["search_announcements"],        True,  "主观-业务进展"),      # 7 机器人业务怎么样
    ("mixed",          ["search_announcements", "get_financial_indicators"], True, "主观-传感器营收"),  # 8 蚂蚁灵波/传感器
    ("tool_event",     ["search_announcements"],        False, "事件-供货放量"),      # 9 电子皮肤供货
    ("tool_event",     ["search_announcements"],        True,  "主观-是否涉足"),      # 10 加密货币涉足
    ("tool_event",     ["search_announcements"],        False, "事件-定增进展"),      # 11 定增进展
    ("tool_event",     ["search_announcements"],        False, "事件-诉讼进展"),      # 12 诉讼进展
    ("tool_structured", ["get_stock_quote"],            True,  "主观-股价情绪"),      # 13 股价走低+希望
    ("tool_event",     ["search_announcements"],        True,  "主观-定增有戏否"),    # 14 定增到哪一步+有戏
    ("mixed",          ["get_financial_indicators", "search_announcements"], True, "主观-爆雷风险"),   # 15 中标/现金流/爆雷
    ("tool_event",     ["search_announcements"],        False, "事件-业务模式"),      # 16 再生水业务
    ("tool_event",     ["search_announcements"],        False, "事件-定向减资"),      # 17 定向减资
    ("tool_structured", ["get_shareholder_count"],      False, "结构化-股东户数"),    # 18 截止1130股东人数
    ("tool_structured", ["get_stock_quote", "get_financial_indicators"], True, "主观-股价业绩"),       # 19 股价跌+四季度业绩
    ("tool_structured", ["get_shareholder_count"],      False, "结构化-股东户数"),    # 20 股东户数
    ("tool_event",     ["search_announcements"],        True,  "主观-存储价格量产"),  # 21 存储价格/量产
]


def main() -> None:
    rows = [json.loads(l) for l in SRC.open(encoding="utf-8")]
    need = [r for r in rows if not r.get("answerable")]
    assert len(need) == len(ANNOTATIONS), f"need={len(need)} annotations={len(ANNOTATIONS)}"

    cases = []
    for i, (row, (intent, tools, subjective, category)) in enumerate(zip(need, ANNOTATIONS), 1):
        cases.append({
            "id": f"gt-{i:02d}",
            "question": row["question"],
            "company": row.get("company", ""),
            "stock_code": row.get("stock_code", ""),
            "expected_intent": intent,
            "expected_tools": tools,
            "expected_subjective": subjective,
            "category": category,
            "answerable_by_corpus": False,
            "source": "irm.cninfo (互动易真实提问)",
        })

    out = {
        "meta": {
            "version": "1.0.0",
            "size": len(cases),
            "note": "21 条公告 RAG 覆盖不了的真实提问；expected_intent 人工语义标注，非规则自证",
            "intent_values": ["rag", "tool_structured", "tool_event", "mixed"],
        },
        "cases": cases,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    from collections import Counter
    print(f"=== golden_toolset v{out['meta']['version']} 已生成: {OUT} ===")
    print("条数:", len(cases))
    print("意图分布:", dict(Counter(c["expected_intent"] for c in cases)))
    print("主观题:", sum(1 for c in cases if c["expected_subjective"]))
    print("类别分布:", dict(Counter(c["category"] for c in cases)))


if __name__ == "__main__":
    main()
