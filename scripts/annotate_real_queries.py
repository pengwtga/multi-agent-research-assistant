"""给真实投资者提问标注「公告语料是否可回答 + gold 依据文档」。

诚实原则：
- 大部分真实提问问的是动态数据/业务进展（股价、股东户数、子公司运营、定增进度、业务放量），
  公告语料里没有对应文档——这些标 answerable=false，不强行塞一个相似公告当 gold（那是造假）。
- 少数能对应到具体公告的（质押/中标/业绩预告等）标 answerable=true + gold doc_id + 理由。
- 标注规则显式写在这里，可审查、可复现；不是模型黑盒。

产出 data/real_queries_annotated.jsonl（字段：question/company/answerable/gold_doc_id/reason/need_tool）。
由 build_golden_set.py 读取，让 robustness 类在「可回答子集」上能算 recall。

跑法：
    .venv/bin/python scripts/annotate_real_queries.py
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "corpus.jsonl"
QUERIES_PATH = ROOT / "data" / "real_queries.jsonl"
OUT_PATH = ROOT / "data" / "real_queries_annotated.jsonl"

# 动态数据/业务进展关键词：问这些的，公告语料通常覆盖不了 -> 需工具/实时数据
DYNAMIC_PATTERNS = [
    "股东户数", "股东人数", "股价", "市值", "是多少", "多少？", "多少人",
    "是否运营", "落地订单", "业务进展", "放量", "供货情况", "是否有量产",
    "价格是否", "供大于求", "数字加密货币", "是否涉足", "是否看来", "是否有望",
    "何时", "怎么看", "信心举措", "成本大幅下降", "还有戏没有", "进行到哪一步",
    "是否存在联合研发", "是否是公司的客户", "是否为华为云", "核实并答复",
]

# 可回答：主题词 -> 语料公告标题关键词（在同一公司文档里找）
ANSWERABLE_RULES = [
    ("质押", "质押"),
    ("中标", "中标"),
    ("诉讼", "诉讼"),
    ("业绩预告", "业绩预告"),
    ("年度报告", "年度报告"),
]


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def main() -> None:
    recs = [json.loads(l) for l in CORPUS_PATH.open(encoding="utf-8")]
    by_company: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by_company[r["meta"].get("company", "")].append(r)

    out = []
    for line in QUERIES_PATH.open(encoding="utf-8"):
        q = json.loads(line)
        question, company = q["question"], q["company"]
        docs = by_company.get(company, [])

        gold_doc = None
        reason = ""
        need_tool = False

        # 1) 动态数据/业务进展 -> 覆盖不了
        if any(p in question for p in DYNAMIC_PATTERNS):
            need_tool = True
            reason = "问动态数据/业务进展（股价/股东户数/业务进展/是否涉足等），公告语料无对应文档，需实时数据工具"
        else:
            # 2) 主题词匹配同公司公告标题 -> 可回答
            for kw, title_kw in ANSWERABLE_RULES:
                if kw in question:
                    candidates = [d for d in docs if title_kw in d.get("title", "")]
                    if candidates:
                        gold_doc = candidates[0]["doc_id"]
                        reason = f"提问含「{kw}」，语料有同公司含「{title_kw}」的公告"
                        break
            if not gold_doc:
                need_tool = True
                reason = "公告语料里没有能直接回答该问题的文档，需实时数据/互动易回复"

        out.append({
            "question": question,
            "company": company,
            "stock_code": q.get("code", ""),
            "answerable": gold_doc is not None,
            "gold_doc_id": gold_doc,
            "need_tool": need_tool,
            "reason": reason,
        })

    OUT_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n", encoding="utf-8"
    )
    ans = sum(1 for r in out if r["answerable"])
    print(f"=== 标注完成：{len(out)} 条真实 query -> {OUT_PATH} ===")
    print(f"可回答（有 gold doc）: {ans} / {len(out)}")
    print(f"需工具/覆盖不到: {len(out) - ans} / {len(out)}")
    for r in out:
        if r["answerable"]:
            print(f"  [ANS] {r['company']} gold={r['gold_doc_id']} | {r['question'][:40]}")


if __name__ == "__main__":
    main()
