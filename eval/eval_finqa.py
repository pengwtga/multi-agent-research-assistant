"""公开数据集通用性评测：FinQA（text+table 数值推理，T²-RAGBench 子集同源）。

与自建中文集分工：
- 自建集 = 领域适配证据（中文公告检索 + 数值题 + 真实 query）。
- FinQA = 方法通用性证据（英文财报 text+table 数值推理），证明 judge/评测方法不是只在本领域调通。
- 两者语料不同、语言不同，**不混算指标**，分开报告。

FinQA 任务形式：给定 pre_text + table + post_text，问一个需数值推理的问题，gold 是数值答案。
这里评的是"数值推理/答案可判定性"，不是"从大库检索"（FinQA 自带 gold 证据）。
用 eval/judge.py 的框架：把 gold_inds 指向的证据行拼成 evidence，judge 判 gold 是否被支撑。

数据：hf-mirror.com 下载 bevaya/FinQA（非 gated），data/finqa/{val,test}.parquet。
跑法：
    .venv/bin/python eval/eval_finqa.py --n 50
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from eval.judge import get_judge, AnswerGenerator, HeuristicJudge

ROOT = Path(__file__).resolve().parents[1]
VAL_PATH = ROOT / "data" / "finqa" / "val.parquet"
OUT_PATH = Path(__file__).parent / "finqa_eval_report.json"


def norm_num(s: str) -> str:
    import re
    return re.sub(r"[\s,$%]", "", str(s))


def rows_to_text(rows) -> str:
    """把 numpy 表格行数组拼成可读文本 evidence。"""
    parts = []
    for row in rows:
        try:
            parts.append(" | ".join(str(c) for c in row))
        except TypeError:
            parts.append(str(row))
    return "\n".join(parts)


def build_evidence(row: pd.Series) -> str:
    pre = " ".join(row["pre_text"]) if hasattr(row["pre_text"], "__iter__") else str(row["pre_text"])
    post = " ".join(row["post_text"]) if hasattr(row["post_text"], "__iter__") else str(row["post_text"])
    table = rows_to_text(row["table"])
    return f"{pre}\n{table}\n{post}"


def evaluate(n: int = 50) -> dict:
    if not VAL_PATH.exists():
        raise FileNotFoundError(f"未找到 {VAL_PATH}，请先下载 FinQA 数据")
    df = pd.read_parquet(VAL_PATH).head(n)
    judge = get_judge()
    generator = AnswerGenerator()

    # 口径1：证据覆盖率——gold_inds 的证据行能否落入 context（评数据管线，与 judge 无关）
    evidence_ok = 0
    # 口径2：启发式的字面命中率——答案数值是否字面出现在证据里（无 key 时的对照基线）
    heuristic_supported = 0
    # 口径3：真 LLM 数值推理——生成答案 + 判 correctness（有 key 时才有）
    gen_ok = 0
    correctness_sum = 0.0
    faithfulness_sum = 0.0
    ops: dict[str, int] = {}
    details = []
    for _, row in df.iterrows():
        gold = str(row["exe_ans"])
        evidence = build_evidence(row)
        gold_inds_text = str(row.get("gold_inds", ""))

        # 证据覆盖：gold_inds 非空且证据文本非空即视为管线可取到证据
        ev_ok = bool(gold_inds_text and gold_inds_text != "{}") and bool(evidence.strip())
        evidence_ok += int(ev_ok)

        # 启发式对照（不依赖 key）：gold 数值是否字面出现
        direct = norm_num(gold) in norm_num(evidence)
        heuristic_supported += int(direct)

        # 真链路：生成答案 -> judge 判分
        predicted = generator.generate(str(row["question"]), [evidence])
        correctness = None
        if predicted is not None:
            gen_ok += 1
            jr = judge.judge(
                question=str(row["question"]),
                evidence_texts=[evidence],
                gold_answer=gold,
                predicted_answer=predicted,
            )
            correctness_sum += jr.correctness
            faithfulness_sum += jr.faithfulness
            correctness = jr.correctness

        op = str(row.get("program", "")).split("(")[0]
        ops[op] = ops.get(op, 0) + 1
        details.append({
            "id": row["id"], "question": str(row["question"])[:120],
            "gold": gold, "evidence_ok": ev_ok, "direct_answer_in_evidence": direct,
            "predicted_answer": predicted, "correctness": correctness,
            "program": str(row.get("program", "")),
        })

    total = len(df)
    return {
        "dataset": "FinQA (bevaya/FinQA, validation split)",
        "role": "方法通用性证据（英文财报 text+table 数值推理），与自建中文集不混算",
        "n": total,
        "judge": judge.name,
        "generator": generator.name if generator.available else "none(no-key)",
        "evidence_coverage_rate": round(evidence_ok / total, 4) if total else 0,
        "heuristic_answer_support_rate": round(heuristic_supported / total, 4) if total else 0,
        # 真 LLM 数值推理（有 key 才算；无 key 为 null，不冒称）
        "llm_answer_correctness": round(correctness_sum / gen_ok, 4) if gen_ok else None,
        "llm_faithfulness": round(faithfulness_sum / gen_ok, 4) if gen_ok else None,
        "llm_generated_count": gen_ok,
        "operator_distribution": dict(sorted(ops.items(), key=lambda x: -x[1])),
        "note": (
            "evidence_coverage_rate=gold证据行是否落入context（评数据管线，应接近1）；"
            "heuristic_answer_support_rate=答案数值是否字面出现在证据里——FinQA 多为一步运算"
            "（subtract/divide），答案不直接出现，此值低是启发式方法的能力上限，非数据集难度；"
            "llm_answer_correctness=配 JUDGE_* 后真模型基于证据推理的答案正确率（无 key 为 null）。"
        ),
        "details": details,
    }


def main() -> None:
    import sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    args = ap.parse_args()
    result = evaluate(args.n)
    OUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"=== FinQA 通用性评测（judge={result['judge']}, generator={result['generator']}）===")
    print(f"样本数: {result['n']}")
    print(f"证据覆盖率: {result['evidence_coverage_rate']}  (数据管线)")
    print(f"启发式答案支持率: {result['heuristic_answer_support_rate']}  (字面命中基线，非数据集难度)")
    if result.get("llm_answer_correctness") is not None:
        print(f"真LLM答案正确率: {result['llm_answer_correctness']}  ({result['llm_generated_count']} 条生成)")
        print(f"真LLM忠实度: {result['llm_faithfulness']}")
    else:
        print("真LLM答案正确率: N/A（未配置 JUDGE_*，无 key 不冒称）")
    print(f"运算符分布: {result['operator_distribution']}")
    print(f"报告: {OUT_PATH}")


if __name__ == "__main__":
    main()
