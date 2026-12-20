"""合成金融语料生成器（降级/种子语料）。

用途：
1. ModelScope 网络不可达时，生成带真实结构的语料保证管线跑通；
2. 生成结构规整的语料便于 golden set 评测（已知答案来自哪些文档）。

说明：这些是模板化合成文本，不是真实公告；面试时明确说明"真实项目接
ModelScope FinCorpus，这里用合成语料保证离线可复现"，是诚实且专业的取舍。
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

COMPANIES = [
    ("华远科技", "600101", "信息技术"),
    ("中盛能源", "600205", "能源"),
    ("恒瑞医药", "600308", "医药生物"),
    ("安泰金融", "601122", "银行"),
    ("远景制造", "603456", "机械设备"),
    ("启明消费", "002178", "食品饮料"),
    ("联创电子", "002333", "电子"),
    ("国联材料", "600889", "有色金属"),
]

SECTIONS = [
    "公司基本情况", "报告期经营情况", "主要财务数据", "风险提示",
    "未来展望", "公司治理", "研发投入", "市场分析",
]

TEMPLATES = [
    "{company}（{code}）{year}年度报告显示，公司全年实现营业收入约{rev}亿元，"
    "同比增长{growth}%。归属于上市公司股东的净利润约{profit}亿元。"
    "报告期内，公司所属行业为{industry}，主营业务保持稳定。",
    "在{section}方面，{company}持续推进降本增效。管理层表示，{year}年原材料价格波动"
    "对毛利率造成一定压力，但通过优化供应链，全年毛利率维持在{growth}%左右。",
    "风险提示：{company}在{year}年年报中指出，宏观经济不确定性、{industry}行业竞争加剧"
    "以及汇率波动可能影响公司业绩。公司已建立套期保值机制对冲部分风险。",
    "研发方面，{company}{year}年研发投入约{rev}亿元，占营业收入比重持续提升。"
    "公司{industry}领域的核心技术已取得多项专利，研发投入同比增{growth}%。",
    "未来展望：{company}计划{year}年进一步拓展{industry}市场，"
    "预计资本开支约{profit}亿元，主要用于产能升级与数字化转型。",
]


def generate(n: int, out_path: Path, seed: int = 42) -> int:
    rng = random.Random(seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for i in range(n):
            name, code, industry = rng.choice(COMPANIES)
            year = rng.choice([2019, 2020, 2021])
            tpl = rng.choice(TEMPLATES)
            section = rng.choice(SECTIONS)
            text = tpl.format(
                company=name, code=code, industry=industry, year=year,
                section=section, rev=rng.randint(10, 500),
                profit=rng.randint(2, 80), growth=rng.randint(3, 35),
            )
            # 拼几段让 chunk 切分有意义
            body = "\n\n".join(
                text + f"\n补充说明：{name}{year}年{section}详见公司正式披露文件。"
                for _ in range(3)
            )
            record = {
                "doc_id": f"syn-{i:06d}",
                "title": f"{name}{year}年度报告-{section}",
                "source": "synthetic",
                "text": body,
                "meta": {"company": name, "code": code, "year": year, "section": section},
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"生成 {n} 条合成语料 -> {out_path}")
    return n


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--out", type=str, default="data/corpus.jsonl")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    generate(a.n, Path(a.out), a.seed)
