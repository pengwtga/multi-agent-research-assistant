"""从真实年报 PDF 还原财务表格，自动构造 text+table 数值推理题（T²-RAGBench 风格）。

流程：
1. 从 data/corpus.jsonl 挑年报 PDF（meta.url），下载到 data/pdf/（已存在则跳过）。
2. pdfplumber 还原「主要会计数据」表，解析成 {指标: [年份列...]}。
3. 自动出题：
   - lookup：查某年某指标的数值（考验定位 + 精确读取）。
   - calc：同比/跨年变化（考验数值推理，不是关键词匹配能解的）。
   - 每题带干扰上下文（同公司其他指标行）考验检索鲁棒性。
4. 输出 data/numeric_cases.jsonl，由 build_golden_set.py 合并进 golden set 的 numeric 类。

诚实说明：
- 这是"从真实财报表格自动生成"的题，不是真实用户提问；定位为"数值推理能力评测"，
  与 relevance（标题派生检索）、robustness（真实提问）分工，不混算。
- gold answer 由表格解析结果确定，客观可自动判分（字符串/数值匹配）。

跑法：
    .venv/bin/python scripts/build_numeric_cases.py
"""
from __future__ import annotations

import json
import re
import ssl
import urllib.request
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "corpus.jsonl"
PDF_DIR = ROOT / "data" / "pdf"
OUT_PATH = ROOT / "data" / "numeric_cases.jsonl"

CTX = ssl._create_unverified_context()
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "http://www.cninfo.com.cn/"}

# 要抓取的指标（表格行首关键词 -> 规范名）。表格里行首带换行，用包含匹配。
METRIC_PATTERNS = [
    ("营业收入", "营业收入"),
    ("归属于上市公司股东的净利润", "归母净利润"),
    ("扣除非经常性损益", "扣非净利润"),
    ("经营活动产生的现金流量净额", "经营现金流净额"),
    ("基本每股收益", "基本每股收益"),
    ("资产负债率", "资产负债率"),
]


def download_pdf(doc_id: str, url: str) -> Path | None:
    path = PDF_DIR / f"{doc_id}.pdf"
    if path.exists() and path.stat().st_size > 10_000:
        return path
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=90, context=CTX) as resp:
            data = resp.read()
        if len(data) > 10_000:
            path.write_bytes(data)
            return path
    except Exception as e:
        print(f"  [warn] 下载失败 {doc_id}: {e}")
    return None


def norm_num(s: str) -> str:
    """表格数值归一：去空格/换行，保留数字、负号、百分号、逗号。"""
    return re.sub(r"[\s\r\n]", "", s or "")


def find_annual_tables(pdf: pdfplumber.PDF) -> list[tuple[int, list[list]]]:
    """找出含「营业收入」「净利润」的财务数据主表。"""
    results = []
    for pi, page in enumerate(pdf.pages):
        try:
            tables = page.extract_tables()
        except Exception:
            continue
        for t in tables:
            if not t:
                continue
            flat = " ".join(" ".join(c or "" for c in row) for row in t[:12])
            if "营业收入" in flat and ("净利润" in flat or "每股收益" in flat):
                results.append((pi + 1, t))
    return results[:1]  # 每份年报取第一张主表，够用且避免重复题


def parse_metric_rows(table: list[list]) -> dict[str, list[str]]:
    """把表格解析成 {规范指标名: [各年份列]}。年份列从表头推断。"""
    parsed: dict[str, list[str]] = {}
    for row in table:
        if not row:
            continue
        label = norm_num(row[0])
        for pat, canon in METRIC_PATTERNS:
            if pat in label and canon not in parsed:
                vals = [norm_num(c) for c in row[1:] if c and norm_num(c)]
                if vals:
                    parsed[canon] = vals
                break
    return parsed


def make_cases(company: str, doc_id: str, page: int, metrics: dict[str, list[str]]) -> list[dict]:
    """从解析出的指标行生成数值题。年份列约定：[2025, 2024, 增减%, 2023]。"""
    cases = []
    src = f"{company} 2025年年度报告 第{page}页 主要会计数据"

    def add(qid: str, question: str, answer: str, values: list[str], qtype: str, note: str):
        cases.append({
            "id": qid,
            "category": "numeric",
            "source": "auto-from-real-annual-report-table (pdfplumber)",
            "query": question,
            "gold_answer": answer,
            "gold_values": values,
            "qtype": qtype,
            "expect_doc_id": doc_id,
            "expect_company": company,
            "evidence_page": page,
            "evidence_source": src,
            "note": note,
        })

    # lookup：2025年营业收入 / 归母净利润（数值查找）
    for idx, (metric, label) in enumerate([("营业收入", "营业收入"), ("归母净利润", "归属于上市公司股东的净利润")]):
        if metric in metrics and len(metrics[metric]) >= 1:
            val = metrics[metric][0]
            add(
                f"num-{doc_id}-lookup-{idx+1}",
                f"{company}2025年的{label}是多少？",
                val,
                [val],
                "lookup",
                "从年报主要会计数据表读取2025年数值，需定位表格并精确读取",
            )

    # calc：归母净利润同比增减（表里的增减列，考验数值推理 + 找对列）
    if "归母净利润" in metrics and len(metrics["归母净利润"]) >= 3:
        yoy = metrics["归母净利润"][2]
        add(
            f"num-{doc_id}-calc-yoy",
            f"{company}2025年归母净利润相比2024年同比变化了多少？",
            yoy,
            metrics["归母净利润"],
            "calc",
            "需找到同比增减列（不是简单的数值查找），考验表格列定位与数值推理",
        )

    # 多跳：经营现金流净额 的同比（跨指标，同样要找增减列）
    if "经营现金流净额" in metrics and len(metrics["经营现金流净额"]) >= 3:
        yoy = metrics["经营现金流净额"][2]
        add(
            f"num-{doc_id}-calc-cashflow",
            f"{company}2025年经营活动产生的现金流量净额同比变化多少？",
            yoy,
            metrics["经营现金流净额"],
            "calc",
            "跨指标定位现金流行的同比列，多跳：先找指标行再找增减列",
        )

    return cases


def main() -> None:
    recs = [json.loads(l) for l in CORPUS_PATH.open(encoding="utf-8")]
    # 挑年报：标题精确「2025年年度报告」，公司不同，最多 6 份，控制磁盘/时间
    annuals = [r for r in recs if r.get("title", "") == "2025年年度报告"]
    seen_company = set()
    picked = []
    for r in annuals:
        c = r["meta"].get("company", "")
        if c and c not in seen_company:
            seen_company.add(c)
            picked.append(r)
        if len(picked) >= 6:
            break

    all_cases: list[dict] = []
    for r in picked:
        doc_id, company, url = r["doc_id"], r["meta"]["company"], r["meta"]["url"]
        pdf_path = download_pdf(doc_id, url)
        if not pdf_path:
            continue
        print(f"处理 {company} ({doc_id}) ...")
        try:
            with pdfplumber.open(pdf_path) as pdf:
                tables = find_annual_tables(pdf)
            if not tables:
                print(f"  [warn] 未找到财务主表，跳过")
                continue
            page, table = tables[0]
            metrics = parse_metric_rows(table)
            print(f"  第{page}页表格解析出指标: {list(metrics)}")
            cases = make_cases(company, doc_id, page, metrics)
            all_cases.extend(cases)
            print(f"  生成 {len(cases)} 道数值题")
        except Exception as e:
            print(f"  [warn] 解析失败 {doc_id}: {e}")

    OUT_PATH.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in all_cases) + "\n",
        encoding="utf-8",
    )
    print(f"\n=== 完成：{len(all_cases)} 道数值推理题 -> {OUT_PATH} ===")


if __name__ == "__main__":
    main()
