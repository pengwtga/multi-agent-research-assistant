"""真实用户查询探针：从深交所互动易（irm.cninfo.com.cn）抽样真实投资者提问，
检验 Query Router 与检索在"真 query"上的表现（对比由公告标题构造的 golden set）。

为什么做这个（面试讲解点）：
- golden set 的 query 是从公告标题反向构造的，干净、实体完整、主题明确——偏简单；
- 真实投资者提问来自互动易，口语化、常省略公司名（靠页面上下文）、常问股价/回购进度/股东人数，
  与公告主题常不重合。它能暴露两类问题：路由器会不会误拦真 query、检索在实体缺失时能不能定位到公司。
- 额外对比 "加公司名前缀（query 改写）" 前后的差异，量化 query rewrite 的价值。

用法：
    uv run --frozen --offline python eval/real_query_probe.py --companies 8 --per-company 4
真实问题缓存到 data/real_queries.jsonl（公开网页接口，礼貌抽样，缓存后不再重复请求）。
"""
from __future__ import annotations

import argparse
import json
import random
import re
import ssl
import time
import urllib.parse
import urllib.request
from pathlib import Path

from src.config.settings import Settings
from src.rag.retriever import HybridRetriever

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus.jsonl"
CACHE = ROOT / "data" / "real_queries.jsonl"
REPORT = ROOT / "eval" / "real_query_probe_report.json"

_CTX = ssl.create_default_context()
_HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://irm.cninfo.com.cn/"}


def _lookup_secid(code: str) -> str | None:
    """代码 -> 互动易内部 orgId（secid）。"""
    url = "https://irm.cninfo.com.cn/newircs/index/queryKeyboardInfo?_t=1700000000"
    data = urllib.parse.urlencode({"keyWord": code}).encode()
    req = urllib.request.Request(url, data=data, headers=_HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=15, context=_CTX) as r:
            arr = (json.loads(r.read().decode()).get("data") or [])
        return arr[0].get("secid") if arr else None
    except Exception:
        return None


def _fetch_questions(code: str, secid: str, page_size: int) -> list[dict]:
    url = (
        "https://irm.cninfo.com.cn/newircs/company/question?_t=1700000000"
        f"&stockcode={code}&orgId={secid}&pageSize={page_size}&pageNum=1"
        "&keyWord=&startDay=&endDay="
    )
    req = urllib.request.Request(url, data=b"", headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=20, context=_CTX) as r:
        d = json.loads(r.read().decode())
    out = []
    for row in d.get("rows") or []:
        q = (row.get("mainContent") or "").strip()
        if len(q) < 8:
            continue
        out.append({
            "code": code,
            "company": row.get("companyShortName") or "",
            "question": q,
            "ask_time": row.get("pubDate"),
            "source": "irm.cninfo",
        })
    return out


def doc_to_code() -> dict[str, str]:
    """doc_id -> 证券代码（从语料正文头部的'证券代码：'解析），用于判断 top1 是否命中同一家公司。"""
    m: dict[str, str] = {}
    for line in CORPUS.open(encoding="utf-8"):
        rec = json.loads(line)
        mc = re.search(r"证券代码[：:]\s*([0-9]{6})", rec.get("text", ""))
        if mc:
            m[rec["doc_id"]] = mc.group(1)
    return m


def corpus_companies() -> list[tuple[str, str]]:
    """语料里出现过的 (证券代码, 证券简称)，按出现顺序去重。"""
    seen: dict[str, str] = {}
    for line in CORPUS.open(encoding="utf-8"):
        rec = json.loads(line)
        text = rec.get("text", "")
        m_code = re.search(r"证券代码[：:]\s*([0-9]{6})", text)
        m_name = re.search(r"证券简称[：:]\s*([\u4e00-\u9fa5A-Za-z0-9*]+)", text)
        if m_code and m_code.group(1) not in seen:
            seen[m_code.group(1)] = m_name.group(1) if m_name else ""
    return [(c, n) for c, n in seen.items() if n]


def collect_real_queries(n_companies: int, per_company: int) -> list[dict]:
    """抽样真实投资者提问；已有缓存则直接读缓存（保证可复现）。"""
    if CACHE.exists():
        rows = [json.loads(l) for l in CACHE.read_text(encoding="utf-8").splitlines() if l.strip()]
        if rows:
            return rows

    companies = corpus_companies()
    random.Random(20261220).shuffle(companies)  # 固定种子，保证可复现
    samples: list[dict] = []
    for code, name in companies[:n_companies]:
        secid = _lookup_secid(code)
        if not secid:
            continue
        try:
            rows = _fetch_questions(code, secid, per_company)
        except Exception as e:  # 网络失败跳过，不让探针挂掉
            print(f"  跳过 {code}: {type(e).__name__}")
            continue
        samples.extend(rows)
        time.sleep(0.6)  # 礼貌限速
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in samples), encoding="utf-8"
    )
    return samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--companies", type=int, default=8)
    ap.add_argument("--per-company", type=int, default=4)
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    samples = collect_real_queries(args.companies, args.per_company)
    print(f"\n真实投资者提问 {len(samples)} 条（来源 irm.cninfo，已缓存 data/real_queries.jsonl）")

    settings = Settings()
    retriever = HybridRetriever(settings=settings)
    doc2code = doc_to_code()

    for mode in ("raw", "with_company_prefix"):
        rows = []
        for s in samples:
            query = s["question"] if mode == "raw" else f"{s['company']}：{s['question']}"
            hits = retriever.retrieve(query, top_k=args.top_k)
            decision = retriever.last_route
            top_company_ok = False
            top_score = None
            top_title = None
            for h in hits[:1]:
                top_company_ok = doc2code.get(h.doc_id) == s["code"]
                top_score = round(h.rerank_score if settings.rerank_enabled else h.vector_score, 3)
                top_title = h.title[:28]
            rows.append({
                "code": s["code"], "company": s["company"], "query": query[:80],
                "route": decision.route if decision else None,
                "route_reason": decision.reason if decision else None,
                "n_hits": len(hits),
                "top_company_match": top_company_ok,
                "top_score": top_score,
                "top_title": top_title,
            })

        total = len(rows)
        in_domain = sum(1 for r in rows if r["route"] == "in_domain")
        with_hits = sum(1 for r in rows if r["n_hits"] > 0)
        anchored = sum(1 for r in rows if r["top_company_match"])
        print(f"\n=== 模式 {mode} ===")
        print(f"  样本 {total}  路由 in_domain {in_domain} ({in_domain/total:.1%})  "
              f"有命中 {with_hits} ({with_hits/total:.1%})  top1 同公司 {anchored} ({anchored/total:.1%})")
        if mode == "raw":
            raw_rows = rows
        else:
            prefix_rows = rows

    # 逐条对照打印（raw）
    print("\n=== 明细（raw）：问题 / 路由 / top1 是否同公司 / top 分 ===")
    for r in raw_rows:
        ok = "同公司" if r["top_company_match"] else "异公司/空"
        print(f"  [{r['company']}] {r['query'][:40]:40s} | {r['route']:12s} | {ok:6s} | {r['top_score']}")

    report = {
        "samples": len(raw_rows),
        "config": {
            "routing_enabled": settings.routing_enabled,
            "rerank_enabled": settings.rerank_enabled,
            "top_k": args.top_k,
            "in_domain": sum(1 for r in raw_rows if r["route"] == "in_domain") / len(raw_rows),
            "with_hits": sum(1 for r in raw_rows if r["n_hits"] > 0) / len(raw_rows),
            "top_company_match": sum(1 for r in raw_rows if r["top_company_match"]) / len(raw_rows),
            "in_domain_prefix": sum(1 for r in prefix_rows if r["route"] == "in_domain") / len(prefix_rows),
            "with_hits_prefix": sum(1 for r in prefix_rows if r["n_hits"] > 0) / len(prefix_rows),
            "top_company_match_prefix": sum(1 for r in prefix_rows if r["top_company_match"]) / len(prefix_rows),
        },
        "raw": raw_rows,
        "with_company_prefix": prefix_rows,
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告已写入 {REPORT}")


if __name__ == "__main__":
    main()
