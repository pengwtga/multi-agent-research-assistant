"""2026 年公告语料抽样（巨潮资讯网 cninfo）：公告查询 API + PDF 文本抽取（pypdf）。

为什么要换 2026 语料：
- 原 300 篇语料是约 2017 年前后的公告，而真实投资者提问（互动易）问的是 2026 年的
  股东户数、回购进度、定增进展、业绩等内容——语料覆盖不到，有命中率天然低。
- 换成 2026 年公告后，真实 query 探针与 golden set 都能测"检索在当下语料上的表现"。

抽样策略（300 篇，固定可复现）：
1. 优先抽「真实提问涉及的公司」（data/real_queries.jsonl 里的 6 家公司）2026 年公告，
   每家公司最多 --per-company 篇（过滤掉议事规则/制度/独立董事声明等模板化文件与英文版）；
2. 其余从 2026 年深市/沪市公告流水中按日期倒序补足，只保留实质性公告
   （回购/减持/业绩/诉讼/中标/担保/质押/定增/股权激励/股东大会/风险提示/问询回复等）。
3. 逐篇下载 PDF（static.cninfo.com.cn）→ pypdf 抽文本 → 统一 schema 落 data/corpus.jsonl：
   {doc_id: "cn-xxxxxx", title, source: "announcement", text, meta: {code, company, date, url}}

用法：
    uv run --frozen --offline python scripts/sample_corpus_cninfo.py --n 300 --per-company 25
"""
from __future__ import annotations

import argparse
import io
import json
import re
import ssl
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "corpus.jsonl"
REAL_Q = ROOT / "data" / "real_queries.jsonl"

QUERY_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
STATIC_URL = "http://static.cninfo.com.cn/"
_DATE = "2026-01-01~2026-12-20"
_HDRS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Referer": "http://www.cninfo.com.cn/",
    "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
}
_CTX = ssl.create_default_context()

# 过滤：模板化/非实质公告
SKIP_TITLE = re.compile(
    r"议事规则|管理制度|独立董事|英文|Work Report|公司章程|章程（|候选人声明|提名人声明|"
    r"募集资金管理办法|信息披露事务|投资者关系管理|内部审计"
)
# 保留：实质性公告关键词
KEEP_TITLE = re.compile(
    r"回购|减持|增持|业绩|预告|快报|诉讼|仲裁|中标|合同|担保|质押|定增|向特定对象|"
    r"股权激励|员工持股|股东大会|董事会决议|监事会|权益变动|风险提示|问询|回复|年报|年度报告|"
    r"半年度报告|季度报告|募集资金|关联交易|收购|重组|停牌|复牌|分红|利润分配|会计|计提|变更|"
    r"聘任|辞职|诉讼|重整|重整计划|实控人|控制权"
)


def _strip_tags(s: str) -> str:
    return re.sub(r"<[^>]+>", "", s or "").strip()


def cninfo_page(keyword: str = "", page: int = 1, page_size: int = 30, column: str = "szse",
                se_date: str = _DATE) -> dict:
    params = {
        "pageNum": page, "pageSize": page_size, "column": column, "tabName": "fulltext",
        "plate": "", "stock": "", "searchkey": keyword, "secDate": "", "tdate": "",
        "type": "", "trade": "", "seDate": se_date, "sortName": "", "sortType": "",
        "isHLtitle": "true",
    }
    req = urllib.request.Request(QUERY_URL, data=urllib.parse.urlencode(params).encode(),
                                 headers=_HDRS)
    with urllib.request.urlopen(req, timeout=25, context=_CTX) as r:
        return json.loads(r.read().decode())


def collect_company(code: str, limit: int) -> list[dict]:
    """某家公司 2026 年公告（过滤模板类，保留实质性）。"""
    picked: list[dict] = []
    page = 1
    while len(picked) < limit and page <= 12:
        try:
            d = cninfo_page(keyword=code, page=page, page_size=30)
        except Exception:
            break
        anns = d.get("announcements") or []
        if not anns:
            break
        for a in anns:
            title = _strip_tags(a.get("announcementTitle") or "")
            if not title or SKIP_TITLE.search(title):
                continue
            if not KEEP_TITLE.search(title):
                continue
            picked.append({
                "code": a.get("secCode"), "company": _strip_tags(a.get("secName") or ""),
                "title": title, "adjunct": a.get("adjunctUrl"),
                "date": a.get("announcementTime"),
            })
            if len(picked) >= limit:
                break
        page += 1
        time.sleep(0.25)
    return picked[:limit]


def collect_broad(n: int, column: str, exclude_codes: set[str]) -> list[dict]:
    """从某交易所 2026 年公告流水按时间倒序补足实质性公告。"""
    out: list[dict] = []
    page = 1
    while len(out) < n and page <= 40:
        try:
            d = cninfo_page(page=page, page_size=30, column=column)
        except Exception:
            break
        anns = d.get("announcements") or []
        if not anns:
            break
        for a in anns:
            code = a.get("secCode") or ""
            title = _strip_tags(a.get("announcementTitle") or "")
            if not code or code in exclude_codes:
                continue
            if not title or SKIP_TITLE.search(title) or not KEEP_TITLE.search(title):
                continue
            if len(title) < 8:
                continue
            out.append({
                "code": code, "company": _strip_tags(a.get("secName") or ""), "title": title,
                "adjunct": a.get("adjunctUrl"), "date": a.get("announcementTime"),
            })
            if len(out) >= n:
                break
        page += 1
        time.sleep(0.25)
    return out[:n]


def download_pdf_text(adjunct: str) -> str:
    """下载 PDF 并抽文本；失败返回空串（上层跳过）。"""
    from pypdf import PdfReader

    for attempt in range(2):
        try:
            req = urllib.request.Request(STATIC_URL + adjunct, headers=_HDRS)
            with urllib.request.urlopen(req, timeout=40, context=_CTX) as r:
                raw = r.read()
            reader = PdfReader(io.BytesIO(raw))
            pages = []
            for pg in reader.pages:
                try:
                    pages.append(pg.extract_text() or "")
                except Exception:
                    continue
            txt = "\n".join(pages)
            return _clean(txt)
        except Exception as e:
            if attempt == 0:
                print(f"  [pdf-retry] {adjunct} {type(e).__name__}: {str(e)[:120]}", flush=True)
            if attempt == 1:
                return ""
            time.sleep(0.8)
    return ""


def _clean(t: str) -> str:
    t = t.replace("\x00", " ").replace("\u3000", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{2,}", "\n", t)
    # 去掉页码/页眉噪声（"第 1 页 共 5 页"）
    t = re.sub(r"第\s*\d+\s*页\s*共\s*\d+\s*页", "", t)
    return t.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--per-company", type=int, default=25)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    # 1) 真实提问涉及的公司（优先，保证探针有语料可查）
    real_codes: list[tuple[str, str]] = []
    if REAL_Q.exists():
        seen = set()
        for line in REAL_Q.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            q = json.loads(line)
            if q["code"] not in seen:
                seen.add(q["code"])
                real_codes.append((q["code"], q.get("company") or ""))
    print(f"真实提问涉及公司 {len(real_codes)} 家:", [c for c, _ in real_codes])

    todo: list[dict] = []
    for code, _name in real_codes:
        anns = collect_company(code, args.per_company)
        print(f"  {code}: 抽到 {len(anns)} 篇")
        todo.extend(anns)

    # 2) 其余：深市 + 沪市公告流水补足
    need = max(0, args.n - len(todo))
    exclude = {c for c, _ in real_codes}
    if need > 0:
        half = (need + 1) // 2
        sz = collect_broad(half, "szse", exclude)
        sh = collect_broad(need - len(sz), "sse", exclude)
        print(f"  broad 补足: szse {len(sz)} + sse {len(sh)}")
        todo.extend(sz + sh)

    print(f"待下载 {len(todo)} 篇 PDF，开始抓取/解析（并发 4）...")

    def fetch(item: dict) -> dict | None:
        text = download_pdf_text(item["adjunct"]) if item.get("adjunct") else ""
        if len(text) < 150:  # 扫描件/空文本跳过
            return None
        header = f"证券代码：{item['code']}  证券简称：{item['company']}\n标题：{item['title']}\n"
        if "证券代码" not in text:
            text = header + text
        if len(text) > 30000:
            text = text[:30000]
        return {**item, "text": text}

    kept: list[dict] = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=4) as ex:
        for idx, res in enumerate(ex.map(fetch, todo)):
            if res:
                kept.append(res)
            if (idx + 1) % 25 == 0:
                print(f"  进度 {idx+1}/{len(todo)} 成功 {len(kept)} ({time.time()-t0:.0f}s)", flush=True)
    kept = kept[: args.n]

    out = Path(args.out)
    with out.open("w", encoding="utf-8") as f:
        for i, r in enumerate(kept):
            doc = {
                "doc_id": f"cn-{i+1:06d}",
                "title": r["title"],
                "source": "announcement",
                "text": r["text"],
                "meta": {
                    "stock_code": r["code"], "company": r["company"],
                    "date": r.get("date"), "url": STATIC_URL + (r.get("adjunct") or ""),
                },
            }
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    lens = [len(r["text"]) for r in kept]
    comps = {r["code"] for r in kept}
    print(f"\n完成：{len(kept)} 篇 -> {out}  ({time.time()-t0:.0f}s)")
    print(f"  公司数 {len(comps)}；文本长度 min/median/max = {min(lens)}/{sorted(lens)[len(lens)//2]}/{max(lens)}")
    print(f"  其中真实提问公司公告 {sum(1 for r in kept if r['code'] in exclude)} 篇")


if __name__ == "__main__":
    main()
