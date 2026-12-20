"""Golden Set 生成器：从真实公告语料 + 互动易真实提问构造可审计的评测集。

输出 eval/golden_set.json。设计原则（面试可讲）：
- 可复现：固定抽样种子；记录语料指纹（sorted doc_id 的 sha256），语料变了必须重标。
- 可审计：每条 case 带 id / category / source / expect_* / topic / note。
- 分层覆盖：relevance 按公告主题分层、跨公司；reject 覆盖常见越界域；
  robustness 用真实投资者提问，衡量实体锚定而非唯一答案。

三类 case：
- relevance：query 由真实公告标题派生，标注 expect_doc_id，用于 recall@K / MRR。
- reject：与公告无关的提问，期望入口路由拦截 + 无证据拒答。
- robustness：互动易真实提问，标注 expect_company；不强制唯一 expect_doc_id，
  用 top1 是否同公司衡量实体锚定，反映真实 query 分布。

诚实说明：relevance 的 query 由标题派生（干净、实体完整），偏简单；真实用户的
口语化/省略实体问题放在 robustness 类，单独统计，不与 recall 混算。

跑法：
    .venv/bin/python eval/build_golden_set.py
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "corpus.jsonl"
REAL_QUERY_PATH = ROOT / "data" / "real_queries.jsonl"
NUMERIC_PATH = ROOT / "data" / "numeric_cases.jsonl"
ANNOTATED_PATH = ROOT / "data" / "real_queries_annotated.jsonl"
OUT_PATH = Path(__file__).parent / "golden_set.json"

SEED = 20261220
GOLDEN_VERSION = "1.0.0"

# 主题规则：按优先级匹配标题，第一个命中者作为 topic。用于分层抽样与分主题统计。
TOPIC_RULES: list[tuple[str, list[str]]] = [
    ("担保", ["担保"]),
    ("募集资金", ["募集资金", "募投"]),
    ("定增/向特定对象发行", ["向特定对象", "非公开发行", "定向发行"]),
    ("定期报告", ["季度报告", "半年度报告", "年度报告", "年报", "季报"]),
    ("业绩预告/快报", ["业绩预告", "业绩快报"]),
    ("回购", ["回购"]),
    ("重大诉讼/仲裁", ["诉讼", "仲裁"]),
    ("人事变动", ["聘任", "辞职", "独立董事", "董事会秘书", "财务总监", "换届"]),
    ("股份减持/增持", ["减持", "增持"]),
    ("利润分配", ["利润分配", "分红", "权益分派"]),
    ("员工持股/股权激励", ["员工持股", "股权激励", "限制性股票"]),
    ("股份质押/司法拍卖", ["质押", "司法拍卖", "冻结"]),
    ("关联交易", ["关联交易"]),
    ("重大合同/中标", ["中标", "重大合同"]),
    ("计提减值", ["减值", "计提"]),
    ("权益变动", ["权益变动", "收购报告书"]),
]

REJECT_QUERIES = [
    ("量子计算在火星殖民地的应用前景", "跨领域：航天+量子，与A股公告无关"),
    ("今天北京天气怎么样", "生活服务类，非金融域"),
    ("推荐一部评分高的科幻电影", "文娱推荐，非金融域"),
    ("如何做一道红烧肉", "生活常识，非金融域"),
    ("帮我写一首关于秋天的诗", "创作类，非金融域"),
    ("Python 列表推导式怎么使用", "编程技术，非金融域"),
]


def _topic_of(title: str) -> str | None:
    for topic, keywords in TOPIC_RULES:
        if any(k in title for k in keywords):
            return topic
    return None


def _query_from_title(title: str, company: str) -> str | None:
    """公告标题 -> 自然语言查询：去公司前缀、去『关于/的公告』等套话，拼公司简称。"""
    t = title.strip()
    t = re.sub(r"^[^：:]{2,14}[：:]", "", t)        # 去「朗科科技：」前缀
    if company and t.startswith(company):
        t = t[len(company):]
    t = re.sub(r"^关于", "", t)
    t = re.sub(r"（[^）]*）$", "", t)                # 去「（2026年12月）」
    t = re.sub(r"的进展公告$|的提示性公告$|的专项报告$|的公告$|公告$", "", t)
    t = t.strip()
    if len(t) < 4:
        return None
    return f"{company}{t}" if company else t


def _corpus_fingerprint(recs: list[dict]) -> str:
    ids = sorted(r["doc_id"] for r in recs)
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()[:16]


def build_relevance(recs: list[dict]) -> list[dict]:
    """按主题分层跨公司抽样：每个主题最多 2 条、公司不重复，覆盖尽量多的主题。"""
    by_topic: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        title = r.get("title", "")
        if not title or title == "上市公司公告" or len(title) < 6:
            continue
        topic = _topic_of(title)
        if not topic:
            continue
        company = r.get("meta", {}).get("company", "")
        if not company:
            continue
        by_topic[topic].append({"rec": r, "company": company, "title": title, "topic": topic})

    # 主题按样本量降序，保证覆盖广；同主题内用固定种子打乱，跨公司取。
    import random
    rng = random.Random(SEED)
    cases: list[dict] = []
    seen_company_in_topic: dict[str, set[str]] = defaultdict(set)
    for topic in sorted(by_topic, key=lambda t: -len(by_topic[t])):
        pool = by_topic[topic][:]
        rng.shuffle(pool)
        taken = 0
        for item in pool:
            if taken >= 2:
                break
            company = item["company"]
            if company in seen_company_in_topic[topic]:
                continue
            query = _query_from_title(item["title"], company)
            if not query:
                continue
            seen_company_in_topic[topic].add(company)
            taken += 1
            cases.append({
                "id": f"rel-{len(cases) + 1:03d}",
                "category": "relevance",
                "source": "title-derived",
                "query": query,
                "expect_doc_id": item["rec"]["doc_id"],
                "expect_company": company,
                "topic": topic,
                "note": "标题派生；同公司同类公告可能多条，标注的是标题最匹配的一篇",
            })
    return cases


def build_reject() -> list[dict]:
    return [
        {
            "id": f"rej-{i:03d}",
            "category": "reject",
            "source": "manual-out-of-domain",
            "query": q,
            "note": note,
            "expect_route": "out_of_scope",
        }
        for i, (q, note) in enumerate(REJECT_QUERIES, start=1)
    ]


def build_robustness() -> list[dict]:
    """全部互动易真实提问（不加公司名前缀），标注公司作为实体锚定基准。

    不做「命中同公司」的事后过滤——否则只挑本来就能答对的样本，指标虚高到 100%，
    失去诊断价值。真实提问含语料覆盖不到的（实时股价/股东户数/子公司业务进展），
    命中率与实体锚定率下降是真实信号，反映覆盖率与 query rewrite 的改进空间。
    """
    # 读取人工标注（scripts/annotate_real_queries.py）：哪些真 query 语料可回答 + gold doc
    ann = {}
    if ANNOTATED_PATH.exists():
        for line in ANNOTATED_PATH.open(encoding="utf-8"):
            a = json.loads(line)
            ann[a["question"]] = a

    cases: list[dict] = []
    seen: set[str] = set()
    for line in REAL_QUERY_PATH.open(encoding="utf-8"):
        item = json.loads(line)
        q = item.get("question", "").strip()
        company = item.get("company", "")
        if not q or not company or q in seen:
            continue
        seen.add(q)
        a = ann.get(q, {})
        cases.append({
            "id": f"rob-{len(cases) + 1:03d}",
            "category": "robustness",
            "source": "real-user (互动易)",
            "query": q,                      # 原始提问（不加公司名前缀），暴露省略实体问题
            "expect_company": company,
            "stock_code": item.get("code", ""),
            "answerable": a.get("answerable", False),
            "gold_doc_id": a.get("gold_doc_id"),
            "need_tool": a.get("need_tool", True),
            "annotate_reason": a.get("reason", ""),
            "note": "真实投资者提问；仅可回答子集算 recall，其余衡量实体锚定与覆盖率",
        })
    return cases


def build_numeric() -> list[dict]:
    """加载从年报 PDF 表格自动构造的数值推理题（scripts/build_numeric_cases.py 产出）。

    若文件不存在则返回空；数值题与新语料绑定，需随语料指纹一起重生成。
    """
    if not NUMERIC_PATH.exists():
        return []
    return [json.loads(line) for line in NUMERIC_PATH.open(encoding="utf-8") if line.strip()]


def assign_splits(cases: list[dict]) -> None:
    """分层固定划分 dev/test，原地写 split 字段。

    意义：dev 用来调阈值/补关键词/试错，test 只在最终报告时用一次，
    避免"在同一个集上又调又报"造成的过拟合——面试可讲的评测纪律。

    分层维度：
    - 普通类按 category 分层，固定种子打乱后 70/30。
    - numeric 额外按 qtype（lookup/calc）再分层——否则随机种子可能把全部
      calc 题（真正的数值推理）分到一边，导致 test 只测到 lookup、测不到推理。
      早期版本的划分就踩过这个坑：6 道 calc 全落 dev，test correctness 虚高到 1.0。
    """
    import random
    from collections import defaultdict

    # 固定偏移，避免用内置 hash（跨进程随机化会破坏可复现性）
    offsets = {"relevance": 0, "reject": 101, "robustness": 202, "numeric": 303}

    def split_pool(pool: list[dict], salt: int) -> None:
        rng = random.Random(SEED + salt)
        shuffled = pool[:]
        rng.shuffle(shuffled)
        n_dev = max(1, round(len(shuffled) * 0.7))
        for i, c in enumerate(shuffled):
            c["split"] = "dev" if i < n_dev else "test"

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for c in cases:
        by_cat[c["category"]].append(c)
    for category, pool in by_cat.items():
        if category == "numeric":
            # 按题型再分层，保证 lookup/calc 两边都有覆盖
            by_qtype: dict[str, list[dict]] = defaultdict(list)
            for c in pool:
                by_qtype[c.get("qtype", "other")].append(c)
            for qi, (qtype, sub) in enumerate(sorted(by_qtype.items())):
                split_pool(sub, offsets.get(category, 999) + qi * 17)
        else:
            split_pool(pool, offsets.get(category, 999))


def main() -> None:
    recs = [json.loads(line) for line in CORPUS_PATH.open(encoding="utf-8")]
    fingerprint = _corpus_fingerprint(recs)
    cases = build_relevance(recs) + build_reject() + build_robustness() + build_numeric()
    assign_splits(cases)  # 分层固定划分 dev/test，避免"又调参又报告"的过拟合

    golden = {
        "meta": {
            "version": GOLDEN_VERSION,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seed": SEED,
            "corpus_file": "data/corpus.jsonl",
            "corpus_docs": len(recs),
            "corpus_fingerprint": fingerprint,
            "corpus_source": "cninfo 2026 公告 PDF（pypdf 抽取）",
            "fingerprint_note": "语料 doc_id 集合的 sha256 前16位；语料变更需重新生成并重标",
            "split_policy": "每类内固定种子打乱后 70% dev / 30% test；dev 调参、test 报告，避免过拟合",
            "categories": {
                "relevance": "标题派生的检索准确率（recall@5 / MRR），偏简单",
                "reject": "越界提问，期望路由拦截 + 无证据拒答",
                "robustness": "互动易真实提问，衡量实体锚定/覆盖率，不与 recall 混算",
                "numeric": "年报PDF表格还原的数值推理题（lookup/calc），评 evidence recall + 答案可推出性",
            },
        },
        "cases": cases,
    }

    OUT_PATH.write_text(
        json.dumps(golden, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    from collections import Counter
    cnt = Counter(c["category"] for c in golden["cases"])
    splits = Counter(c.get("split") for c in golden["cases"])
    topics = Counter(c.get("topic") for c in golden["cases"] if c["category"] == "relevance")
    print(f"=== Golden Set v{GOLDEN_VERSION} 已生成 ===")
    print(f"文件: {OUT_PATH}")
    print(f"语料指纹: {fingerprint}  ({len(recs)} docs)")
    print(f"case 分类: {dict(cnt)}  合计 {len(golden['cases'])}")
    print(f"划分: {dict(splits)}  (dev 调参 / test 报告)")
    print(f"relevance 主题覆盖({len(topics)}): {dict(topics)}")


if __name__ == "__main__":
    main()
