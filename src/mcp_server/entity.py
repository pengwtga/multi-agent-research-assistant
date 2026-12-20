"""实体解析：公司简称 / *ST 名 -> 6 位股票代码。

为什么单独做（面试可讲）：21 条真实提问的 `code` 字段在 user query 里常被省略，
只说"公司""贵公司"或带 *ST 前缀。之前 robustness 评测已证实"省略实体时 top1 锚定错公司"，
故在调用行情/事件工具前必须先解析实体，解析失败要明确报 AMBIGUOUS_ENTITY 让上层澄清，
绝不猜一个代码（猜错代码 = 答错公司 = 严重错误）。

数据源：语料 data/corpus.jsonl 的 meta.company + meta.stock_code（已覆盖 56 家公司）。
生产可换 stock_basic 全量列表 + 简称变更表，接口不变。
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from src.config.settings import get_settings
from src.observability.logging import get_logger

log = get_logger(__name__)


def _normalize(name: str) -> str:
    """归一化为可匹配形态：去 *ST/ST 前缀、去空格标点、去全角。"""
    s = name.strip()
    s = re.sub(r"^\*?ST", "", s)          # *ST宝馨 -> 宝馨；ST华塑 -> 华塑
    s = re.sub(r"[\s（）()·\-—]", "", s)
    return s.lower()


@lru_cache(maxsize=1)
def build_company_index() -> dict[str, str]:
    """从语料构建 归一化公司名 -> 股票代码。若一名对多码，记第一个并告警。"""
    settings = get_settings()
    corpus = Path(settings.data_dir) / "corpus.jsonl"
    index: dict[str, str] = {}
    conflict: dict[str, set[str]] = {}
    if not corpus.exists():
        log.warning("entity.corpus_missing", path=str(corpus))
        return index
    for line in corpus.open(encoding="utf-8"):
        rec = json.loads(line)
        meta = rec.get("meta", {})
        company = meta.get("company", "")
        code = meta.get("stock_code", "")
        if not company or not (code.isdigit() and len(code) == 6):
            continue
        key = _normalize(company)
        if key in index and index[key] != code:
            conflict.setdefault(key, {index[key]}).add(code)
        else:
            index[key] = code
    if conflict:
        log.warning("entity.name_conflict", conflict={k: sorted(v) for k, v in conflict.items()})
    log.info("entity.index_ready", companies=len(index))
    return index


def resolve_company(text: str) -> dict:
    """从文本里识别公司名并解析代码。

    返回 {"error_code":"OK","company":...,"code":...} 或
          {"error_code":"AMBIGUOUS_ENTITY"/"NOT_FOUND", "message":...}。
    """
    index = build_company_index()
    if not index:
        return {"error_code": "NOT_FOUND", "message": "公司索引为空"}
    hits: dict[str, str] = {}
    for name_norm, code in index.items():
        # 归一化后的名字至少 2 字，避免过短误命中
        if len(name_norm) >= 2 and name_norm in _normalize(text):
            hits[code] = name_norm
    if not hits:
        return {"error_code": "NOT_FOUND", "message": "未从问题中识别出已知公司"}
    if len(hits) > 1:
        return {
            "error_code": "AMBIGUOUS_ENTITY",
            "message": f"问题涉及多家公司：{list(hits.values())}，需明确是哪家",
            "candidates": [{"company": v, "code": k} for k, v in hits.items()],
        }
    code, name_norm = next(iter(hits.items()))
    return {"error_code": "OK", "company": name_norm, "code": code}


def resolve_by_company(company: str) -> dict:
    """已知公司名（如 annotated 里的 company 字段）直接解析，不走文本扫描。"""
    if not company:
        return {"error_code": "NOT_FOUND", "message": "公司名为空"}
    index = build_company_index()
    code = index.get(_normalize(company))
    if not code:
        return {"error_code": "NOT_FOUND", "message": f"公司「{company}」不在索引中"}
    return {"error_code": "OK", "company": company, "code": code}
