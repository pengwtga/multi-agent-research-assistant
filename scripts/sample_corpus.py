"""语料抽样：从 ModelScope FinCorpus 抽取【真实】上市公司公告，落盘 data/corpus.jsonl。

为什么不直接 MsDataset.load(streaming=True)：
- modelscope 1.18 + datasets 版本组合有 bug（streaming 参数重复传入报错）。
- 全量文件 5.5GB，磁盘装不下。
- 改用 HTTP Range 只下载 gz 文件前 N MB + zlib 增量解压，解出前几百条真实公告，
  磁盘只占几 MB——这是受限环境下抽真实数据的可靠做法（已实测）。

格式（来自真实数据首行）：
  {"text": "证券代码：300440 证券简称：运达科技...公告正文...", "meta": {"source": "announcement"}}

用法：
    uv run python scripts/sample_corpus.py --n 300

降级：网络失败时提示用 synthetic_corpus.py（合成语料），但默认走真实数据。
"""
from __future__ import annotations

import argparse
import json
import re
import urllib.request
import zlib
from pathlib import Path

# ModelScope 数据集文件直链模板
URL_TEMPLATE = (
    "https://www.modelscope.cn/api/v1/datasets/Duxiaoman-DI/FinCorpus/repo"
    "?Revision=master&FilePath=data/{filename}"
)
DEFAULT_FILE = "announcement_data.jsonl.gz"  # 真实上市公司公告
CHUNK_BYTES = 6 * 1024 * 1024  # 只下载前 6MB 压缩数据（约解出 1200+ 条公告）


def _fetch_prefix(filename: str, nbytes: int) -> bytes:
    """HTTP Range 只下载文件前 nbytes 字节。"""
    url = URL_TEMPLATE.format(filename=filename)
    req = urllib.request.Request(
        url, headers={"Range": f"bytes=0-{nbytes - 1}", "User-Agent": "Mozilla/5.0"}
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def _iter_lines(raw: bytes):
    """增量解压 gzip（忽略被截断的尾部），逐行产出完整 JSONL 记录。"""
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
    text = dec.decompress(raw).decode("utf-8", "ignore")
    lines = [ln for ln in text.split("\n") if ln.strip()]
    for ln in lines[:-1]:  # 末行可能不完整，丢弃
        try:
            yield json.loads(ln)
        except json.JSONDecodeError:
            continue


def _extract_meta(text: str) -> dict:
    """从真实公告文本中抽取证券代码、简称、公告标题——用于引用溯源。"""
    code = re.search(r"证券代码[：:]\s*(\d{6})", text)
    name = re.search(r"证券简称[：:]\s*([\u4e00-\u9fa5A-Za-z0-9*]+)", text)
    # 标题通常是第二个非空行，或"关于...的公告"
    title_m = re.search(r"(关于[^\n]{2,60}?(?:公告|报告|计划|议案))", text)
    return {
        "company": name.group(1) if name else "",
        "code": code.group(1) if code else "",
        "title": title_m.group(1) if title_m else "",
    }


def sample(n: int, out_path: Path, filename: str = DEFAULT_FILE) -> int:
    print(f"[1/3] Range 下载 {filename} 前 {CHUNK_BYTES // 1024 // 1024}MB（真实公告）...")
    try:
        raw = _fetch_prefix(filename, CHUNK_BYTES)
    except Exception as e:
        print(f"下载失败: {type(e).__name__} {e}")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with out_path.open("w", encoding="utf-8") as f:
        for rec in _iter_lines(raw):
            text = rec.get("text", "")
            if len(text) < 100:
                continue
            meta = _extract_meta(text)
            title = meta["title"] or (f"{meta['company']}公告" if meta["company"] else "上市公司公告")
            record = {
                "doc_id": f"fin-{kept:06d}",
                "title": title,
                "source": rec.get("meta", {}).get("source", "announcement"),
                "text": text[:3000],  # 单篇截断，控制 chunk 数
                "meta": meta,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept += 1
            if kept >= n:
                break

    print(f"[2/3] 已抽样 {kept} 条真实公告到 {out_path}")
    return kept


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--out", type=str, default="data/corpus.jsonl")
    p.add_argument("--file", type=str, default=DEFAULT_FILE,
                   help="数据集文件名（默认 announcement_data.jsonl.gz）")
    a = p.parse_args()
    n = sample(a.n, Path(a.out), a.file)
    if n == 0:
        print("抽样失败，可降级用 synthetic_corpus.py（合成语料，非真实）")
        raise SystemExit(1)
    print("[3/3] 完成。下一步：python -m src.rag.indexer --rebuild")


if __name__ == "__main__":
    main()
