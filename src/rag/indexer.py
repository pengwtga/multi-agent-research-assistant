"""索引构建管线：corpus.jsonl -> 切分 -> 向量化 -> pgvector。

生产化要点：
- --rebuild 先清空再全量重建；否则增量 upsert（content_hash 未变跳过）。
- 分批向量化 + 分批写入，控制内存（不会把 2 万 chunk 一次性塞进显存/内存）。
- 输出索引统计（文档数/chunk 数/耗时），供评测报告引用。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.config.settings import get_settings
from src.observability.logging import get_logger
from src.rag.chunking import chunk_document
from src.rag.embeddings import get_embedder
from src.rag.store import VectorStore

log = get_logger(__name__)


def build_index(corpus_path: str, rebuild: bool = False, batch_size: int = 64) -> dict:
    settings = get_settings()
    store = VectorStore(settings)
    embedder = get_embedder(settings)

    if rebuild:
        store.clear()

    t0 = time.time()
    n_docs = 0
    n_chunks = 0
    batch_chunks = []
    path = Path(corpus_path)
    if not path.exists():
        raise FileNotFoundError(f"语料文件不存在: {path}（先运行 scripts/sample_corpus.py 或 synthetic_corpus.py）")

    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            chunks = chunk_document(
                text=rec["text"],
                doc_id=rec["doc_id"],
                source=rec.get("source", "unknown"),
                title=rec.get("title", ""),
                chunk_size=settings.chunk_size,
                overlap=settings.chunk_overlap,
                metadata=rec.get("meta", {}),
            )
            batch_chunks.extend(chunks)
            n_docs += 1

            if len(batch_chunks) >= batch_size:
                vecs = embedder.embed_documents([c.text for c in batch_chunks])
                n_chunks += store.upsert(batch_chunks, vecs)
                batch_chunks = []

    # 尾批
    if batch_chunks:
        vecs = embedder.embed_documents([c.text for c in batch_chunks])
        n_chunks += store.upsert(batch_chunks, vecs)

    elapsed = time.time() - t0
    stats = {
        "docs": n_docs,
        "chunks": n_chunks,
        "total_in_db": store.count(),
        "provider": settings.embedding_provider,
        "elapsed_sec": round(elapsed, 2),
    }
    log.info("indexer.done", **stats)
    return stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="data/corpus.jsonl")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--batch-size", type=int, default=64)
    a = p.parse_args()
    stats = build_index(a.corpus, a.rebuild, a.batch_size)
    print("\n=== 索引统计 ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
