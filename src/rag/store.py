"""pgvector 向量存储层：手写建表、索引、upsert、向量检索。

为什么不直接用 LangChain 的 PGVector：面试项目要证明"我能讲清每一步"，
所以这里手写 SQL + pgvector 适配。生产上可替换为托管向量库，接口不变。

关键生产化设计：
- doc_id + chunk_index 做唯一键，支持幂等 upsert（重复索引不产生重复数据）。
- content_hash 支持增量索引（文档没变则跳过）。
- HNSW 索引（m=16, ef_construction=64）加速 ANN 检索。
- 检索返回距离分数，上层可做阈值过滤（无证据拒答）。
"""
from __future__ import annotations

import hashlib

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from src.config.settings import Settings, get_settings
from src.observability.logging import get_logger
from src.rag.chunking import Chunk

log = get_logger(__name__)


class VectorStore:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.table = self.settings.pg_table
        self.dsn = self.settings.pg_dsn
        self._ensure_table()

    def _connect(self):
        conn = psycopg.connect(self.dsn)
        register_vector(conn)
        return conn

    def _ensure_table(self) -> None:
        """建表 + HNSW 索引（幂等）。"""
        dim = self.settings.embedding_dim
        with self._connect() as conn:
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table} (
                    doc_id       TEXT NOT NULL,
                    chunk_index  INT  NOT NULL,
                    text         TEXT NOT NULL,
                    source       TEXT,
                    title        TEXT,
                    char_start   INT,
                    char_end     INT,
                    meta         JSONB DEFAULT '{{}}'::jsonb,
                    content_hash TEXT NOT NULL,
                    embedding    vector({dim}) NOT NULL,
                    PRIMARY KEY (doc_id, chunk_index)
                );
                """
            )
            # HNSW 索引：向量余弦距离
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_{self.table}_embedding
                ON {self.table} USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64);
                """
            )
        log.info("vectorstore.ensure_table", table=self.table, dim=dim)

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> int:
        """批量 upsert，返回写入条数。ON CONFLICT 保证幂等。"""
        if len(chunks) != len(vectors):
            raise ValueError("chunks 与 vectors 数量不一致")
        rows = [
            (
                c.doc_id,
                c.chunk_index,
                c.text,
                c.source,
                c.title,
                c.char_start,
                c.char_end,
                psycopg.types.json.Jsonb(c.metadata),
                self._hash(c.text),
                v.tolist(),
            )
            for c, v in zip(chunks, vectors)
        ]
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    f"""
                    INSERT INTO {self.table}
                        (doc_id, chunk_index, text, source, title, char_start,
                         char_end, meta, content_hash, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (doc_id, chunk_index) DO UPDATE SET
                        text = EXCLUDED.text,
                        content_hash = EXCLUDED.content_hash,
                        embedding = EXCLUDED.embedding;
                    """,
                    rows,
                )
        log.info("vectorstore.upsert", count=len(rows))
        return len(rows)

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> list[dict]:
        """向量相似度检索，返回带元数据的结果列表。"""
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT doc_id, chunk_index, text, source, title, char_start, char_end, meta,
                       1 - (embedding <=> %s::vector) AS score
                FROM {self.table}
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (query_vec.tolist(), query_vec.tolist(), top_k),
            ).fetchall()
        results = [
            {
                "doc_id": r[0],
                "chunk_index": r[1],
                "text": r[2],
                "source": r[3],
                "title": r[4],
                "char_start": r[5],
                "char_end": r[6],
                "metadata": r[7] or {},
                "score": float(r[8]),
            }
            for r in rows
        ]
        log.info("vectorstore.search", top_k=top_k, hits=len(results))
        return results

    def count(self) -> int:
        with self._connect() as conn:
            return conn.execute(f"SELECT COUNT(*) FROM {self.table};").fetchone()[0]

    def clear(self) -> None:
        """清空表（测试/重建索引用）。"""
        with self._connect() as conn:
            conn.execute(f"TRUNCATE TABLE {self.table};")
        log.info("vectorstore.clear")
