"""检索编排层：Query Routing -> 向量+BM25 混合召回 -> RRF 融合 -> bge-reranker 精排 -> 溯源。

两道质量关卡（面试核心讲解点）：
- 入口 Query Routing：先判断问题该不该查，越界问题直接拒答，不浪费检索也不污染结果。
- 出口 reranker：cross-encoder 对候选精排（比向量余弦更准，因为 query 和 passage 联合编码），
  低于阈值视为不相关。向量余弦阈值作为无 reranker 时的兜底。

为什么混合召回 + 精排两段式：
- 召回阶段要"全"（向量语义 + BM25 关键词，RRF 融合），宁可多召回候选；
- 精排阶段要"准"（cross-encoder 逐对打分），把候选重排取 top_k。
  这是工业界 RAG 的标准范式（recall-first, precision-later）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi

from src.config.settings import Settings, get_settings
from src.observability.logging import get_logger
from src.rag.embeddings import BaseEmbedder, get_embedder
from src.rag.router import QueryRouter, RouteDecision
from src.rag.store import VectorStore

log = get_logger(__name__)


@dataclass
class RetrievalHit:
    text: str
    score: float          # 最终排序分：rerank 开启时为 cross-encoder 分，否则 RRF 分
    vector_score: float   # 向量原始余弦
    rerank_score: float = 0.0  # cross-encoder 分（rerank 关闭时为 0）
    doc_id: str = ""
    source: str = ""
    title: str = ""
    char_start: int = 0
    char_end: int = 0
    chunk_index: int = 0
    metadata: dict = field(default_factory=dict)

    def citation(self) -> str:
        return f"[{self.title}｜{self.source}｜第{self.chunk_index + 1}段]"

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "score": round(self.score, 4),
            "vector_score": round(self.vector_score, 4),
            "rerank_score": round(self.rerank_score, 4),
            "citation": self.citation(),
            "doc_id": self.doc_id,
            "source": self.source,
        }


class HybridRetriever:
    def __init__(self, settings: Settings | None = None, embedder: BaseEmbedder | None = None):
        self.settings = settings or get_settings()
        self.store = VectorStore(self.settings)
        self.embedder = embedder or get_embedder(self.settings)
        self.router = QueryRouter(self.settings, self.embedder)
        self._bm25: BM25Okapi | None = None
        self._bm25_corpus: list[dict] = []
        self._reranker = None
        self.last_route: RouteDecision | None = None  # 可观测：记录最近一次路由决策

    def _build_bm25(self) -> None:
        if self._bm25 is not None:
            return
        with self.store._connect() as conn:
            rows = conn.execute(
                f"SELECT doc_id, chunk_index, text, source, title, char_start, char_end, meta "
                f"FROM {self.store.table};"
            ).fetchall()
        self._bm25_corpus = [
            {
                "doc_id": r[0], "chunk_index": r[1], "text": r[2], "source": r[3],
                "title": r[4], "char_start": r[5], "char_end": r[6], "metadata": r[7] or {},
            }
            for r in rows
        ]
        tokenized = [list(doc["text"]) for doc in self._bm25_corpus]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None
        log.info("retriever.bm25_built", docs=len(self._bm25_corpus))

    def _get_reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            import os

            model_path = self.settings.rerank_model
            local = f"{self.settings.data_dir}/../models/bge-reranker-base"
            path = local if os.path.isdir(local) else model_path
            log.info("retriever.load_reranker", path=path)
            self._reranker = CrossEncoder(path, device=self.settings.embedding_device)
        return self._reranker

    @staticmethod
    def _rrf(rankings: list[list[tuple[str, int]]], k: int = 60) -> dict[tuple[str, int], float]:
        """RRF 融合：score(d) = Σ 1/(k + rank(d))。key 为 (doc_id, chunk_index)。"""
        scores: dict[tuple[str, int], float] = {}
        for ranking in rankings:
            for rank, key in enumerate(ranking, start=1):
                scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
        return scores

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievalHit]:
        top_k = top_k or self.settings.top_k
        cand_k = self.settings.candidate_k

        # === 关卡 1：Query Routing（入口拦截）===
        decision = self.router.route(query)
        self.last_route = decision
        log.info("retriever.route", query=query[:20], route=decision.route, reason=decision.reason)
        if decision.route == "out_of_scope":
            log.info("retriever.reject_by_route", query=query[:20])
            return []

        # 1) 向量检索
        q_vec = self.embedder.embed_query(query)
        vec_results = self.store.search(q_vec, top_k=cand_k)

        # 2) BM25 检索（可选）
        bm25_results: list[dict] = []
        if self.settings.bm25_enabled:
            self._build_bm25()
            if self._bm25 and self._bm25_corpus:
                scores = self._bm25.get_scores(list(query))
                top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:cand_k]
                bm25_results = [self._bm25_corpus[i] for i in top_idx if scores[i] > 0]

        # 3) RRF 融合候选
        def key_of(item: dict) -> tuple[str, int]:
            return (item["doc_id"], item["chunk_index"])

        detail: dict[tuple[str, int], dict] = {}
        vec_score_map: dict[tuple[str, int], float] = {}
        vec_keys: list[tuple[str, int]] = []   # 向量检索的独立排名
        bm25_keys: list[tuple[str, int]] = []  # BM25 的独立排名
        for r in vec_results:
            k = key_of(r)
            detail[k] = r
            vec_score_map[k] = r.get("score", 0.0)
            vec_keys.append(k)
        for r in bm25_results:
            k = key_of(r)
            bm25_keys.append(k)
            if k not in detail:
                detail[k] = r

        # RRF 必须融合「两路各自的排名」：score(d)=Σ 1/(k+rank_i(d))。
        # 之前误传 [all_keys]（vec 在前 + bm25 独有追加的拼接），等价于按拼接顺序排，
        # BM25 对共同文档的排名信息完全丢失——混合检索名不副实。此处修正为两路独立排名求和。
        fused = self._rrf([vec_keys, bm25_keys])
        cand_keys = sorted(fused, key=fused.get, reverse=True)[:cand_k]

        # === 关卡 2：rerank 精排（出口把关）===
        if self.settings.rerank_enabled and cand_keys:
            reranker = self._get_reranker()
            pairs = [(query, detail[k]["text"]) for k in cand_keys]
            rr_scores = reranker.predict(pairs, batch_size=32, show_progress_bar=False)
            # bge-reranker-base（sentence-transformers 集成）已输出 sigmoid 后的 0-1 概率，
            # 不要再套一次 sigmoid——否则会把负样本(0.0)抬到 0.5，分数失真。
            # 实测：相关对 0.999、无关对 0.0、弱相关 0.885。
            import numpy as np

            rr_norm = np.asarray(rr_scores, dtype=float)
            ranked = sorted(
                zip(cand_keys, rr_norm), key=lambda x: x[1], reverse=True
            )[:top_k]

            hits: list[RetrievalHit] = []
            for k, rr in ranked:
                d = detail[k]
                if rr < self.settings.rerank_threshold:
                    continue
                hits.append(
                    RetrievalHit(
                        text=d["text"],
                        score=float(rr),           # 排序依据改为 rerank 分
                        vector_score=vec_score_map.get(k, 0.0),
                        rerank_score=float(rr),
                        doc_id=d["doc_id"], source=d["source"], title=d["title"],
                        char_start=d.get("char_start", 0), char_end=d.get("char_end", 0),
                        chunk_index=d["chunk_index"], metadata=d.get("metadata", {}),
                    )
                )
            log.info("retriever.rerank", candidates=len(cand_keys), hits=len(hits),
                     top_rr=round(float(rr_norm.max()), 3) if len(rr_norm) else 0)
            return hits

        # 无 reranker：用 RRF + 向量余弦阈值（兜底）
        hits = []
        for k in cand_keys[:top_k]:
            d = detail[k]
            v_score = vec_score_map.get(k, 0.0)
            if v_score >= self.settings.min_relevance_score:
                hits.append(
                    RetrievalHit(
                        text=d["text"], score=fused[k], vector_score=v_score,
                        doc_id=d["doc_id"], source=d["source"], title=d["title"],
                        char_start=d.get("char_start", 0), char_end=d.get("char_end", 0),
                        chunk_index=d["chunk_index"], metadata=d.get("metadata", {}),
                    )
                )
        log.info("retriever.retrieve", query=query[:20], vec=len(vec_results),
                 bm25=len(bm25_results), hits=len(hits))
        return hits

    def has_evidence(self, hits: list[RetrievalHit]) -> bool:
        return len(hits) > 0

    def build_context(self, hits: list[RetrievalHit]) -> str:
        parts = []
        for i, h in enumerate(hits, start=1):
            parts.append(f"【证据{i}】{h.citation()}\n{h.text}")
        return "\n\n".join(parts)
