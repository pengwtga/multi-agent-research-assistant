"""Embedding 层：统一的文本向量化接口，支持两种 provider。

设计取舍：
- local：sentence-transformers + bge-small-zh-v1.5，真实中文语义向量，
  离线可复现（模型落本地 models/）。query 按 bge 规范加检索指令，passage 不加。
- hash：基于字符 n-gram 的确定性哈希向量，无需 torch，用于 CI/无模型环境跑通链路。
  生产不会用，但保证「没有大模型也能验证管线正确性」——这是可测试性设计。

为什么抽象成接口：检索层、索引层只依赖 embed_query / embed_documents，
换模型（bge-small → bge-large → API）不用改上层，对应设计文档的模型升级场景。
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

from src.config.settings import Settings, get_settings
from src.observability.logging import get_logger

log = get_logger(__name__)

# bge 官方建议：检索场景下 query 加指令，passage 不加
BGE_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


class BaseEmbedder:
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        raise NotImplementedError

    @property
    def dim(self) -> int:
        raise NotImplementedError


class LocalBGEEmbedder(BaseEmbedder):
    """本地 bge-small-zh-v1.5，惰性加载（避免无模型环境下 import 即报错）。"""

    def __init__(self, settings: Settings):
        from sentence_transformers import SentenceTransformer

        model_path = settings.embedding_model
        # 优先用本地 models/ 目录（离线），否则回退到模型名（需网络）
        local_path = f"{settings.data_dir}/../models/bge-small-zh-v1.5"
        import os

        path = local_path if os.path.isdir(local_path) else model_path
        log.info("embedding.load_model", path=path, device=settings.embedding_device)
        self._model = SentenceTransformer(path, device=settings.embedding_device)
        # 兼容 sentence-transformers 3.x/6.x 的方法名变更
        dim_fn = getattr(self._model, "get_embedding_dimension", None) or getattr(
            self._model, "get_sentence_embedding_dimension", None
        )
        self._dim = dim_fn()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        # passage 不加指令
        vecs = self._model.encode(
            list(texts), batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        # query 加检索指令
        vec = self._model.encode(
            [BGE_QUERY_INSTRUCTION + text], normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vec[0], dtype=np.float32)

    @property
    def dim(self) -> int:
        return self._dim


class HashEmbedder(BaseEmbedder):
    """确定性哈希向量（字符 bigram 分桶），仅用于无 torch 环境跑通链路。"""

    def __init__(self, dim: int = 512):
        self._dim = dim

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        # 中文按字，英文按词，取 bigram
        tokens = re.findall(r"[\u4e00-\u9fff]|[a-zA-Z0-9]+", text.lower())
        grams = ["".join(tokens[i : i + 2]) for i in range(len(tokens) - 1)] or tokens
        for g in grams:
            h = int(hashlib.md5(g.encode("utf-8")).hexdigest(), 16)
            vec[h % self._dim] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._embed(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(text)

    @property
    def dim(self) -> int:
        return self._dim


def get_embedder(settings: Settings | None = None) -> BaseEmbedder:
    """工厂：按配置选择 embedder。"""
    settings = settings or get_settings()
    provider = settings.embedding_provider.lower()
    if provider == "local":
        return LocalBGEEmbedder(settings)
    if provider == "hash":
        return HashEmbedder(settings.embedding_dim)
    raise ValueError(f"unknown embedding_provider: {provider}")
