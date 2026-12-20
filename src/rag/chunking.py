"""文档切分层：长文本 -> 带元数据的 chunk。

生产化要点：
- 优先按段落边界切（语义完整），单段过长再按字符滑窗；overlap 保上下文。
- 每个 chunk 携带可溯源的元数据：doc_id / source / title / chunk_index / char_range。
  这些字段直接对应设计文档里"每条上下文带 doc_id/page/段落用于引用溯源"的要求。
- 切分器与数据源解耦：输入是 (text, metadata) 字典，PDF/JSONL/网页都能接。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    text: str
    doc_id: str
    source: str
    title: str
    chunk_index: int
    char_start: int
    char_end: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def citation(self) -> str:
        """生成人可读的引用串，供最终答案标注来源。"""
        loc = f"第{self.chunk_index + 1}段"
        if self.char_start:
            loc += f"(字符{self.char_start}-{self.char_end})"
        return f"[{self.title}｜{self.source}｜{loc}]"

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "doc_id": self.doc_id,
            "source": self.source,
            "title": self.title,
            "chunk_index": self.chunk_index,
            "char_start": self.char_start,
            "char_end": self.char_end,
            **{f"meta_{k}": v for k, v in self.metadata.items()},
        }


def _split_paragraphs(text: str) -> list[tuple[int, str]]:
    """按空行/换行切段，返回 (起始字符偏移, 段落文本)。"""
    paragraphs: list[tuple[int, str]] = []
    offset = 0
    for para in re.split(r"\n\s*\n|\n", text):
        stripped = para.strip()
        if stripped:
            idx = text.find(stripped, offset)
            paragraphs.append((idx if idx >= 0 else offset, stripped))
            offset = (idx if idx >= 0 else offset) + len(stripped)
    return paragraphs


def chunk_document(
    text: str,
    doc_id: str,
    source: str = "unknown",
    title: str = "",
    chunk_size: int = 500,
    overlap: int = 80,
    metadata: dict[str, Any] | None = None,
) -> list[Chunk]:
    """把单篇文档切成 chunks。

    策略：段落为单位累积，超过 chunk_size 则产出；单段超长时按字符滑窗强切。
    """
    metadata = metadata or {}
    chunks: list[Chunk] = []
    buffer = ""
    buf_start = 0

    def flush(buf: str, start: int) -> None:
        if buf.strip():
            chunks.append(
                Chunk(
                    text=buf.strip(),
                    doc_id=doc_id,
                    source=source,
                    title=title or doc_id,
                    chunk_index=len(chunks),
                    char_start=start,
                    char_end=start + len(buf),
                    metadata=metadata,
                )
            )

    for p_start, para in _split_paragraphs(text):
        # 单段就超过上限：先把 buffer 冲掉，再滑窗强切这段
        if len(para) > chunk_size:
            flush(buffer, buf_start)
            buffer = ""
            step = chunk_size - overlap
            for i in range(0, len(para), step):
                seg = para[i : i + chunk_size]
                flush(seg, p_start + i)
                if i + chunk_size >= len(para):
                    break
            continue

        # 正常段落：累积到 buffer
        candidate = buffer + ("\n" if buffer else "") + para
        if len(candidate) <= chunk_size:
            if not buffer:
                buf_start = p_start
            buffer = candidate
        else:
            flush(buffer, buf_start)
            # 保留尾部 overlap 作为下一段上下文
            tail = buffer[-overlap:] if overlap > 0 else ""
            buf_start = p_start - len(tail) if tail else p_start
            buffer = (tail + "\n" + para) if tail else para

    flush(buffer, buf_start)
    return chunks
