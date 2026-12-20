"""阶段四：持久化 checkpointer（PostgresSaver）与共享连接池。

- checkpointer 负责「图状态」持久化：thread_id → 最新 checkpoint + 待处理 interrupt。
  进程退出后，新建图/新建连接，用同一 thread_id 仍能 get_state 看到挂起点并 Command(resume=...) 续跑。
- 与阶段二 pgvector 复用同一个 Postgres 实例，但通过独立 schema（默认 agent_runtime）
  隔离 LangGraph 的 checkpoints / checkpoint_blobs / checkpoint_writes 等表，
  避免与业务表（document_chunks）混在一起。
- 后端由 CHECKPOINT_BACKEND 控制：postgres（默认）/ memory。
  Postgres 不可用时自动降级 MemorySaver 并打 warning——开发/单测环境不因数据库未启动而崩，
  但要在日志里明确「本次是内存态，重启即丢」。
"""
from __future__ import annotations

import asyncio
import atexit
import re
import threading
from collections.abc import AsyncIterator, Iterator
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple
from langgraph.checkpoint.memory import MemorySaver
from psycopg import conninfo as psycopg_conninfo

from src.config.settings import get_settings
from src.observability.logging import get_logger

log = get_logger(__name__)

_SCHEMA_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")

_lock = threading.RLock()
_saver = None
_async_saver = None
_pool = None
_memory_saver: MemorySaver | None = None


class ThreadedCheckpointer(BaseCheckpointSaver):
    """把同步 PostgresSaver 适配成异步接口。

    背景：PostgresSaver 是同步实现（aget_tuple 等抛 NotImplementedError），
    而 supervisor 图走 ainvoke（节点是 async）。与其维护两套连接池（sync pool +
    AsyncConnectionPool 且与事件循环绑定），不如用 asyncio.to_thread 把同步方法委托到
    线程池——psycopg 连接池本身线程安全，一套连接即可同时服务 sync/async 图。
    """

    def __init__(self, saver: BaseCheckpointSaver) -> None:
        super().__init__(serde=getattr(saver, "serde", None))
        self._saver = saver

    # ---- 同步接口直接委托 ----
    def get_tuple(self, config):  # type: ignore[override]
        return self._saver.get_tuple(config)

    def list(self, config, *, filter=None, before=None, limit=None):  # type: ignore[override]
        return self._saver.list(config, filter=filter, before=before, limit=limit)

    def put(self, config, checkpoint, metadata, new_versions):  # type: ignore[override]
        return self._saver.put(config, checkpoint, metadata, new_versions)

    def put_writes(self, config, writes, task_id, task_path=""):  # type: ignore[override]
        return self._saver.put_writes(config, writes, task_id, task_path)

    def delete_thread(self, thread_id):  # type: ignore[override]
        return self._saver.delete_thread(thread_id)

    # ---- 异步接口：线程池委托 ----
    async def aget_tuple(self, config):  # type: ignore[override]
        return await asyncio.to_thread(self._saver.get_tuple, config)

    async def aput(self, config, checkpoint, metadata, new_versions):  # type: ignore[override]
        return await asyncio.to_thread(
            self._saver.put, config, checkpoint, metadata, new_versions
        )

    async def aput_writes(self, config, writes, task_id, task_path=""):  # type: ignore[override]
        return await asyncio.to_thread(
            self._saver.put_writes, config, writes, task_id, task_path
        )

    async def alist(
        self, config, *, filter=None, before=None, limit=None
    ) -> AsyncIterator[CheckpointTuple]:  # type: ignore[override]
        items = await asyncio.to_thread(
            lambda: list(
                self._saver.list(config, filter=filter, before=before, limit=limit)
            )
        )
        for item in items:
            yield item

    async def adelete_thread(self, thread_id):  # type: ignore[override]
        return await asyncio.to_thread(self._saver.delete_thread, thread_id)


def _check_schema(schema: str) -> str:
    """schema 名会拼进 CREATE SCHEMA / search_path，必须白名单校验防注入。"""
    if not _SCHEMA_RE.match(schema or ""):
        raise ValueError(f"非法 checkpoint schema: {schema!r}（只允许字母/数字/下划线且非数字开头）")
    return schema


def _memory() -> MemorySaver:
    global _memory_saver
    if _memory_saver is None:
        _memory_saver = MemorySaver()
    return _memory_saver


def _ensure_schema(dsn: str, schema: str) -> None:
    import psycopg

    with psycopg.connect(dsn, autocommit=True, connect_timeout=3) as conn:
        conn.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')


def get_pool():
    """共享 psycopg 连接池，search_path 指向 checkpoint_schema（幂等账本表也建在这里）。

    连接参数与 LangGraph 官方 from_conn_string 对齐：autocommit=True、
    prepare_threshold=0（配合 pgbouncer/DDL 迁移）、dict_row。
    """
    global _pool
    with _lock:
        if _pool is not None:
            return _pool
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        settings = get_settings()
        schema = _check_schema(settings.checkpoint_schema)
        _ensure_schema(settings.pg_dsn, schema)
        conninfo = psycopg_conninfo.make_conninfo(
            settings.pg_dsn, options=f"-c search_path={schema}"
        )
        pool = ConnectionPool(
            conninfo=conninfo,
            min_size=1,
            max_size=settings.pg_pool_max_size,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            name="research-agent-pg",
            open=False,
        )
        try:
            pool.open(wait=True, timeout=settings.pg_connect_timeout_seconds)
        except Exception:
            pool.close()
            raise
        _pool = pool
        return _pool


def get_checkpointer():
    """返回进程级单例 checkpointer：PostgresSaver（默认）或 MemorySaver（降级）。

    注意：这里只负责创建；LangGraph 首次真正执行时才会读写 checkpoint。
    PostgresSaver.setup() 幂等建表/跑迁移，只在首次创建时调用一次。
    """
    global _saver
    settings = get_settings()
    if settings.checkpoint_backend.lower() == "memory":
        return _memory()

    with _lock:
        if _saver is not None:
            return _saver
        try:
            from langgraph.checkpoint.postgres import PostgresSaver

            pool = get_pool()
            saver = PostgresSaver(pool)
            saver.setup()
            _saver = saver
            log.info("checkpoint.postgres.ready", schema=settings.checkpoint_schema)
            return _saver
        except Exception as e:  # 数据库未启动/网络不通/权限不足 → 明确降级
            log.warning(
                "checkpoint.postgres.unavailable_fallback_memory",
                error=str(e),
                hint="检查 PG_HOST/PG_PORT 与容器是否启动；本次运行断点仅存内存",
            )
            return _memory()


def get_async_checkpointer():
    """供 ainvoke 使用的异步可用 checkpointer。

    - MemorySaver 同时支持 sync/async，直接返回；
    - PostgresSaver 返回 ThreadedCheckpointer 包装（异步方法走线程池）。
    """
    global _async_saver
    cp = get_checkpointer()
    if isinstance(cp, MemorySaver):
        return cp
    with _lock:
        if _async_saver is None or getattr(_async_saver, "_saver", None) is not cp:
            _async_saver = ThreadedCheckpointer(cp)
        return _async_saver


def close_pools() -> None:
    """关闭连接池并清空缓存（测试模拟进程退出 / 进程退出清理）。"""
    global _saver, _async_saver, _pool, _memory_saver
    with _lock:
        if _pool is not None:
            try:
                _pool.close()
            except Exception:  # pragma: no cover - 退出清理容错
                pass
        _pool = None
        _saver = None
        _async_saver = None
        _memory_saver = None


atexit.register(close_pools)
