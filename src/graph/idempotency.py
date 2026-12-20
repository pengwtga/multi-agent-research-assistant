"""阶段四：task_id 级幂等账本（防重复副作用）。

问题：图支持断点续跑 / 人工退回重做 / 客户端超时重试后，同一个逻辑任务可能被再次提交。
若 specialist 有副作用（调外部接口、发消息、写库），重复执行会重复扣费/写脏数据。

方案：每个逻辑任务一个幂等键，执行前 claim，成功才写 result，失败释放允许重试。
状态机（一行 = 一个幂等键）：

    (无记录) --claim--> running --complete--> done(缓存 result，再 claim 直接复用)
                           └--fail / 租约过期--> 可被重新 claim

幂等键 = thread_id : rework_round : task_id : role
- 同一会话同一轮里的同一子任务重复提交 → 命中 done 缓存，不再触发 specialist；
- 人工退回重做是「有意的新执行轮次」，rework_round 变化 → 新键，允许真正重新执行。

Postgres 实现要点：
- `INSERT ... ON CONFLICT DO NOTHING RETURNING` 原子抢占，防并发重复执行；
- 已存在且 running：若超过租约（默认 120s）视为执行方崩溃，带条件 UPDATE 重新抢占，
  防「进程崩在 running 状态」导致任务永久锁死；
- 表与 checkpoint 同 schema（默认 agent_runtime.agent_task_ledger）；
- 所有方法都是同步的，异步节点里通过 asyncio.to_thread 调用，避免阻塞事件循环。
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Literal

from psycopg.types.json import Jsonb

from src.config.settings import get_settings
from src.observability.logging import get_logger

log = get_logger(__name__)

ClaimStatus = Literal["acquired", "done", "running"]

_LEDGER_DDL = """
CREATE TABLE IF NOT EXISTS agent_task_ledger (
    idem_key   TEXT PRIMARY KEY,
    thread_id  TEXT NOT NULL DEFAULT '',
    task_id    TEXT NOT NULL DEFAULT '',
    role       TEXT NOT NULL DEFAULT '',
    status     TEXT NOT NULL CHECK (status IN ('running', 'done')),
    result     JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""


@dataclass(slots=True)
class ClaimResult:
    status: ClaimStatus
    result: dict | None = None


class MemoryLedger:
    """进程内账本：单测 / 无 Postgres 时降级（进程退出即丢，不属于持久幂等）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rows: dict[str, dict] = {}

    def claim(self, key: str, meta: dict | None = None) -> ClaimResult:
        with self._lock:
            row = self._rows.get(key)
            if row is None or row["status"] == "failed":
                self._rows[key] = {"status": "running", "result": None}
                return ClaimResult("acquired")
            if row["status"] == "done":
                return ClaimResult("done", row["result"])
            return ClaimResult("running")

    def complete(self, key: str, result: dict) -> None:
        with self._lock:
            self._rows[key] = {"status": "done", "result": result}

    def fail(self, key: str) -> None:
        with self._lock:
            if self._rows.get(key, {}).get("status") == "running":
                self._rows.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._rows.clear()


class PostgresLedger:
    """持久化幂等账本：跨进程/重启后仍能识别已完成的逻辑任务。"""

    def __init__(self, pool, lease_seconds: float | None = None) -> None:
        self.pool = pool
        self.lease_seconds = (
            get_settings().idempotency_lease_seconds
            if lease_seconds is None
            else lease_seconds
        )
        with self.pool.connection() as conn:
            conn.execute(_LEDGER_DDL)

    def claim(self, key: str, meta: dict | None = None) -> ClaimResult:
        meta = meta or {}
        with self.pool.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO agent_task_ledger (idem_key, thread_id, task_id, role, status)
                VALUES (%s, %s, %s, %s, 'running')
                ON CONFLICT (idem_key) DO NOTHING
                RETURNING idem_key
                """,
                (
                    key,
                    str(meta.get("thread_id", "")),
                    str(meta.get("task_id", "")),
                    str(meta.get("role", "")),
                ),
            ).fetchone()
            if row is not None:
                return ClaimResult("acquired")

            cur = conn.execute(
                """
                SELECT status, result,
                       EXTRACT(EPOCH FROM (now() - updated_at)) AS age_seconds
                FROM agent_task_ledger WHERE idem_key = %s
                """,
                (key,),
            ).fetchone()
            if cur is None:  # 极窄窗口：查与释放并发，按可执行处理
                return ClaimResult("acquired")
            if cur["status"] == "done":
                return ClaimResult("done", cur["result"])
            age = cur["age_seconds"]
            if age is not None and float(age) > self.lease_seconds:
                # 租约过期：条件 UPDATE 抢占，只有一个并发者能成功
                renewed = conn.execute(
                    """
                    UPDATE agent_task_ledger
                    SET updated_at = now()
                    WHERE idem_key = %s AND status = 'running'
                      AND updated_at < now() - make_interval(secs => %s)
                    RETURNING idem_key
                    """,
                    (key, self.lease_seconds),
                ).fetchone()
                if renewed is not None:
                    log.warning("idempotency.lease_expired_reclaimed", key=key)
                    return ClaimResult("acquired")
            return ClaimResult("running")

    def complete(self, key: str, result: dict) -> None:
        with self.pool.connection() as conn:
            conn.execute(
                """
                UPDATE agent_task_ledger
                SET status = 'done', result = %s, updated_at = now()
                WHERE idem_key = %s
                """,
                (Jsonb(result), key),
            )

    def fail(self, key: str) -> None:
        with self.pool.connection() as conn:
            conn.execute(
                "DELETE FROM agent_task_ledger WHERE idem_key = %s AND status = 'running'",
                (key,),
            )


_lock = threading.RLock()
_ledger = None
_memory_ledger: MemoryLedger | None = None


def _fallback_memory() -> MemoryLedger:
    global _memory_ledger
    with _lock:
        if _memory_ledger is None:
            _memory_ledger = MemoryLedger()
        return _memory_ledger


def get_ledger():
    """返回进程级单例幂等账本；Postgres 不可用时降级 MemoryLedger 并 warning。"""
    global _ledger
    settings = get_settings()
    if settings.idempotency_backend.lower() == "memory":
        return _fallback_memory()
    with _lock:
        if _ledger is not None:
            return _ledger
        try:
            from src.graph.checkpoint import get_pool

            ledger = PostgresLedger(get_pool())
            _ledger = ledger
            log.info("idempotency.postgres.ready")
            return _ledger
        except Exception as e:
            log.warning("idempotency.postgres.unavailable_fallback_memory", error=str(e))
            return _fallback_memory()


def reset_ledger() -> None:
    """清空缓存（测试用）。"""
    global _ledger, _memory_ledger
    with _lock:
        _ledger = None
        _memory_ledger = None
