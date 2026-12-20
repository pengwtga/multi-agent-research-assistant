"""通用工具：ID 生成、trace 上下文、超时与指数退避重试。

设计取舍：
- trace_id 用 contextvars 传播，天然适配 LangGraph 的节点调用链与异步上下文。
- 超时用 ThreadPoolExecutor + future.result(timeout) 实现；注意它无法强杀线程，
  但对受控节点函数足够，且跨平台。真要强杀需进程隔离，留到阶段四沙箱。
- 重试只对可恢复的瞬态异常生效，指数退避 + 抖动，避免惊群。
"""
from __future__ import annotations

import functools
import random
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextvars import ContextVar
from typing import Any, Callable, TypeVar

T = TypeVar("T")

# ===== trace 上下文 =====
current_trace_id: ContextVar[str | None] = ContextVar("current_trace_id", default=None)


def new_trace_id() -> str:
    return uuid.uuid4().hex[:16]


def new_task_id() -> str:
    return f"task-{uuid.uuid4().hex[:12]}"


def get_trace_id() -> str:
    """无上下文时生成一个临时 id，保证任何日志都带 trace_id。"""
    tid = current_trace_id.get()
    return tid if tid else new_trace_id()


class trace_context:
    """上下文管理器：在一段调用链内固定 trace_id。"""

    def __init__(self, trace_id: str | None = None):
        self.trace_id = trace_id or new_trace_id()
        self._token = None

    def __enter__(self) -> str:
        self._token = current_trace_id.set(self.trace_id)
        return self.trace_id

    def __exit__(self, *args: Any) -> None:
        current_trace_id.reset(self._token)


class NodeTimeoutError(TimeoutError):
    """节点执行超时，属于可降级的瞬态错误。"""


def with_timeout(seconds: int):
    """为同步函数套一层软超时。超时抛 NodeTimeoutError，由上层决定降级。"""

    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(fn, *args, **kwargs)
                try:
                    return future.result(timeout=seconds)
                except FutureTimeout as exc:
                    raise NodeTimeoutError(
                        f"{fn.__name__} 超过 {seconds}s 未返回"
                    ) from exc

        return wrapper

    return decorator


def retry_with_backoff(
    attempts: int = 3,
    base_delay: float = 0.2,
    max_delay: float = 2.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
):
    """指数退避重试：delay = min(base_delay * 2**n, max_delay) + 抖动。

    仅捕获指定异常；每次重试前休眠。用于节点调用的瞬态故障恢复。
    """

    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            last_exc: BaseException | None = None
            for attempt in range(attempts):
                try:
                    return fn(*args, **kwargs)
                except exceptions as exc:  # noqa: BLE001 - 由 exception 白名单控制
                    last_exc = exc
                    if attempt == attempts - 1:
                        break
                    delay = min(base_delay * (2**attempt), max_delay)
                    delay += random.uniform(0, delay * 0.1)
                    time.sleep(delay)
            raise last_exc  # type: ignore[misc]

        return wrapper

    return decorator
