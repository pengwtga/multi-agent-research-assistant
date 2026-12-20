"""结构化日志：dev 用彩色控制台，prod 用 JSON；每条日志自动带 trace_id。

设计取舍：structlog 的 processor 链在配置时固定一次，节点内只用 get_logger(__name__)，
不重复配置。trace_id 从 contextvars 读取，与 retry.trace_context 打通，实现全链路关联。
"""
from __future__ import annotations

import logging
import sys

import structlog

from src.common.retry import get_trace_id


def _add_trace_id(logger, method_name, event_dict):
    event_dict["trace_id"] = get_trace_id()
    return event_dict


def configure_logging(log_level: str = "INFO", json_output: bool = False) -> None:
    """进程启动时调用一次。json_output=True 时输出 JSON（生产采集用）。"""
    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        _add_trace_id,
        structlog.processors.StackInfoRenderer(),
    ]

    if json_output:
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=False)

    structlog.configure(
        processors=shared_processors
        + [
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, log_level.upper(), logging.INFO))


def get_logger(name: str):
    return structlog.get_logger(name)
