"""评测用 LLM 客户端：OpenAI 兼容协议（DeepSeek / 通义 / Kimi / OpenAI 官方通用）。

设计要点（面试可讲）：
- 评测 judge 与编排 LLM 解耦：编排阶段一是 fake，judge 单独用真模型，互不污染。
- 单一入口 chat_json()：强制 JSON mode（response_format=json_object），把"模型输出解析"
  收敛到一处，带重试 + 超时 + 容错解析，避免每个 judge 各写一遍脏逻辑。
- 可注入 http_client：测试用 httpx.MockTransport 走假端点验证链路，无需真 key/网络。

诚实边界：
- 无 key / 未开启时 build_client 返回 None，上层自动降级到启发式 judge，不崩溃。
"""
from __future__ import annotations

import json
import re
from typing import Any

from openai import OpenAI

from src.config.settings import Settings, get_settings
from src.observability.logging import get_logger

log = get_logger(__name__)


def build_client(
    settings: Settings | None = None,
    *,
    http_client: Any | None = None,
) -> OpenAI | None:
    """构造 OpenAI 兼容客户端。未配置 true judge 时返回 None（上层降级）。

    http_client 仅供测试注入（如 httpx.Client(transport=MockTransport(...))）。
    """
    s = settings or get_settings()
    if not s.judge_configured:
        return None
    kwargs: dict[str, Any] = {
        "api_key": s.judge_api_key,
        "timeout": s.judge_timeout_seconds,
        "max_retries": 0,  # 自己在 chat_json 里控制重试策略（含退避），避免双层重试
    }
    if s.judge_base_url.strip():
        kwargs["base_url"] = s.judge_base_url.strip()
    if http_client is not None:
        kwargs["http_client"] = http_client
    return OpenAI(**kwargs)


def _strip_code_fence(text: str) -> str:
    """容错：某些模型即使 JSON mode 也会包 ```json ... ```，剥掉围栏。"""
    text = text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text


def parse_json_loose(text: str) -> dict:
    """从模型文本中解析 JSON：先整体解析，失败则截取第一个 {...} 再解析。"""
    cleaned = _strip_code_fence(text)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # 退而求其次：截取首个花括号块
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    raise ValueError(f"无法从模型输出解析 JSON：{text[:200]!r}")


def chat_json(
    client: OpenAI,
    settings: Settings,
    messages: list[dict[str, str]],
    *,
    max_retries: int | None = None,
) -> tuple[dict, dict]:
    """调用 chat completions（JSON mode），返回 (解析后的 dict, 用量信息)。

    重试：网络/限流/解析失败都重试，指数退避。失败到最后抛 RuntimeError，
    由上层 judge 决定降级，不在这里吞异常。
    """
    retries = max_retries if max_retries is not None else settings.judge_max_retries
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = client.chat.completions.create(
                model=settings.judge_model,
                messages=messages,
                temperature=settings.judge_temperature,
                max_tokens=settings.judge_max_tokens,
                response_format={"type": "json_object"},
            )
            content = resp.choices[0].message.content or ""
            parsed = parse_json_loose(content)
            usage = {
                "model": getattr(resp, "model", settings.judge_model),
                "prompt_tokens": getattr(resp.usage, "prompt_tokens", None) if resp.usage else None,
                "completion_tokens": getattr(resp.usage, "completion_tokens", None) if resp.usage else None,
                "attempt": attempt + 1,
            }
            return parsed, usage
        except Exception as e:  # noqa: BLE001 - 评测工具，任何失败都重试后交给上层降级
            last_err = e
            if attempt < retries:
                import time

                time.sleep(0.5 * (2 ** attempt))
                log.warning("llm_client.retry", extra={"attempt": attempt + 1, "error": str(e)[:120]})
    raise RuntimeError(f"LLM 调用失败（重试 {retries} 次）：{last_err}")
