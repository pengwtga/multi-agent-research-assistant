"""数据源 Provider：抽象接口 + 东财实现 + Tushare 占位（可插拔）。

设计取舍（面试可讲）：
- 工具层只依赖 QuoteProvider 接口，不直接绑死某个厂商 —— 换数据源不改工具代码。
- 东财公开接口免费、字段全，但无 SLA：实测连续请求会空回复（HTTP 52 / RemoteDisconnected）。
  故内置超时 + 指数退避重试 + TTL 缓存 + 结构化错误码，把"外部不稳定"收敛在 provider 内。
- Tushare 做生产级占位：免费账号只有 daily 日线（120 积分），市值/PE(daily_basic 2000)、
  股东户数(stk_holdernumber 600~2000)、财务(fina_indicator 2000) 均需积分门槛，故默认不启用，
  配 token + 足够积分后可直接切，接口不变。

所有返回统一 dict：成功 {"error_code":"OK", ...}；失败 {"error_code":<枚举>, "message":...}。
错误码：INVALID_CODE / NOT_FOUND / UPSTREAM_TIMEOUT / RATE_LIMITED / TOOL_ERROR / NOT_AVAILABLE。
不构成投资建议。
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from typing import Callable

from src.observability.logging import get_logger

log = get_logger(__name__)

# 东财接口限流/抖动常量
_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
_EM_REFERER = "https://data.eastmoney.com/"
_TIMEOUT_SEC = 5
_MAX_ATTEMPTS = 3
_BACKOFF_BASE = 0.6  # 0.6s / 1.2s / 2.4s

# HTTP 抓取函数可注入，便于测试时喂桩数据（生产=真实 urllib）
HttpGet = Callable[[str], bytes]


def _default_http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": _UA, "Referer": _EM_REFERER})
    with urllib.request.urlopen(req, timeout=_TIMEOUT_SEC) as resp:
        return resp.read()


class _TTLCache:
    """极简 TTL 缓存：key -> (expire_ts, value)。规避东财限流，降低重复请求。"""

    def __init__(self) -> None:
        self._store: dict[str, tuple[float, object]] = {}

    def get(self, key: str):
        item = self._store.get(key)
        if not item:
            return None
        expire, value = item
        if time.time() < expire:
            return value
        self._store.pop(key, None)
        return None

    def set(self, key: str, value, ttl_sec: int) -> None:
        self._store[key] = (time.time() + ttl_sec, value)


class QuoteProvider(ABC):
    """行情/股东户数/财务的统一数据源接口。工具层只认这个接口。"""

    @abstractmethod
    def get_quote(self, code: str) -> dict: ...

    @abstractmethod
    def get_shareholder_count(self, code: str, date: str | None = None) -> dict: ...

    @abstractmethod
    def get_financials(self, code: str, period: str = "latest") -> dict: ...

    @property
    @abstractmethod
    def name(self) -> str: ...


class EastMoneyProvider(QuoteProvider):
    """东方财富公开接口实现（免费、字段全、无 SLA）。"""

    name = "eastmoney"

    def __init__(self, http_get: HttpGet | None = None) -> None:
        self._http = http_get or _default_http_get
        self._cache = _TTLCache()

    # ---- 通用请求：超时 + 指数退避 + 限流识别 ----
    def _fetch_json(self, url: str) -> tuple[dict | None, dict | None]:
        for attempt in range(_MAX_ATTEMPTS):
            try:
                raw = self._http(url)
                data = json.loads(raw.decode("utf-8"))
                return data, None
            except urllib.error.HTTPError as e:
                if e.code in (403, 429):
                    return None, {"error_code": "RATE_LIMITED", "message": f"上游限流 HTTP {e.code}"}
                last = f"HTTP {e.code}"
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
                last = str(e)
            if attempt < _MAX_ATTEMPTS - 1:
                time.sleep(_BACKOFF_BASE * (2**attempt))
        log.warning("provider.upstream_failed", url=url[:80], last=last)
        return None, {"error_code": "UPSTREAM_TIMEOUT", "message": f"上游不可用：{last}"}

    @staticmethod
    def _secid(code: str) -> str:
        # 沪市 6/9 开头 = 1.，其余（深市/创业板/北交所）= 0.
        return ("1." if code[0] in "69" else "0.") + code

    def get_quote(self, code: str) -> dict:
        cache_key = f"quote:{code}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return {**cached, "cache_hit": True}

        url = (
            "https://push2.eastmoney.com/api/qt/stock/get"
            f"?secid={self._secid(code)}&fields=f43,f57,f58,f116,f162,f170"
        )
        data, err = self._fetch_json(url)
        if err:
            return err
        d = (data or {}).get("data")
        if not d or not d.get("f58"):
            return {"error_code": "NOT_FOUND", "message": f"未找到代码 {code} 的行情"}
        result = {
            "error_code": "OK",
            "code": code,
            "name": d.get("f58"),
            "price": round(d.get("f43", 0) / 100, 2),       # 实测 f43=774 -> 7.74
            "change_pct": round(d.get("f170", 0) / 100, 2),  # 涨跌幅已×100
            "pe": round(d.get("f162", 0) / 100, 2) if d.get("f162") else None,
            "mkt_cap_yi": round(d.get("f116", 0) / 1e8, 2) if d.get("f116") else None,
            "source": "eastmoney/push2",
        }
        self._cache.set(cache_key, result, ttl_sec=300)  # 行情 5 分钟
        return result

    def get_shareholder_count(self, code: str, date: str | None = None) -> dict:
        # date 形如 YYYYMMDD 或 2026-11-30；None 取最新一期。
        cache_key = f"holder:{code}:{date or 'latest'}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return {**cached, "cache_hit": True}

        flt = urllib.parse.quote(f'(SECURITY_CODE="{code}")')
        params = {
            "reportName": "RPT_HOLDERNUMLATEST",
            "columns": "SECURITY_CODE,SECURITY_NAME_ABBR,END_DATE,HOLDER_NUM,HOLDER_NUM_CHANGE,HOLDER_NUM_RATIO,AVG_HOLD_NUM",
            "pageSize": "20",
            "filter": "PLACEHOLDER",  # 下面手工拼，避免 quote 后 & 等被二次编码
            "sortColumns": "END_DATE",
            "sortTypes": "-1",
        }
        url = (
            "https://datacenter-web.eastmoney.com/api/data/v1/get?"
            + "&".join(
                f"{k}={flt if k == 'filter' else urllib.parse.quote(str(v))}"
                for k, v in params.items()
            )
        )
        data, err = self._fetch_json(url)
        if err:
            return err
        rows = ((data or {}).get("result") or {}).get("data") or []
        if not rows:
            return {"error_code": "NOT_FOUND", "message": f"未找到代码 {code} 的股东户数"}
        # 若指定日期，取 END_DATE <= date 的最近一期（股东户数是季频，非日频）
        chosen = rows[0]
        if date:
            target = date.replace("-", "")
            eligible = [r for r in rows if str(r.get("END_DATE", ""))[:8] <= target]
            if eligible:
                chosen = eligible[0]
            else:
                return {
                    "error_code": "NOT_FOUND",
                    "message": f"{code} 在 {date} 之前无股东户数记录",
                }
        result = {
            "error_code": "OK",
            "code": code,
            "name": chosen.get("SECURITY_NAME_ABBR"),
            "end_date": str(chosen.get("END_DATE", ""))[:10],
            "holder_num": chosen.get("HOLDER_NUM"),
            "holder_num_change": chosen.get("HOLDER_NUM_CHANGE"),   # 变化户数（如 -2000 户）
            "holder_num_ratio": chosen.get("HOLDER_NUM_RATIO"),     # 变化百分比（如 -4.08%）
            "avg_hold_num": chosen.get("AVG_HOLD_NUM"),
            "note": "股东户数为不定期（多随定期报告）披露，返回 <= 指定日最近一期",
            "source": "eastmoney/RPT_HOLDERNUMLATEST",
        }
        self._cache.set(cache_key, result, ttl_sec=86400)  # 户数 24 小时
        return result

    def get_financials(self, code: str, period: str = "latest") -> dict:
        # 东财业绩报表 RPT_LICO_FN_CPD：营收/净利润等，按报告期。
        flt = urllib.parse.quote(f'(SECURITY_CODE="{code}")')
        url = (
            "https://datacenter-web.eastmoney.com/api/data/v1/get?"
            "reportName=RPT_LICO_FN_CPD&columns=ALL&pageSize=8"
            f"&filter={flt}&sortColumns=REPORTDATE&sortTypes=-1"
        )
        cache_key = f"fin:{code}:{period}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return {**cached, "cache_hit": True}
        data, err = self._fetch_json(url)
        if err:
            return err
        rows = ((data or {}).get("result") or {}).get("data") or []
        if not rows:
            return {"error_code": "NOT_FOUND", "message": f"未找到代码 {code} 的财务数据"}
        r = rows[0]
        result = {
            "error_code": "OK",
            "code": code,
            "name": r.get("SECURITY_NAME_ABBR"),
            "report_date": str(r.get("REPORTDATE", ""))[:10],
            "revenue": r.get("TOTAL_OPERATE_INCOME"),
            "net_profit": r.get("PARENT_NETPROFIT"),
            "gross_margin": r.get("XSMLL"),
            "eps": r.get("BASIC_EPS"),
            "revenue_yoy": r.get("YSTZ"),   # 营收同比%
            "profit_yoy": r.get("SJLTZ"),   # 净利同比%
            "unit_note": "收入/净利润单位为元，毛利率/同比为百分数",
            "source": "eastmoney/RPT_LICO_FN_CPD",
        }
        self._cache.set(cache_key, result, ttl_sec=86400)
        return result


class TushareProvider(QuoteProvider):
    """生产级占位：需 TUSHARE_TOKEN + 足够积分。未配置时显式 NOT_AVAILABLE，不造假。

    权限实测（2026-12）：daily 日线 120 积分(免费注册级)；daily_basic 市值/PE 2000；
    stk_holdernumber 股东户数 600~2000；fina_indicator 财务 2000。免费账号拿不到后三类。
    """

    name = "tushare"

    def __init__(self, token: str = "") -> None:
        self.token = token

    def _guard(self) -> dict | None:
        if not self.token:
            return {
                "error_code": "NOT_AVAILABLE",
                "message": "Tushare 未配置 token；且免费积分不足以取市值/PE/股东户数/财务",
            }
        return None

    def get_quote(self, code: str) -> dict:
        return self._guard() or {
            "error_code": "NOT_AVAILABLE",
            "message": "Tushare 实现预留：配 token + 2000 积分后接 daily_basic",
        }

    def get_shareholder_count(self, code: str, date: str | None = None) -> dict:
        return self._guard() or {
            "error_code": "NOT_AVAILABLE",
            "message": "Tushare 实现预留：配 token + 积分后接 stk_holdernumber",
        }

    def get_financials(self, code: str, period: str = "latest") -> dict:
        return self._guard() or {
            "error_code": "NOT_AVAILABLE",
            "message": "Tushare 实现预留：配 token + 2000 积分后接 fina_indicator",
        }


def get_provider(name: str = "eastmoney", **kwargs) -> QuoteProvider:
    """工厂：按配置名返回 provider。默认东财（免费可用）。"""
    if name == "tushare":
        return TushareProvider(**kwargs)
    return EastMoneyProvider(**kwargs)
