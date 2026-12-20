"""阶段三意图分流：在入口路由基础上，把 in_domain 问题再分成走哪条执行路径。

为什么独立成模块（面试可讲）：
- 阶段二的 QueryRouter 只做二分类（in_domain / out_of_scope），retriever 依赖它，不能改签名。
- 阶段三需要更细的意图（rag / tool_structured / tool_event / mixed + subjective 标记），
  独立一个分流器，职责单一，可单测，不改变已有检索链路。
- 规则实现、可解释、无需 LLM；生产可换意图分类小模型，接口不变。

intent 取值：
- rag           : 纯公告问答，走 RAG
- tool_structured: 股价/股东户数/财务等结构化数据，走 MCP 工具
- tool_event    : 事件进展（定增/诉讼/合作），走 MCP 公告检索工具
- mixed         : 需工具 + 公告混合
subjective=True 时回答需克制（工具只给客观事实，主观判断不硬答）。
"""
from __future__ import annotations

from dataclasses import dataclass

# 结构化数据意图词（A 层工具）
STRUCTURED_KEYWORDS = [
    "股东户数", "股东人数", "股东数", "股价", "市值", "市盈率", "市净率",
    "收盘价", "涨跌幅", "营收", "营业收入", "业务收入", "净利润", "净资产", "毛利率",
    "每股收益", "财务费用", "净现金流", "业绩", "同比",
]
# 强结构化信号：命中这些时即使句子里有事件词也优先结构化（避免背景从句带偏）
# 例："市值大幅缩水怎么看（提到离婚诉讼）" 主问题是市值，不是查诉讼进展。
STRONG_STRUCTURED = ["股东户数", "股东人数", "股价", "市值", "市盈率", "收盘价"]
# 事件/进展检索词（B 层工具）
EVENT_KEYWORDS = [
    "进展", "落地", "合作", "供货", "订单", "量产", "放量", "涉足",
    "定增", "向特定对象", "诉讼", "减资", "聘任", "中标", "业务",
    "注册批复", "申报", "审核", "撤销", "运营",
]
# 主观评价词（C 类，克制）
SUBJECTIVE_KEYWORDS = [
    "怎么看", "怎么了", "怎么样", "有戏", "风险多大", "爆雷", "是否涉足",
    "投资者信心", "寒心", "建议", "如何评价", "前景", "会不会", "该不该",
    "有没有可能", "推进安排", "是否有戏", "如何看待",
    # 注意：不加"是否"——"是否已经运营/是否存在合作"是问事实，不是主观评价
]


@dataclass
class IntentDecision:
    intent: str          # rag / tool_structured / tool_event / mixed
    subjective: bool
    reason: str
    matched: list[str]

    def to_dict(self) -> dict:
        return {
            "intent": self.intent,
            "subjective": self.subjective,
            "reason": self.reason,
            "matched": self.matched,
        }


def route_intent(question: str) -> IntentDecision:
    """基于关键词的确定式意图分流。纯函数、可解释、无需 LLM。"""
    q = question or ""
    s_hits = [k for k in STRUCTURED_KEYWORDS if k in q]
    e_hits = [k for k in EVENT_KEYWORDS if k in q]
    subj = [k for k in SUBJECTIVE_KEYWORDS if k in q]

    strong = [k for k in STRONG_STRUCTURED if k in q]
    if strong:
        # 强结构化信号优先：主问题是查数据，事件词多为背景从句，避免被带偏成 mixed
        intent, reason = "tool_structured", f"强结构化词优先：{strong[0]}"
    elif s_hits and e_hits:
        intent, reason = "mixed", "同时命中结构化数据词与事件词"
    elif s_hits:
        intent, reason = "tool_structured", "命中结构化数据词"
    elif e_hits:
        intent, reason = "tool_event", "命中事件/进展词"
    else:
        intent, reason = "rag", "无工具意图词，走公告检索"

    return IntentDecision(
        intent=intent,
        subjective=bool(subj),
        reason=reason + ("；含主观评价词" if subj else ""),
        matched=s_hits + e_hits + subj,
    )
