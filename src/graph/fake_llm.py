"""阶段一 Fake 模型：可复现、零 API key 的桩，用于把状态机跑通。

刻意设计成"输入决定输出"，让 happy path / 审核回边 / 重试上限三条路径都能
被测试稳定触发——这是选 Fake 而非真模型的核心理由：可复现性。
后续阶段二/三把这里替换成真实 LLM 调用，节点接口不变。
"""
from __future__ import annotations


def mock_intent(question: str) -> str:
    """意图识别桩。"""
    if "对比" in question or "比较" in question:
        return "comparison"
    if "风险" in question:
        return "risk"
    return "general"


def mock_plan(question: str) -> list[dict]:
    """规划桩：固定拆成三个子任务，对应三个 specialist。"""
    return [
        {"id": "t1", "role": "data", "query": f"取数：{question}"},
        {"id": "t2", "role": "research", "query": f"检索研报：{question}"},
        {"id": "t3", "role": "analysis", "query": f"分析：{question}"},
    ]


def mock_agent_result(role: str, query: str) -> str:
    """各 Agent 产出桩。"""
    prefix = {"data": "【数据】", "research": "【研报】", "analysis": "【分析】"}[role]
    return f"{prefix}已完成：{query}"


def mock_review(draft: str, question: str) -> tuple[str, str]:
    """审核桩：用问题里的关键词触发不同路径，便于测试。
    - 含「强制重做」→ 永远 fail（触发重试上限）
    - 含「一次重做」→ 第一次 fail，之后 pass（触发回边后成功）
    - 其余 → pass（happy path）
    """
    if "强制重做" in question:
        return "fail", "质量不达标：强制失败以测试重试上限"
    if "一次重做" in question:
        # 依据草稿里是否已包含修订标记判定
        if "【修订】" in draft:
            return "pass", "修订后通过"
        return "fail", "需要补充修订"
    return "pass", "审核通过"
