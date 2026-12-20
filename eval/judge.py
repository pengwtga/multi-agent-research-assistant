"""生成层评测 Judge（可插拔）：answer correctness / faithfulness。

设计动机（面试可讲）：
- 只评检索（recall/MRR）不够，面试官会问"答案对不对、引用真不真"。
- RAGAS 式核心两维：Faithfulness（答案是否被检索证据支撑）、Answer Correctness（答案是否匹配 gold）。
- Judge 抽象成接口，真 LLM 可插拔；无 key 时自动降级到启发式占位，链路不断。

三种实现：
- HeuristicJudge：数值/关键串重叠，可复现基线，无 key 时用，明确不是真语义判断。
- LLMJudge：走 eval/llm_client.chat_json（OpenAI 兼容协议），真模型对两维打 0-1 分 + 理由。
- AnswerGenerator：用真模型基于检索证据生成 predicted_answer，替代"predicted=gold"占位——
  否则 correctness 恒为 1，评测无意义。

诚实边界：
- HeuristicJudge 只是"gold 的关键串是否出现在证据里"的近似，不能当真 faithfulness 水平。
- LLMJudge 的分数是"LLM-as-judge"，是评判者视角，非客观真值；temperature=0 尽量稳定。
- 无 key 时 get_judge() 返回 HeuristicJudge，报告里 judge 字段会如实标注，不冒称真评测。
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from src.config.settings import Settings, get_settings
from src.observability.logging import get_logger
from eval.llm_client import build_client, chat_json

log = get_logger(__name__)


@dataclass
class JudgeResult:
    faithfulness: float   # 0-1：答案是否被证据支撑
    correctness: float    # 0-1：答案是否匹配 gold
    reason: str = ""
    raw: dict = field(default_factory=dict)   # 模型原始输出/用量，便于审计
    degraded: bool = False   # 是否走了降级（无 key / 调用失败）


class BaseJudge(ABC):
    """Judge 接口：给 question / evidence_texts / gold_answer / predicted_answer 打分。"""

    @abstractmethod
    def judge(
        self,
        question: str,
        evidence_texts: list[str],
        gold_answer: str,
        predicted_answer: str,
    ) -> JudgeResult:
        raise NotImplementedError

    @property
    def name(self) -> str:
        return self.__class__.__name__


class HeuristicJudge(BaseJudge):
    """启发式占位：数值/关键串重叠判 faithfulness 与 correctness。

    无 LLM 时的可复现基线。correctness 恒等于"预测是否命中 gold"，
    由于无生成模型时 predicted 用 gold 占位，故 correctness 在报告中不统计。
    """
    NAME = "heuristic-string-overlap"

    @property
    def name(self) -> str:
        return self.NAME

    @staticmethod
    def _normalize(s: str) -> str:
        return re.sub(r"[\s,\u00a0]", "", s or "")

    def judge(self, question, evidence_texts, gold_answer, predicted_answer) -> JudgeResult:
        gold = self._normalize(gold_answer)
        pred = self._normalize(predicted_answer)
        ev_concat = self._normalize(" ".join(evidence_texts))

        if gold and pred:
            correctness = 1.0 if (gold == pred or gold in pred or pred in gold) else 0.0
        else:
            correctness = 0.0

        faithfulness = 1.0 if gold and gold in ev_concat else 0.0
        reason = (
            f"gold={gold_answer!r} pred={predicted_answer!r} "
            f"gold_in_evidence={faithfulness == 1.0}"
        )
        return JudgeResult(faithfulness, correctness, reason, degraded=True)


# ---------- 真 LLM Judge 的 Prompt ----------

_JUDGE_SYSTEM = """你是一个严格的 RAG 评测裁判。你会拿到：问题、检索到的证据片段、标准答案(gold)、模型生成的答案(prediction)。
请从两个维度独立打分，分数为 0 到 1 之间的浮点数：

1) faithfulness（忠实度）：prediction 中的每个事实断言，是否都能由 evidence 支撑？
   - 只要 prediction 包含无法从 evidence 推出的数字/事实，就按 hallucination 扣分。
   - 完全由 evidence 支撑=1.0；部分支撑按比例；完全无依据=0.0。
   - 注意：只依据 evidence 判断，不要用你自己的知识补足，也不要拿 gold 来帮它。

2) correctness（正确性）：prediction 是否在语义/数值上匹配 gold？
   - 数值等价即算对：如 "1,862"、"1862"、"1862.0"、"18.62亿"(若 gold 同口径) 视为等价；
     允许四舍五入到 gold 的精度；单位/千分位/空格差异忽略。
   - 语义一致但措辞不同也算对。数值不符、方向相反、关键实体错则算错。
   - 完全匹配=1.0；部分匹配给中间值；完全不符=0.0。

只输出 JSON，不要解释性文字，格式严格为：
{"faithfulness": <0-1浮点>, "correctness": <0-1浮点>, "reason": "<简短理由，不超过80字>"}"""

_JUDGE_USER_TMPL = """问题：{question}

【证据 evidence】
{evidence}

【标准答案 gold】
{gold}

【模型答案 prediction】
{prediction}

请按系统要求对 faithfulness 和 correctness 打分，只输出 JSON。"""


class LLMJudge(BaseJudge):
    """真 LLM Judge：OpenAI 兼容协议，JSON mode 输出两维分数。

    client 可注入以便测试；不注入则按 settings 懒构造（无 key 时构造返回 None -> 降级）。
    """

    NAME = "llm-as-judge"

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Any | None = None,
    ):
        self.settings = settings or get_settings()
        self._client = client  # None 表示尚未初始化；False 表示确认不可用
        self._usage: list[dict] = []

    @property
    def name(self) -> str:
        return f"{self.NAME}:{self.settings.judge_model}"

    @property
    def available(self) -> bool:
        return self.settings.judge_configured

    def _get_client(self):
        if self._client is False:
            return None
        if self._client is None:
            self._client = build_client(self.settings)
            if self._client is None:
                self._client = False
        return self._client

    @property
    def usage(self) -> list[dict]:
        return self._usage

    @staticmethod
    def _clamp(x: Any) -> float:
        try:
            v = float(x)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, v))

    def judge(self, question, evidence_texts, gold_answer, predicted_answer) -> JudgeResult:
        client = self._get_client()
        if client is None:
            log.warning("judge.llm_unavailable — 降级为启发式")
            r = HeuristicJudge().judge(question, evidence_texts, gold_answer, predicted_answer)
            r.reason = "LLM judge 未配置/不可用；" + r.reason
            return r

        evidence = "\n---\n".join(evidence_texts) if evidence_texts else "（无证据）"
        messages = [
            {"role": "system", "content": _JUDGE_SYSTEM},
            {
                "role": "user",
                "content": _JUDGE_USER_TMPL.format(
                    question=question,
                    evidence=evidence[:8000],  # 防止超长证据撑爆上下文
                    gold=gold_answer,
                    prediction=predicted_answer if predicted_answer else "（模型未给出答案）",
                ),
            },
        ]
        try:
            obj, usage = chat_json(client, self.settings, messages)
            self._usage.append(usage)
            return JudgeResult(
                faithfulness=self._clamp(obj.get("faithfulness", 0.0)),
                correctness=self._clamp(obj.get("correctness", 0.0)),
                reason=str(obj.get("reason", ""))[:120],
                raw=obj,
            )
        except RuntimeError as e:
            log.warning("judge.llm_failed — 降级为启发式", extra={"error": str(e)[:120]})
            r = HeuristicJudge().judge(question, evidence_texts, gold_answer, predicted_answer)
            r.reason = f"LLM judge 调用失败({str(e)[:80]})；" + r.reason
            return r


# ---------- 答案生成器：替代 predicted=gold 占位 ----------

_GEN_SYSTEM = """你是一个严谨的金融问答助手。请仅根据提供的证据回答问题，不要编造证据里没有的信息。
- 回答要简洁，直接给出结论；数值要带单位。
- 若证据不足以回答，明确说"证据不足，无法回答"。
- 涉及计算（如同比增长）时，只使用证据里出现的数值，并写出关键算式。"""

_GEN_USER_TMPL = """问题：{question}

【证据 evidence】
{evidence}

请仅依据上述证据作答。"""


class AnswerGenerator:
    """用真模型基于检索证据生成答案，供 judge 评 correctness。

    无 key 时 returns None，上层据此跳过 correctness 统计（不伪造预测答案）。
    """

    NAME = "llm-answer-generator"

    def __init__(self, settings: Settings | None = None, *, client: Any | None = None):
        self.settings = settings or get_settings()
        self._client = client
        self._usage: list[dict] = []

    @property
    def name(self) -> str:
        return f"{self.NAME}:{self.settings.judge_model}"

    @property
    def available(self) -> bool:
        return self.settings.judge_configured

    def _get_client(self):
        if self._client is False:
            return None
        if self._client is None:
            self._client = build_client(self.settings)
            if self._client is None:
                self._client = False
        return self._client

    @property
    def usage(self) -> list[dict]:
        return self._usage

    def generate(self, question: str, evidence_texts: list[str]) -> str | None:
        client = self._get_client()
        if client is None:
            return None
        evidence = "\n---\n".join(evidence_texts) if evidence_texts else "（无证据）"
        messages = [
            {"role": "system", "content": _GEN_SYSTEM},
            {
                "role": "user",
                "content": _GEN_USER_TMPL.format(question=question, evidence=evidence[:8000]),
            },
        ]
        try:
            # 生成是自由文本，不用 JSON mode：这里直接走底层 create，避免 json_object 约束。
            resp = client.chat.completions.create(
                model=self.settings.judge_model,
                messages=messages,
                temperature=self.settings.judge_temperature,
                max_tokens=self.settings.judge_max_tokens,
            )
            content = (resp.choices[0].message.content or "").strip()
            self._usage.append({
                "model": getattr(resp, "model", self.settings.judge_model),
                "prompt_tokens": getattr(resp.usage, "prompt_tokens", None) if resp.usage else None,
                "completion_tokens": getattr(resp.usage, "completion_tokens", None) if resp.usage else None,
            })
            return content or None
        except Exception as e:  # noqa: BLE001
            log.warning("generator.llm_failed — 跳过生成", extra={"error": str(e)[:120]})
            return None


def get_judge(settings: Settings | None = None) -> BaseJudge:
    """工厂：有真 LLM 用 LLMJudge，否则启发式占位。"""
    s = settings or get_settings()
    if s.judge_configured:
        return LLMJudge(s)
    return HeuristicJudge()
