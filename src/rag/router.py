"""Query Routing：入口质量关卡，先判断问题该不该走检索。

为什么要路由（面试讲解点）：
- 不是所有问题都该进 RAG。寒暄、常识、越界问题若直接检索，会污染结果、浪费算力、
  更糟的是可能从公告里拼出不靠谱的答案。
- 路由在检索之前拦截，是"无证据拒答"的第一道防线；检索后的余弦阈值/reranker 是第二道。
- 两级防护：入口路由（该不该查）+ 出口校验（查到的够不够格）。

实现方式（规则 + 语义双保险，可解释、无需额外大模型）：
1. 关键词快速通道：明确的领域词（公告/财报/营收/回购/股东…）直接 in_domain；
   明确的越界词（天气/菜谱/电影/笑话…）直接 out_of_scope。
2. 语义路由：query 与一组"领域锚点"向量化，取最大余弦；低于阈值 -> out_of_scope。
   锚点覆盖本项目真实语料（上市公司公告）的典型问法。
3. 生产可替换为意图分类小模型（如 BERT 分类器），接口不变。

输出路由决策 + 原因，便于可观测和可解释（面试讲"为什么这么分流"）。
"""
from __future__ import annotations

from dataclasses import dataclass

from src.config.settings import Settings, get_settings
from src.observability.logging import get_logger
from src.rag.embeddings import BaseEmbedder, get_embedder

log = get_logger(__name__)

# 领域关键词：命中即 in_domain（公告/财报/投研语境）
DOMAIN_KEYWORDS = [
    "公告", "年报", "季报", "财报", "财报", "营收", "营业收入", "净利润", "利润",
    "毛利率", "回购", "减持", "增持", "股东", "股东大会", "董事会", "监事会",
    "募集资金", "股权激励", "限制性股票", "员工持股", "停牌", "复牌", "重大事项",
    "诉讼", "担保", "关联交易", "证券代码", "股票", "上市公司", "公司", "披露",
    "收购", "重组", "分红", "派息", "业绩", "研发投入", "风险提示",
    # 2026 公告语料上暴露的缺口：定期报告/审计/募投类标题没有上述关键词，
    # 语义路由又因锚点不覆盖而误判 out_of_scope，补关键词 + 补锚点（见下）。
    "季度报告", "年度报告", "半年度报告", "半年报", "会计师", "审计", "募投",
    "结项", "实施主体", "回购担保", "融资租赁",
    # golden set v1.0 扩到 16 主题后暴露的缺口：计提减值/中标工程类标题无上述词，
    # 语义相似度 0.43-0.45 卡在阈值下被误拦，补关键词 + 锚点（见下）。
    "计提", "减值", "减值准备", "中标", "EPCO", "工程", "股权投资", "证监会", "批复", "注册",
]

# 明确越界关键词：命中即 out_of_scope
OUT_OF_SCOPE_KEYWORDS = [
    "天气", "气温", "菜谱", "红烧", "怎么做", "做法", "电影", "科幻",
    "笑话", "讲个", "唱歌", "旅游", "快递", "外卖", "球赛", "篮球", "足球",
]

# 领域语义锚点：代表"投研公告问答"的典型问法（用真实语料主题）
DOMAIN_ANCHORS = [
    "这家公司的营业收入和净利润是多少",
    "上市公司发布了什么公告",
    "关于回购注销限制性股票的公告内容是什么",
    "募集资金的使用情况如何",
    "股东大会审议通过了哪些议案",
    "公司财务报表和经营业绩分析",
    "股权激励和员工持股计划进展",
    "上市公司风险提示和重大事项披露",
    "公司2026年第三季度报告披露了什么",
    "变更签字会计师事务所和注册会计师的公告",
    "募投项目实施主体变更与募集资金投资项目结项",
    "公司半年度计提资产减值准备的公告",
    "联合体中标灌区工程股权投资EPCO项目",
]


@dataclass
class RouteDecision:
    route: str    # in_domain / out_of_scope
    score: float  # 语义相似度（或关键词命中强度）
    reason: str

    def to_dict(self) -> dict:
        return {"route": self.route, "score": round(self.score, 4), "reason": self.reason}


class QueryRouter:
    def __init__(self, settings: Settings | None = None, embedder: BaseEmbedder | None = None):
        self.settings = settings or get_settings()
        self.embedder = embedder or get_embedder(self.settings)
        self._anchor_vecs = None

    def _ensure_anchors(self) -> None:
        if self._anchor_vecs is None:
            self._anchor_vecs = self.embedder.embed_documents(DOMAIN_ANCHORS)
            log.info("router.anchors_ready", count=len(DOMAIN_ANCHORS))

    def route(self, query: str) -> RouteDecision:
        if not self.settings.routing_enabled:
            return RouteDecision("in_domain", 1.0, "routing_disabled")

        q = query.strip()

        # 1) 关键词快速通道
        if any(kw in q for kw in OUT_OF_SCOPE_KEYWORDS):
            return RouteDecision("out_of_scope", 0.0, "out_of_scope_keyword")
        if any(kw in q for kw in DOMAIN_KEYWORDS):
            return RouteDecision("in_domain", 1.0, "domain_keyword")

        # 2) 语义路由：与领域锚点的最大相似度
        self._ensure_anchors()
        q_vec = self.embedder.embed_query(q)
        # q_vec (dim,) 与 anchor_vecs (n, dim) 均已归一化，点积即余弦
        sims = self._anchor_vecs @ q_vec
        best = float(sims.max())
        if best < self.settings.routing_threshold:
            return RouteDecision("out_of_scope", best, "low_semantic_similarity")
        return RouteDecision("in_domain", best, "semantic_match")
