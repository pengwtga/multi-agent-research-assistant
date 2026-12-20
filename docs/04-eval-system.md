# 评测体系说明：golden set · dev/test · 检索与生成指标

> 2026-12-20 · 对应代码 `eval/`，结果快照见 `eval/golden_eval_report_{dev,test}.json`、`eval/finqa_eval_report.json`、`eval/tool_eval_report.json`
>
> 一句话：本项目的评测是一份 **69 条、四类分层** 的 golden set，按 **dev / test（70/30）** 固定划分，**检索、路由、生成三个环节分开测**；数值题内部再分 **lookup（查找）** 和 **calc（计算）** 两种题型。

---

## 1. 评测要回答的三个问题

| 问题 | 对应环节 | 用哪类 case 测 |
|---|---|---|
| 找得到吗？ | 检索（recall / 精排 / 引用） | relevance、numeric 的 evidence、robustness |
| 该拒答吗？ | 路由与无证据拒答 | reject |
| 答得对吗、有据吗？ | 生成（基于证据作答 + LLM 判分） | numeric（lookup / calc） |

这三件事分开统计、不混算——一个总分会把「检索没找到」和「找到了但模型算错」搅在一起，失去诊断价值。

---

## 2. 评测资产地图

| 文件 | 职责 |
|---|---|
| `eval/build_golden_set.py` | 生成 golden set：分层抽样 + 真实提问 + 数值题，固定种子 `20261220`，写入语料指纹，执行 dev/test 分层划分 |
| `eval/golden_set.json` | 独立评测集（v1.0.0，69 条），含 `meta`（版本/种子/语料指纹/分类说明）+ `cases` |
| `eval/evaluate.py` | 主评测脚本：读 golden set → 校验指纹 → 按 `--split` 过滤 → 分类统计 → 写 `golden_eval_report_{split}.json` |
| `eval/judge.py` | 生成层判分：`LLMJudge` 真判两维（faithfulness / correctness）、`AnswerGenerator` 基于证据真生成、`HeuristicJudge` 降级对照 |
| `eval/llm_client.py` | OpenAI 兼容客户端：JSON mode + 容错解析 + 重试，供 judge / generator 共用 |
| `eval/eval_finqa.py` | 公开集 FinQA（英文财报 text+table 数值推理）通用性评测，与自建集不混算 |
| `eval/evaluate_tools.py` + `eval/golden_toolset.json` | 阶段三 MCP 工具评测（21 条真实 query，意图/实体/工具路径） |
| `eval/golden_eval_report_{dev,test}.json` | 分 split 的正式报告（指标 + 逐 case 明细） |

**语料指纹**：`meta.corpus_fingerprint` = 语料 `doc_id` 集合的 sha256 前 16 位（当前 `1ec11fe608a6b42a`）。评测前比对，语料变了会告警、要求重新生成并重标——避免「拿旧答案评新语料」。golden set 是**绑定语料**的，换语料必须重做。

---

## 3. golden set：四类 case（69 条）

| category | 条数 | 来源 | 测什么 | 关键指标 |
|---|---|---|---|---|
| `relevance` | 29 | 公告标题派生（去套话、拼公司名），按 16 个主题分层、跨公司抽样 | 检索能否把目标公告排进前列 | recall@5、MRR、citation_hit_rate |
| `reject` | 6 | 人工构造越界提问（天气/写诗/编程/量子等） | 入口路由拦截 + 无证据拒答 | rejection_accuracy、reject_route_accuracy |
| `robustness` | 22 | 互动易真实投资者提问（**不加公司名**，保留省略主体的原始形态） | 实体锚定、覆盖率；不强制唯一 gold doc | robust_route_indomain_rate、robust_has_hit_rate、robust_top1_same_company_rate、可回答子集 recall |
| `numeric` | 12 | 3 家真实年报 PDF（银信科技/汉威科技/大禹节水），pdfplumber 还原「主要会计数据」表自动出题 | 数值查找与数值推理（检索 + 生成两端都测） | numeric_evidence_hit_rate、faithfulness、correctness |

**为什么分开统计**：relevance 的 query 由标题派生，干净、实体完整，偏简单；robustness 是真实口语 query，实体常省略、还可能超出语料范围。两者混算会让简单题掩盖真实分布，所以 robustness 单独报，且不做「只挑命中样本」的事后过滤（那是幸存者偏差，会虚高到 100%）。

---

## 4. dev / test 划分

### 4.1 怎么分

`assign_splits()` 在**每个 category 内**用固定种子打乱后按 **70% dev / 30% test** 切分；`numeric` 额外**按 qtype（lookup / calc）再分层**。

| category | 总数 | dev | test | 说明 |
|---|---|---|---|---|
| relevance | 29 | 20 | 9 | 按 category 分层 |
| reject | 6 | 4 | 2 | 按 category 分层 |
| robustness | 22 | 15 | 7 | 按 category 分层 |
| numeric | 12 | 8 | 4 | 再按 qtype：lookup 4+2、calc 4+2 |
| **合计** | **69** | **47** | **22** | |

### 4.2 区别在用法规矩，不在数据

- **dev（开发集）**：拿来反复试错——调 rerank 阈值、补路由关键词、试 prompt。可以反复看、反复改。
- **test（测试集）**：只在出最终报告时用**一次**，当作「没见过的新题」。不允许拿它调参。

代码里 `evaluate.py` 默认 `--split test`，注释写明「正式报告只看 test，dev 只用于调参」。RAG 没有可训练参数，所以这里没有 train 集；类比机器学习的话，dev ≈ 验证集，test ≈ 测试集。

> **纪律**：不能在同一个集上又调又报，否则会不自觉地针对这些题优化 → 过拟合、指标虚高，面试一追问就穿帮。

### 4.3 踩过的坑（面试可讲的真实案例）

初版 `assign_splits()` 只按 category 分层，随机种子恰好把 **6 道 calc 全分到 dev**，test 只剩 lookup，`correctness` 虚高到 **1.0**。改为 numeric 内部按 qtype 再分层后：test = 2 lookup + 2 calc、dev = 4+4，重跑 test correctness 回落到真实的 **0.75**。这说明「分层」不只是形式——要按**难度维度**（题型）分，光按大类分不够。

---

## 5. 评测到底测检索还是生成？

**两者都测，但按 case 类型分工，流水线位置不同。**

```
query
  │
  ▼
HybridRetriever.retrieve(query)        ← 检索侧：relevance / reject / robustness 只走到这里
  │  hits（evidence texts）
  ├──────────────► 启发式/路由指标（recall@5、MRR、citation、拒答、实体锚定…）
  │
  ▼  （仅 numeric）
AnswerGenerator.generate(query, evidence_texts)   ← 生成答案（仅依据证据）
  │
  ▼
LLMJudge.judge(question, evidence, gold, predicted)  ← 判两维：faithfulness / correctness
```

### 5.1 检索侧指标（relevance / reject / robustness / numeric 的 evidence）

| 指标 | 定义 | 回答什么 |
|---|---|---|
| `recall_at_5` | 目标 doc 出现在 top5 检索结果的比例 | 找得到吗 |
| `mrr` | 目标 doc 首次出现名次的倒数均值 | 排得靠前吗 |
| `citation_hit_rate` | 返回的 hit 带 doc_id + source 且 `citation()` 非空的比例 | 可溯源吗 |
| `rejection_accuracy` | 越界 query 判「无证据」的比例 | 该拒答时拒了吗 |
| `reject_route_accuracy` | 越界 query 路由为 `out_of_scope` 的比例 | 路由拦对了吗 |
| `robust_route_indomain_rate` | 真实 query 路由为 `in_domain` 的比例 | 有没有误拦 |
| `robust_has_hit_rate` | 真实 query 有证据命中的比例 | 覆盖率 |
| `robust_top1_same_company_rate` | top1 命中的公司 == 提问公司 | 实体锚定 |
| `robust_answerable_recall` | **仅可回答子集**（人工标注 `answerable=true`）里 gold doc 被召回的比例 | 真 query 的检索准确率（不把覆盖不到的题算成检索失败） |
| `numeric_evidence_hit_rate` | 期望 doc 出现在 numeric 题检索结果中 | 数值题的证据是否到齐 |

### 5.2 生成侧指标（仅 numeric）

| 指标 | 定义 | 判分者 |
|---|---|---|
| `numeric_faithfulness` | 答案里的每个事实断言能否被检索证据支撑（0–1，幻觉检测，RAGAS 口径） | `LLMJudge` |
| `numeric_correctness` | 答案是否在语义/数值上匹配 gold（0–1，数值等价容错：千分位/单位/小数精度） | `LLMJudge` |

**两维必须分开看**：faithfulness 高只说明「模型没瞎编、证据不足会拒答」；correctness 高才说明「答对了」。
本项目实例：test 集 faithfulness=1.0 但 correctness=0.75——银信科技净利同比题，2024 基数不在检索证据里，模型**诚实拒答**（corr=0、faith=1）。如果合成单一分数，这种「诚实但没答对」的情况就看不出来。

**关键前提：必须真生成答案**。早期 `predicted_answer = gold` 占位，等于拿 gold 判 gold，correctness 恒为 1、毫无意义。现在必须走 `AnswerGenerator` 仅依据证据生成，再交 judge 判分。

**降级行为**：无 key 时 `get_judge()` 返回 `HeuristicJudge`，generator 返回 None，`numeric_correctness = null`、`judge_degraded = true`——明确标注降级，绝不把启发式分数冒充真评测。

---

## 6. numeric 的两种题型：lookup vs calc

`qtype` 字段来自 `data/numeric_cases.jsonl`（由 `scripts/build_numeric_cases.py` 从年报表格自动生成），每条带 `gold_answer`、`gold_values`、`expect_doc_id`、`evidence_page`、`evidence_source`、`note`。

| | lookup（查找题） | calc（计算题） |
|---|---|---|
| 答案在哪 | 表格里某一格，直接读出 | 不在任何单一格，需跨格/跨列推理 |
| 例 | 「银信科技2025年的营业收入是多少？」 | 「银信科技2025年归母净利润相比2024年同比变化了多少？」 |
| gold | `1,862,628,313.83` | `151.57%`（需找到同比增减列，或取 2025/2024 两值计算） |
| 考验 | 定位 + 精确抄数 | 表格列定位 + 数值推理（多跳） |
| test 表现 | 2/2 全对 | 1/2 对（银信同比因缺 2024 基数拒答） |

**为什么要区分并分层**：

1. 难度差一档，calc 才是真正的数值推理；只用 lookup 会把评测做成「读数题」，测不到推理能力。
2. 所以 split 要在 numeric 内按 qtype 分层，保证 dev/test 两边都有 lookup 和 calc（即 4.3 的坑）。
3. 暴露语料缺口：语料是 pypdf 抽的纯文本，表格被拍平——lookup 的数值还能在召回文本里找到，calc 的同比值（如 151.57%）不在纯文本里，需模型自己算或由结构化工具（阶段三）提供基数。这正是 dev correctness 只有 0.25 的主因，也是「RAG + 工具分工」的数据层证据。

---

## 7. 当前正式结果（2026-12-20 快照，DeepSeek `deepseek-chat` judge）

### 7.1 自建集 test（22 条，正式报告口径）

| 模块 | 指标 | 数值 |
|---|---|---|
| relevance（9） | recall@5 / MRR / citation_hit_rate | 1.0 / 0.8333 / 1.0 |
| reject（2） | rejection_accuracy / reject_route_accuracy | 1.0 / 1.0 |
| robustness（7） | route_in_domain / has_hit / top1_same_company | 0.8571 / 0.5714 / 0.1429 |
| robustness（7） | 可回答子集 | 0/7（2 条可回答题都分在 dev） |
| numeric（4：2 lookup + 2 calc） | evidence_hit / faithfulness / correctness | 1.0 / 1.0 / **0.75** |
| numeric | 生成成功 / judge_degraded | 4/4 / False |

### 7.2 自建集 dev（47 条，仅调参/诊断，不作正式成绩）

| 模块 | 指标 | 数值 |
|---|---|---|
| relevance（20） | recall@5 / MRR | 0.95 / 0.725 |
| numeric（8：4 lookup + 4 calc） | evidence_hit / faithfulness / correctness | 0.75 / 1.0 / **0.25** |
| numeric | 生成成功 | 8/8 |
| robustness | 可回答子集 recall | 0.5（2 条可回答题） |

### 7.3 公开集 FinQA（50 条，方法通用性，与自建集不混算）

| 指标 | 启发式（无 key） | 真 LLM（DeepSeek） |
|---|---|---|
| 证据覆盖率 | 1.0 | 1.0 |
| 答案正确率 | 0.08（字面命中） | **0.679** |
| faithfulness | — | 1.0 |

启发式只有 0.08（48/50 需一步运算：subtract 23 / divide 16 / add 6），是启发式方法的能力上限，不是数据集难度——真 LLM 评出 0.679，直接证明「数值推理必须真 LLM 判分」。

### 7.4 MCP 工具评测（21 条真实 query，阶段三，独立口径）

意图准确率 0.9524、主观题准确率 0.8571、实体解析 1.0、工具路径覆盖 1.0、真实调用抽样 1.0。

### 7.5 结果怎么读

- **test 是干净成绩**（未参与调参）：数值推理 correctness 0.75，检索 recall@5 1.0。
- **dev 0.25 不代表真实水平**，是调参集，暴露的是「calc 题所需 2024 基数/合并口径不在检索证据里」——语料覆盖问题。
- **robustness test 的 0.14 偏低**：7 条全是语料覆盖不到的真实提问（股价、股东户数、业务进展），且 2 条可回答题恰好都分到 dev；样本小导致波动大，是诚实边界而非算法失效。
- **样本量小**（69 条、test 22 条）：正确理解是「证明管线正确、评测纪律到位、可迭代」，不是「全量语料上的检索上限」。

---

## 8. 复现命令

```bash
cd multi-agent-research-assistant
# 1) 生成/刷新 golden set（固定种子，带语料指纹 + 分层 split）
.venv/bin/python eval/build_golden_set.py

# 2) 正式报告（默认 test）
.venv/bin/python eval/evaluate.py --split test
# 调参/诊断看 dev；all=全集诊断
.venv/bin/python eval/evaluate.py --split dev

# 3) 公开集通用性（50 条）
.venv/bin/python eval/eval_finqa.py --n 50

# 4) MCP 工具评测
.venv/bin/python eval/evaluate_tools.py

# 5) 测试
uv run pytest
```

> 说明：`evaluate.py` 会先调用 `build_golden_set.py` 刷新 golden set 再评测。`.env` 配好 `JUDGE_ENABLED=true` + `JUDGE_API_KEY` 走真 LLM judge；未配则自动降级为启发式并在报告里标 `judge_degraded=true`。

---

## 9. 面试口径与诚实边界

**常见追问 → 回答要点**

- **dev 和 test 区别？** 同一 golden set 分层切 70/30；dev 调参、test 只报告一次；区别是纪律不是数据；踩坑案例：calc 全落 dev 导致 correctness 虚高 1.0。
- **评测测检索还是生成？** 都测。relevance/reject/robustness 测检索与路由；numeric 测检索（evidence hit）+ 生成（faithfulness/correctness 双维）。
- **lookup 和 calc？** 数值题两种题型：lookup 读表格某一格，calc 跨列/跨行推理（如同比）；难度不同，所以 split 要按 qtype 分层。
- **为什么 correctness 不是 1？** faithfulness 1.0 说明模型不编造、证据不足会拒答；correctness 0.75 说明 1 道 calc 因缺 2024 基数没答对——两维分开才有诊断价值。
- **样本是不是太小？** 是，69 条/300 篇语料，统计意义有限；定位是验证管线正确性与可迭代性，不宣称检索上限。
- **怎么保证不是自说自话？** 固定种子可复现、语料指纹防错配、真实互动易 query 不做幸存者过滤、公开 FinQA 做通用性对照、无 key 明示降级。

**不要过度宣称**：不把 test 的 recall@5=1.0 说成全量语料水平；不把启发式分数当真分；不把自建集和 FinQA 混成一个平均分。

---

## 10. 关联文档

- `docs/02-rag-mcp.md` §4.1–4.4：golden set 迭代全过程、评测工程化升级、真 LLM judge 接入与真实结果
- `docs/03-mcp-tools-plan.md`：阶段三 MCP 工具与工具评测方案
- `docs/多智能体投研助手-面试项目设计方案.md`：评测回归在整体方案中的位置

---

*本文档为求职面试项目实现说明，所有数据与分析不构成投资建议。*
