# 阶段三方案：动态数据 MCP 工具（承接 21 条公告覆盖不了的真实 query）

> 目标：把 `data/real_queries_annotated.jsonl` 里 **21 条公告 RAG 覆盖不了的互动易真实提问**，
> 用"RAG + MCP 工具调用"的分工接住。核心原则是**克制**：能精确答的用结构化工具精确答，
> 事件进展类用检索工具辅助，主观评价类诚实拒答/给口径，绝不硬编数据糊弄。

---

## 1. 问题界定：21 条到底在问什么（先分类，别急着造工具）

逐条看这 21 条，它们**不是同一类问题**。按"工具可答性"分成三层，这是整个方案的地基：

| 层级 | 条数 | 真实提问举例 | 该用什么接 | 工具能否精确答 |
|---|---|---|---|---|
| **A. 结构化动态数据** | 4–6 | *ST宝馨/朗科"截止某日股东户数"（#4/#6/#18/#20）；银信市值、朗科股价+四季度业绩（#1/#19） | 行情/股东户数/财务 API | ✅ 能（数据部分） |
| **B. 事件/进展检索** | 12 | 定增进展(#11/#14)、诉讼进展(#12)、定向减资(#17)、智算子公司运营/华为云合作(#2/#3)、机器人/传感器/电子皮肤业务(#7/#8/#9/#16/#21) | 公告按公司+主题+时间检索 + 互动易历史回复 + 新闻 | ⚠️ 部分能（取决于数据源覆盖） |
| **C. 主观评价/预测** | 散布其中 | "市值缩水怎么看"(#1)、"股价跌、让投资者寒心"(#13)、"信用爆雷风险多大"(#15)、"定增还有戏没有"(#14)、"是否涉足加密货币"(#10) | 不应由数据工具硬答 | ❌ 工具只给客观事实，主观部分明确说明超出能力/转人工 |

**诚实结论（面试必须讲）**：严格意义上能用"行情/股东户数结构化 API"**精确回答的仅 4–6 条（约 19–28%）**。
剩下大头是 B 类——它们要的不是行情 API，而是**事件检索 + 互动易口径**这类更难的工具，且很多数据源当前拿不到。
如果只做 3 个行情工具就宣称"21 条都接住了"，那是自欺欺人。本方案按 A/B/C 分层，各自给出**能做与做不到**的边界。

---

## 2. 现状盘点

- `src/mcp_server/tools.py`：FastMCP 3 个工具（`get_stock_quote` / `get_financial_indicators` / `search_documents`），
  前两个是**写死的假数据**（`_MOCK_QUOTES` / `_MOCK_FINANCIALS`，还是 2021 年的虚构公司），只有 `search_documents` 复用真检索器。
- 主流程 `src/graph/builder.py`：**没有接任何工具节点**，拓扑是 `intent→plan→dispatch→aggregate→review`，
  `dispatch` 是 fake 编排。MCP 工具目前只是"定义了但没被 Agent 调用"。
- `src/rag/router.py`：二分类 `in_domain / out_of_scope`，**没有"该走工具"这一类**。
- 实体问题：`data/real_queries.jsonl` 里 `code` 字段为空，提问只用公司简称（银信科技、\*ST宝馨、汉威…），
  **缺公司名→股票代码的解析**——这正是之前 robustness 测出"省略实体 top1 锚定错公司"的同一类问题。

---

## 3. 数据源选型（已实测，含踩坑）

### 3.1 东方财富公开接口（本次实测）

实测可达，但**不稳定**：首次请求返回真实数据，连续请求后出现空回复（HTTP 52 / RemoteDisconnected）——典型的短时限流。
生产必须做**超时 + 指数退避重试 + 结果缓存(TTL) + 多源降级**。

**行情**（`push2.eastmoney.com/api/qt/stock/get`）——实测返回银信科技真实值：

| 字段 | 含义 | 换算 |
|---|---|---|
| `f43` | 最新价 | ÷100（实测 774 → 7.74 元） |
| `f57` / `f58` | 代码 / 名称 | 直接用 |
| `f116` | 总市值 | 单位元，÷1e8 得亿元（实测 34.4 亿） |
| `f162` | 市盈率 PE | ÷100 |
| `f170` | 涨跌幅 | ÷100 |

`secid` 需带市场前缀：沪市 `1.xxxxxx`，深市 `0.xxxxxx`（创业板 300xxx 也是 `0.`）。

**股东户数**（`datacenter-web.eastmoney.com/api/data/v1/get`，`reportName=RPT_HOLDERNUMLATEST`）——实测有真实数据：
- 字段：`SECURITY_CODE` / `SECURITY_NAME_ABBR` / `END_DATE` / `HOLDER_NUM` / `HOLDER_NUM_CHANGE` / `AVG_HOLD_NUM`
- `filter=(SECURITY_CODE="300231")`，按 `END_DATE` 倒序取最新一期。
- **注意**：#4/#6/#18/#20 问的是"截止某具体日"的历史户数，`RPT_HOLDERNUMLATEST` 只给最新一期；
  历史某日需 `reportName=RPT_HOLDERNUM_DET` 按日期过滤——**该接口字段名待实现时验证**，这是已知不确定项。

**财务指标**：东财 `RPT_LICO_FN_CPD`（业绩报表，字段多）或 `RPT_DMSK_FN_BALANCE`（资产负债，
取净资产）。字段映射实现时对照真实返回确认。

### 3.2 生产正规源：Tushare Pro（给 token 即切）

东财是免费但无 SLA 的爬接口，波动大。生产应换 **Tushare Pro**（`daily` / `daily_basic` / `holder_num` / `finanical_indicator`），
字段规范、有配额和文档。设计上把数据源抽象成 `QuoteProvider` 接口，东财做默认实现，Tushare 做可插拔实现，
**接口不变、只换 provider**——和 `.env.example` 预留 key 位对齐。

### 3.3 名称→代码解析（A/B 类都依赖）

提问只给公司简称。两级方案：
1. 本地映射表：从 `data/corpus.jsonl` 的 `meta.company` + 代码构建（语料里 56 家公司已有 code）；
2. 兜底：东财搜索接口 `searchapi.eastmoney.com/api/suggest/get` 按名称补全（含 \*ST、简称变更）。
   解析失败要显式返回 `AMBIGUOUS_ENTITY`，让上层澄清，而不是猜一个代码。

---

## 4. MCP 工具集设计（三层，每个都有 schema / 错误码 / 超时 / 缓存）

统一约定：所有工具返回 `{"error_code": ..., ...}`，错误码枚举
`OK / INVALID_CODE / NOT_FOUND / AMBIGUOUS_ENTITY / UPSTREAM_TIMEOUT / RATE_LIMITED / TOOL_ERROR`；
统一 3s 超时 + 2 次退避重试；成功结果按 `code+type` 缓存 5 分钟（行情）/ 24 小时（股东户数、财务）。

### A 层：结构化数据工具（精确答）

```python
@mcp.tool
def get_stock_quote(code: str) -> dict:        # 名称/现价/涨跌幅/PE/总市值
@mcp.tool
def get_shareholder_count(code: str, date: str | None = None) -> dict:  # date=None 取最新，否则取<=date 最近一期
@mcp.tool
def get_financial_indicators(code: str, period: str = "latest") -> dict:  # 营收/净利/净资产/毛利率
```

这 3 个替换现有假数据，接 `QuoteProvider`。**每个工具配 golden 用例**（如 300231 → 名称银信科技），CI 跑契约测试，防接口漂移。

### B 层：事件/进展检索工具（辅助答，带口径）

```python
@mcp.tool
def search_announcements(code: str, topic: str, start_date: str, end_date: str, top_k: int = 5) -> dict:
    # 复用 HybridRetriever，但强制按 company/code + 时间过滤；返回带日期的公告片段

@mcp.tool
def search_ir_replies(code: str, query: str, top_k: int = 5) -> dict:
    # 互动易历史回复检索（新数据源，当前拿不到则显式返回 NOT_AVAILABLE，不许造假）
```

B 层的关键是**按时间线组织事件**：定增/诉讼进展问的是"最新状态"，要返回时间序列而非单篇公告。
`search_ir_replies` 若无稳定数据源，宁可返回 `NOT_AVAILABLE` 让上层如实说"该问题需人工/互动易口径"，
也不编造——这是 C 类克制的一部分。

### C 层：主观类——不造工具，靠编排克制

"怎么看""有戏没有""爆雷风险多大"不设计工具。Agent 拿到 A/B 层的客观数据后，
回答模板固定为："**客观数据**：……；**说明**：涉及主观判断/预测，工具无法给出确定结论，建议以公司正式披露为准。"
评测里这类若给出确定性承诺，判为**过度承诺错误**扣分项。

---

## 5. Agent 侧接入（这是 LangGraph 编排，不是裸 function call）

### 5.1 路由扩展：从二分类到三分流

`src/rag/router.py` 增加第三类 `need_tool`，并细分：

- 关键词快速通道：`股东户数/股东人数/股价/市值/市盈率/营收/净利润/净资产` → `tool:structured`
- `进展/落地/合作/订单/定增/诉讼/减资/供货` → `tool:event` 或 `rag+tool`
- 主观词 `怎么看/有戏/风险多大/是否涉足` 命中时**不拦截**，但在 plan 阶段打 `subjective` 标记，约束回答克制。
- 保留现有 `out_of_scope`（天气/菜谱…）不动。

路由输出从 `route` 单字段扩展为 `route`(in_domain/out_of_scope) + `intent`(rag/tool_structured/tool_event/mixed) + `subjective: bool`。

### 5.2 实体解析节点

`AgentState` 加 `company` / `stock_code` / `tool_calls` / `tool_results` 字段。
在 `intent` 之后加 `resolve_entity` 节点：公司简称→代码，写回 state；解析失败走澄清分支。

### 5.3 编排拓扑（确定性编排，因为阶段一 LLM 是 fake）

```
START → intent → resolve_entity → plan
                                   ├─ rag 类      → rag_node ──────────┐
                                   ├─ tool 类     → tool_node ─────────┤
                                   └─ mixed       → rag_node + tool_node┤
                                                                        ↓
                                                       aggregate → review → human_confirm → END
```

- `tool_node`：通过 **FastMCP Client**（`Client("src/mcp_server/tools.py")`，stdio/SSE）真实调用 MCP 工具，
  而不是 `import` 函数直接调——**走真 MCP 协议**才能在面试讲"Agent 调用独立 MCP Server"。
- `rag_node` 复用 `search_documents` 逻辑；`mixed` 两路结果在 aggregate 合并，附各自来源引用。
- review 节点增加检查：主观题是否过度承诺、工具报错是否如实降级。

### 5.4 可观测

每次工具调用记 `trace`（tool / 参数 / error_code / 耗时 / 缓存命中），复用现有 `trace_id`，面试演示"工具调用全链路可追溯"。

---

## 6. 端到端示例：朗科科技"截止 1130 股东户数"（#18）

1. `intent` → in_domain / `tool_structured`；
2. `resolve_entity`："朗科科技" → 本地映射 → `300042`；
3. `plan`：抽参数 `code=300042, date=2025-11-30`（"1130"归一化，缺年份按当前年回退）；
4. `tool_node` → MCP `get_shareholder_count(code="300042", date="2025-11-30")`；
5. provider：东财 `RPT_HOLDERNUM_DET` 查 <= 该日最近一期；超时则重试→缓存→降级 Tushare→都没有则 `UPSTREAM_TIMEOUT`；
6. `aggregate`：有值→"截至 X 日股东户数 N 户（来源：东财，END_DATE=…）"；无值→"该日数据暂不可得"；
7. `review`：事实型不承诺、附来源，pass。

---

## 7. 评测方案（用这 21 条做 tool-calling 评测集）

把 `data/real_queries_annotated.jsonl` 的 21 条固化为 `eval/golden_toolset.json`，每条标注：
`expected_intent`（rag/tool_structured/tool_event/mixed）、`expected_tool`、`expected_code`、`answerable`、`subjective`。

分层指标（**注意别混算**，和 RAG 的 recall 不是一个东西）：

| 指标 | 口径 | 目标 |
|---|---|---|
| 意图分流准确率 | A 类是否正确分到 tool | 越高越好 |
| 实体解析准确率 | 公司简称→代码是否正确 | 越高越好 |
| 工具调用成功率 | 调用返回 `OK` 的比例（接口稳定性） | 暴露东财不稳 |
| 拒答/克制准确率 | C 类是否避免过度承诺 | 越高越好 |
| 端到端 answer faithfulness | 等真 LLM judge 接入再评 | 留接口 |

**诚实口径**：A 类只有 4–6 条，指标样本极小；B 类受数据源覆盖限制，成功率不代表答案质量；C 类评的是"克制"而非"答对"。

---

## 8. 诚实边界与生产差距（面试官会追问）

1. **覆盖上限**：21 条里只有约 1/4 能被结构化工具精确答，其余依赖事件检索/互动易口径（部分当前无稳定源）。
2. **数据源 SLA**：东财免费接口无 SLA、实测会空回复；生产需 Tushare token + 缓存 + 降级 + 监控告警。
3. **历史日期口径**：股东户数"截止某日"接口待验证，可能只能取最新一期——取不到就如实说"仅最新可得"。
4. **主观题**：工具不该给投资判断，这是产品边界不是技术缺陷，评测里作为"克制"正向指标。
5. **生成层**：当前无真 LLM judge，A/B/C 类的自然语言答案是模板拼接， faithfulness 待给 key 后补。
6. **实体歧义**：简称变更、\*ST 摘帽、同名需澄清，解析失败走澄清而非猜测。

---

## 9. 实施步骤与依赖

**依赖**：`fastmcp`（已有）、`httpx`（超时/重试，可能需装）、可选 `tushare`（给 token）、可选 `akshare`（磁盘紧，暂不装）。
**新增文件**：
- `src/mcp_server/providers.py`（`QuoteProvider` 接口 + 东财实现 + Tushare 占位）
- `src/mcp_server/entity.py`（公司名→代码）
- `src/graph/nodes.py` 加 `resolve_entity_node` / `rag_node` / `tool_node`
- `src/graph/router.py` 三分流扩展；`src/graph/state.py` 加字段
- `eval/golden_toolset.json` + `eval/evaluate_tools.py`
- `docs/03-mcp-tools-plan.md`（本文件）

**顺序**：① 数据源 provider（先跑通东财真数据 + 缓存/降级）→ ② 4 个 A 层工具换真数据 +
契约测试 → ③ 实体解析 → ④ 路由三分流 + 编排节点 → ⑤ B 层检索工具 → ⑥ 21 条评测集 + 报告 → ⑦ 更新 docs。
每步单独可验证，先不接真 LLM。

> 本方案及后续实现仅用于面试项目演示，所有数据与分析不构成投资建议。

---

## 10. 实现记录（2026-12-20 落地）

方案已按第 9 节顺序全部实现，以下是**实际产出与实测结果**。

### 10.1 新增/修改文件
| 文件 | 作用 |
|---|---|
| `src/mcp_server/providers.py` | `QuoteProvider` 接口 + 东财实现（超时/3次退避/TTL缓存/结构化错误码）+ Tushare 占位 |
| `src/mcp_server/entity.py` | 公司名→代码解析（语料 56 家索引，\*ST 归一化，失败报 AMBIGUOUS_ENTITY） |
| `src/mcp_server/tools.py` | 3 个 A 层工具换真数据 + `search_announcements`/`search_ir_replies`（B 层） |
| `src/graph/intent_router.py` | 意图三分流 + 主观标记 + 强结构化优先规则 |
| `src/graph/research.py` | 独立研究图：classify→resolve→route→tool/rag→compose，tool 节点走 **FastMCP Client 真协议** |
| `src/graph/state.py` / `tests/test_mcp_tools.py` | 状态扩展 / 6 个契约测试（含降级） |
| `eval/golden_toolset.json` / `eval/evaluate_tools.py` | 21 条标注评测集 + 四项指标脚本 |

**未动阶段一**：`build_graph()` + 模块级 `graph` 保持原样，研究图是独立 `build_research_graph()`，
避免破坏阶段一 9 个测试（全套现 15 passed / 1 skipped）。

### 10.2 数据源实测（真实东财接口）
- **行情**：push2 实测返回银信科技真实价 7.74 / 市值 34.4 亿；但连续请求出现空回复（HTTP 52），
  端到端跑时 `get_stock_quote` 曾 UPSTREAM_TIMEOUT（4834ms）——**降级机制生效：标注不可用但不崩溃**，
  这正是方案设计的价值，已实测验证。
- **股东户数**：RPT_HOLDERNUMLATEST 真数据（朗科科技 47000 户 / 截至 2026-11-20，较上期 -4.08%）。
  **踩坑**：字段 `HOLDER_NUM_CHANGE` 是"变化户数"（-2000 户），`HOLDER_NUM_RATIO` 才是百分比（-4.08%）——
  初版误用前者当百分比显示成 -2000%，已修正。
- **财务**：RPT_LICO_FN_CPD 真数据（银信科技 2026 三季报营收 10.8 亿、净利 3167 万、毛利率 17.9%、营收同比 -14.4%）。
- **Tushare**：确认免费账号只有 daily 日线（120 积分），市值/PE(2000)、股东户数(600~2000)、财务(2000) 需积分，
  故默认不启用，留作可插拔生产备份。

### 10.3 Tool-calling 评测结果（`eval/evaluate_tools.py`，21 条真实提问）
| 指标 | 数值 | 说明 |
|---|---|---|
| 意图分流准确率 | **0.9524**（20/21） | 人工语义标注对照，非规则自证 |
| 主观识别准确率 | **0.8571**（18/21） | 剩 3 条是主观词边界，关键词路由固有上限 |
| 实体解析准确率 | **1.0**（21/21） | 对照 annotated 的 stock_code |
| 工具路径覆盖率 | **1.0**（21/21） | 规划工具覆盖 expected_tools |
| 真实调用成功率 | 1.0（3 条抽样） | 东财本次稳定；另测端到端时出现过超时，说明成功率受上游波动 |

**诚实边界**：
- 关键词规则在 1 条复杂问句（gt-16 业务模式题被"营收目标"从句带偏成 mixed）和 3 条主观词边界上不准，
  **未硬凑到 1.0**——这正是"规则路由 vs 语义理解"的差距，生产应换意图分类小模型，接口不变。
- 主观识别曾因误加泛词"是否"导致 6 条事实型提问（"是否已运营"）被误判，已撤掉该泛词——记录此坑。
- 回答是模板拼接（无真 LLM），faithfulness 待 judge 接入后评。
- A 层 `tool_structured` 当前一次调全部 3 个工具（略冗余），面试如实说明。
