# 阶段二实现思路：RAG + MCP

> 目标：搭出带引用溯源的检索问答 + 一个能被 Agent 调用的 MCP 服务，全部贴近生产、可量化、可复现。
> 状态：已完成并验证（2026-12-19）。

---

## 1. 环境约束与关键取舍

动手前发现两个硬约束，直接改变了实现方式（这本身就是面试可讲的"现实工程判断"）：

| 约束 | 发现方式 | 应对 |
|---|---|---|
| 磁盘仅剩 15Gi，2026 语料入库后剩约 5.5Gi | `df -h` | 不用 148GB 全量语料；bge-small 92MB + bge-reranker-base 1.11GB 按需下载 |
| HuggingFace 不可达，ModelScope 可达 | `curl` 探测 | 模型/语料全走 ModelScope |
| macOS 12.4 + py3.12，torch 2.16 无兼容 wheel | `uv sync` 报错 | 锁定 torch==2.6.0（有 cp312/macosx_11_0_arm64 wheel） |
| Docker daemon 未启动 | `docker info` | `open -a Docker` 拉起；pgvector 镜像本地已有 |

**语料取舍（2026-12-20 已升级为 2026 年公告）**：设计方案原定 ChatGLM 148GB 年报 / FinCorpus 60GB，磁盘装不下；先做过 FinCorpus 抽样（旧公告），后又按真实用户 query 的年份把它替换掉：
- **当前 `data/corpus.jsonl` = 300 篇 2026 年真实公告**（巨潮资讯网 cninfo 公告查询 API + 下载 PDF + `pypdf` 抽正文，`doc_id=cn-xxxxxx`，`meta` 带证券代码/公司/日期/PDF URL），涵盖 56 家公司，切出 **4550 chunks**。
  - 抽样脚本：`scripts/sample_corpus_cninfo.py`；优先抽真实提问涉及的 6 家公司（116 篇），其余从深市/沪市 2026 年公告流水补足；过滤议事规则/制度类模板文件，只留实质性公告。扫描件/解析失败的 PDF 自动跳过（`pypdf` 对个别 CMap 有告警，不影响整体）。
  - 旧语料备份：`data/corpus_old_announcements_backup.jsonl`（FinCorpus 约 2017 年公告）；合成语料备份：`data/corpus_synthetic_backup.jsonl`。
  - 为什么换：真实投资者提问问的是 2026 年的股东户数、回购进度、定增和业绩，旧语料（约 2017 年）覆盖不到——切换后真实 query 的有命中率 34.8% → 73.9%，加公司名前缀后 52.2% → 95.7%。
  - `pypdf` 由 `uv pip install pypdf` 装入当前 venv；重装环境时需补装（纯 Python，约 300KB）。
- 面试讲法："用 cninfo 公开接口按年份抽样真实公告 PDF，pypdf 抽正文，管线与全量一致；真实 query 的年份必须和语料对齐，否则命中率测的是覆盖差异而不是检索能力。"

## 2. 模块结构与职责

```
src/rag/
├── embeddings.py    # BaseEmbedder 接口 + LocalBGE / Hash 双实现
├── chunking.py      # 段落优先切分 + overlap + 元数据 + 引用串
├── store.py         # pgvector 手写 SQL：建表/HNSW/幂等 upsert/检索
├── retriever.py     # 向量+BM25 混合召回 -> RRF 融合 -> 阈值过滤 -> 溯源
├── indexer.py       # 语料 -> 切分 -> 向量化 -> 入库 管线
src/mcp_server/
├── tools.py         # FastMCP 三个工具 + stdio/SSE 双传输
eval/
├── build_golden_set.py   # 独立 golden set 生成（分层抽样+真实query+数值题，带指纹+split）
├── golden_set.json       # 独立 golden set 文件（69 条，四类：relevance/reject/robustness/numeric）
├── evaluate.py           # 读 golden_set.json + 分四类指标 + 指纹校验 + --split
├── llm_client.py         # OpenAI 兼容客户端（JSON mode + 容错解析 + 重试，可注入 mock）
├── judge.py              # 生成层 Judge：LLMJudge 真判两维 + AnswerGenerator + 启发式对照/降级
├── eval_finqa.py         # 公开 FinQA 通用性评测（含真 LLM 数值推理判分）
├── real_query_probe.py   # 互动易真实 query 探针
├── compare_rerank.py     # rerank A/B 对比
tests/
├── test_llm_judge.py     # 真 LLM judge 链路测试（mock OpenAI 端点，8 用例）
scripts/
├── build_numeric_cases.py      # 年报PDF表格还原 -> 数值推理题
├── annotate_real_queries.py    # 真实query可回答性标注
├── sample_corpus_cninfo.py     # 语料抽样
data/
├── numeric_cases.jsonl         # 12 道数值题
├── real_queries_annotated.jsonl# 23 条真query标注
├── finqa/                      # 公开 FinQA parquet
deploy/              # Dockerfile + docker-compose
```

**为什么手写 VectorStore 而不用 LangChain PGVector**：面试要证明"我能讲清每一步"——建表语句、HNSW 参数、余弦距离、幂等 upsert 全部可见可控。生产可换托管向量库，接口不变。

## 3. 技术要点（面试讲解点）

### 3.1 Embedding 双 provider 设计
- `local`：bge-small-zh-v1.5，离线、真实中文语义。**query 加指令、passage 不加**（bge 官方规范）。
- `hash`：字符 bigram 哈希向量，无需 torch。用途：CI 和无模型环境跑通链路——这是可测试性设计，不是玩具。
- 抽象成接口后，模型升级（small→large→API）不改上层，对应设计方案第 6.3 节。

### 3.2 混合检索为什么用 RRF
- 向量检索擅长语义（"营收"≈"业绩"），BM25 擅长精确词（公司名/代码），互补。
- RRF 公式 `score(d)=Σ1/(k+rank(d))`，**无需归一化两路分数**（量纲不同），k=60 经验值，鲁棒。
- 中文 BM25 按字切分（简单有效；生产接 jieba）。

### 3.3 无证据拒答（本次踩坑并修复，重点讲）
- **问题**：初版用 RRF 融合分做过滤，无关查询"火星殖民地"仍返回 5 条——BM25 按字切分时中文常用字重叠造成假命中。
- **定位**：实测 bge 原始余弦分布（真实语料）——相关查询 top1 ∈ [0.576, 0.745]，无关查询 ∈ [0.341, 0.482]，中间有分界但比合成语料窄（"天气"达 0.482，逼近 0.5 阈值）。这说明阈值 0.5 在真实语料上更吃紧，生产需结合 reranker + Routing 提高区分度。
- **修复**：过滤改用**向量余弦阈值**（默认 0.5），BM25 假命中不能单独撑起证据。修复后 4 个无关查询全部正确拒答。
- **要点**：阈值来自数据实测而非拍脑袋；这是金融场景"宁可说不知道也不编造"的底线。

### 3.4 两道质量关卡：Query Routing + reranker（2026-12-20 新增）
真实语料上发现单靠向量余弦阈值不够稳——"今天天气怎么样"余弦达 0.482，逼近 0.5 阈值，
说明"召回相似度"和"领域相关性"是两回事。于是加了前后两道关卡：

**入口 Query Routing（`src/rag/router.py`）**：
- 先判断问题该不该进 RAG，三类：in_domain / out_of_scope。
- 规则 + 语义双保险：领域/越界关键词快速通道 + query 与 8 个领域锚点的最大余弦。
- 无关问题（天气/菜谱/电影）在入口直接拒答，不浪费检索、不污染结果。
- 生产可换意图分类小模型，接口不变。

**出口 bge-reranker（`src/rag/retriever.py`）**：
- 召回阶段要"全"（向量+BM25 各 cand_k=20，RRF 融合），精排阶段要"准"。
- cross-encoder（bge-reranker-base，1.11GB，safetensors）对 20 个候选逐对 (query, passage) 打分，取 top_k=5。
- 排序依据从 RRF 分改为 rerank 分；相关性判定从余弦阈值改为 rerank 阈值（0.5）。
- **踩坑**：sentence-transformers 集成的 bge-reranker-base 输出**已经是 sigmoid 后的 0-1 概率**（实测相关对 0.999、无关对 0.0、弱相关 0.885），
  我第一版又套了一次 sigmoid，导致 0.0→0.5、0.999→0.731，所有查询 top1 都显示 0.731 这种假分数。
  修复：直接使用原始输出，阈值语义设为 0.5（>0.5 相关）。
- 这是工业界标准的两段式：recall-first, precision-later。

**对比基线**：见第 4 节。A/B 对比（`eval/compare_rerank.py` → `eval/rerank_ab_report.json`）显示
**2/5 查询的 top1 被 reranker 纠正**——"员工持股计划停牌"余弦 top1 是"关于上市公司实施员工持股计划"，
rerank 换成"关于筹划员工持股计划"（0.999）；"募集资金监管协议"同理从泛泛的专项报告换成"关于签署募集资金三方监管协议"。

### 3.5 引用溯源
- 每个 chunk 带 `doc_id/source/title/chunk_index/char_range`，检索命中后生成 `citation()` 串。
- `build_context()` 组装带【证据N】编号的上下文，供阶段三 LLM 逐句校验引用。

### 3.6 MCP 工具
- FastMCP 按类型注解自动生成 JSON Schema（=工具定义含参数 schema）。
- 每个工具有 `error_code`（OK/INVALID_CODE/NOT_FOUND/TOOL_ERROR）+ 异常降级（不让 Agent 崩溃）。
- stdio（本地）/ SSE（远程 `mcp.run(transport="sse")`）双传输，配置化切换。

### 3.7 真实用户 query 探针（`eval/real_query_probe.py`，2026-12-20 新增）
**动机**：golden set 的 query 是从公告标题反向构造的（干净、实体完整），不是真实用户提问。用真 query 才能检验路由误拦与实体缺失问题。

**数据来源**：深交所互动易（`irm.cninfo.com.cn` 公开接口，无鉴权），按语料里的公司代码抽样真实投资者提问（`data/real_queries.jsonl`，23 条 / 8 家公司 / 固定种子可复现）。

**实测结果（routing + rerank 全开，23 条真 query；两个语料版本对比）**：

| 指标 | 旧语料（约 2017 公告）raw → 加前缀 | 2026 语料 raw → 加前缀 |
|---|---|---|
| 路由 in_domain 率 | 95.7% → 95.7% | 95.7% → 95.7% |
| 有检索命中率 | 34.8% → 52.2% | **73.9% → 95.7%** |
| top1 命中同公司 | 8.7% → 30.4% | **47.8% → 87.0%** |

**四个可讲的发现**：
1. **语料年份必须对齐真实 query**：换成 2026 公告后，有命中率 34.8% → 73.9%，top1 同公司 8.7% → 47.8%。此前"命中不了"主要是语料根本没有对应文档——评测的是覆盖差异，不是检索算法。
2. **真实提问常省略公司名**（"截止1130股东人数谢谢"），默认靠页面上下文；补公司名前缀后 top1 同公司率 47.8% → 87.0%（旧语料 8.7% → 30.4%）。**生产系统必须在 query 层注入实体上下文（session/公司元数据），这是可量化的 query rewrite 收益**。
3. **路由会误拦真 query**：`汉威科技「电子皮肤现在供货情况如何，何时可以放量」` 仍被判 out_of_scope——口语化业务问题不含领域关键词。换 2026 语料做 golden set 时又暴露出"三季度报告/签字注册会计师/募投结项"被误判，已补关键词与语义锚点，golden set 路由准确率 0.75 → 1.0。**规则+锚点路由对边界表述永远需要迭代，生产应换意图分类模型**。
4. **真 query 的 top1 分数普遍高**（rerank 0.9+），但"有命中"不等于"能回答"——股东户数/实时股价等需要动态数据工具，公告 RAG 覆盖不了。

**对评测体系的含义**：真实 query 适合做"路由鲁棒性/实体锚定/覆盖率"评测；要做检索准确率的 golden set，还需对真 query 标注可回答性 + 依据文档。旧基线全 1.0 是"管线正确性验证"，不是真实难度水平。

## 4. 验证结果

```bash
uv sync --extra rag-local                 # torch 2.6.0 + sentence-transformers；pypdf 已在基础依赖
docker run -d --name research-pgvector ... pgvector/pgvector:pg16  # 已就绪
python scripts/sample_corpus_cninfo.py --n 300 --per-company 25  # 300 篇 2026 公告 PDF -> corpus.jsonl
python -m src.rag.indexer --rebuild       # 300 docs -> 4550 chunks / 348s / local bge CPU
uv run pytest                             # 9 passed, 1 skipped
python -m src.rag_demo --query "银信科技2026年三季度报告"  # 命中，rerank 0.9996
python -m src.rag_demo --query "今天天气怎么样"           # 入口路由拦截 拒答
python scripts/build_numeric_cases.py     # 年报PDF表格还原 -> 12 道数值题
python scripts/annotate_real_queries.py   # 23 条真query可回答性标注
python eval/build_golden_set.py           # 生成 golden_set.json（69 条，带 split）
python eval/evaluate.py --split test      # 正式报告（dev 调参 / test 报告，见 4.3）
python eval/eval_finqa.py --n 50           # FinQA 通用性评测（公开集）
python eval/real_query_probe.py           # 互动易真实提问探针（见 3.7）
python eval/compare_rerank.py             # A/B：reranker 对排序的纠正
```

**评测基线（历史快照）**：以下为文件化 golden set 之前的 12 条集合指标（2026 年公告语料，routing+rerank 全开），原始报告已清理；**当前正式基线见 4.2 节**（57 条独立 golden set）。保留此表是为说明语料升级与路由补丁的迭代过程。

| 指标 | 旧语料（约 2017） | 2026 语料 | 说明 |
|---|---|---|---|
| recall@5 | 1.000 | **0.875** | 8 条中 7 条召回目标 doc；1 条被同公司多篇相似担保公告挤到 top5 外 |
| MRR | 1.000 | **0.650** | 排序难度上升，更接近真实检索场景 |
| citation_hit_rate | 1.000 | 1.000 | 命中结果溯源字段完整 |
| rejection_accuracy | 1.000 | 1.000 | 4 个无关查询全部拒答 |
| routing_accuracy | 1.000 | **1.000** | 修补关键词/锚点后 12 条全对（修补前 0.75） |
| 耗时 | 25.6s | 30.9s | 含 reranker CPU 精排 |

**为什么换语料后指标下降是好事**：旧语料 golden set 全 1.0 是"查询由标题构造 + 语料仅 300 篇旧公告 + 缺乏边界样本"造成的虚高；2026 公告标题更长、同公司同类公告更多（担保/季报/募投），检索区分度真实下降，指标才有诊断价值。补丁过程也是真实验证：路由在"三季度报告/签字注册会计师/募投结项"上误判 out_of_scope（0.75），补关键词与锚点后回到 1.0——这是可复现的迭代记录。

**诚实说明（面试必须讲）**：当前 recall@5=0.875 仍不能代表大规模语料水平——① 语料只有 300 篇（cninfo 2026 年就有 50 万+ 篇公告）；② golden set 查询仍由标题构造，目标明确；③ 未做真 query 的可回答性/依据文档标注。这组数字证明的是"管线正确 + 路由/拒答/精排有效 + 可迭代"，**不是**"全量语料上的检索上限"。真实 query 探针见 3.7。

### 4.1 公开 golden set：有哪些、能不能直接用（2026-12-20 新增）

**核心前提（先讲这个，否则踩坑）**：golden set 是和语料库绑定的——公开数据集的 query 配的是它自己的文档库。拿 FinQA 的 query 去打本项目 300 篇公告库，答案出处对不上，跑出来的 recall/MRR 没有意义。公开集的正确定位是"证明方法通用性"，自建集用来"证明领域适配"，两者分工讲。

**三类公开资源**：

| 类别 | 代表数据集 | 规模 / 特点 | 与本项目关系 |
|---|---|---|---|
| 通用 RAG 基准 | **RGB**（github.com/chen700564/RGB，中英 `zh.json`/`en.json` 约 1200 题） | 专评噪声鲁棒性、负面拒答、信息整合、反事实鲁棒性四大能力 | **最值得用**：zh.json 可直接做拒答/鲁棒性回归，验证能力不是只在自己数据上调出来的（CC BY-NC-SA，非商用） |
| 通用 RAG 基准 | **BEIR**（18 个 IR 数据集） | 检索器泛化能力的事实标准 | 评 retriever 泛化用 |
| 通用 RAG 基准 | **CRAG**（2024）、**RAGBench**（Galileo，约 10 万条） | RAGBench 聚合 12 个 QA 语料（含金融域），带 TRACe 四维标注（utilization/relevance/adherence/completeness） | 可分开评检索器与生成器，HF 直接下 |
| 评测框架 | **RAGAS** | 非数据集，LLM-as-judge，无需 gold answer 评 faithfulness/relevancy | 无标注时的补充评测手段 |
| 金融领域 | **FinQA**（8281 题，财报 text+table 数值推理，带 gold program）、**ConvFinQA**（多轮）、**TAT-QA / TAT-DQA** | 英文、财报数值推理 | 域最贴，但语料对不上本项目的公告库 |
| 金融领域 | **T²-RAGBench**（EACL 2026，官网可下） | 23088 个 (question, context, answer) 三元组、7318 份真实财报，专评金融 RAG 检索鲁棒性 + 数值推理 | 目前最接近"金融 RAG benchmark"，可参考其多跳/数值题设计 |
| 金融领域 | **FiQA** | 金融观点类 QA | 参考 |
| 中文阅读理解 | **CMRC 2018**（约 2 万题，维基 span）、CMRC 2019、**DRCD**、**DuReader**（百度真实搜索 query，20 万题）、WebQA | 属 MRC：给定 document 抽答案，不是"从大库检索" | 需自己切 chunk 灌库、构造 query 才能用于 RAG 评测 |

**适配判断（面试口径）**：

| 用法 | 是否可用 | 说明 |
|---|---|---|
| 用 RGB zh.json 做拒答/鲁棒性回归 | 推荐 | 证明拒答能力可迁移，不是过拟合自建集 |
| 参考 T²-RAGBench 多跳/数值题构造法 | 推荐 | 提升自建 golden set 的难度设计 |
| 把公开 benchmark 数字写进"我的 RAG 效果" | 需标注 | 必须标明是哪个库，否则等于拿别人答案评别人库 |
| 拿 FinQA query 打本项目公告库 | 不可用 | 出处对不上，指标无意义 |

面试讲法：**自建集 = 领域适配证据，RGB/金融公开集 = 方法通用性证据**。两个都有，比只有一个自建集更有说服力，也正面回应"指标偏简单、不代表真实上限"的质疑。（公开信息来源：各数据集官网 / ACL Anthology / Hugging Face，截至 2026-12。）

### 4.2 独立 golden set 文件化与重跑（2026-12-20 新增）

**为什么要文件化**：此前 golden set 是 `evaluate.py` 里每次动态构造（8 相关 + 4 拒答，硬编码在代码里），无法审查、无法版本化、换了语料也不提示。这次把它抽成**独立数据文件 + 生成脚本**，评测脚本改为读取文件——这是评测可复现、可迭代的基础（对应设计方案的"评测回归"能力）。

**产出文件**：
- `eval/build_golden_set.py`：生成脚本，固定种子 `20261220`，从语料分层抽样 + 真实提问构造，可重复运行。
- `eval/golden_set.json`：独立 golden set（v1.0.0），含 `meta`（版本/种子/语料指纹/分类说明）+ `cases`。
- `eval/evaluate.py`：改为读 `golden_set.json`，先校验语料指纹再评测，分三类统计；4.3 起支持 `--split` 并扩展为四类。
- `eval/golden_eval_report_{dev,test}.json`：分 split 的评测报告（指标 + 逐 case 明细）。

**语料指纹**：`meta.corpus_fingerprint`（语料 doc_id 集合的 sha256 前 16 位，当前 `1ec11fe608a6b42a`）。评测前比对，语料变了会告警要求重新生成并重标——避免"拿旧答案评新语料"这种隐蔽错误。

**golden set 结构（57 条，三类分开统计、不混算）**：

| 类别 | 条数 | 构造方式 | 评什么 | 标注字段 |
|---|---|---|---|---|
| relevance | 29 | 真实公告标题派生查询，按 16 个主题分层、每主题跨公司取 2 条 | recall@5 / MRR / citation | `expect_doc_id`、`expect_company`、`topic` |
| reject | 6 | 人工越界提问（天气/菜谱/电影/编程…） | 拒答准确率 / 路由 out_of_scope | `expect_route` |
| robustness | 22 | 互动易真实投资者提问，**全部纳入、不加公司名前缀** | 有命中率 / top1 实体锚定率 / 路由 in_domain | `expect_company`、`stock_code` |

**关键修正（诚实性）**：robustness 初版只挑了"本来就命中同公司"的提问，指标虚高到 100%——这是幸存者偏差。改为**全部 22 条真实提问、不做事后命中过滤**后，真实数字才浮出来。

**本次评测结果**（历史快照，路由修复前；原始报告已清理，正式数字见 4.3 节 `golden_eval_report_test.json`，routing+rerank 全开，指纹校验通过）：

| 指标 | 数值 | 说明 |
|---|---|---|
| relevance recall@5 | **0.931** | 29 条中 27 条命中目标 doc；2 条被路由误拦（"计提资产减值准备""中标…EPCO项目"不含领域关键词、语义锚点也没覆盖） |
| relevance MRR | **0.731** | 排序质量 |
| citation_hit_rate | 1.000 | 命中结果溯源字段完整 |
| 分主题 recall | 14/16 主题 = 1.0 | 计提减值 0.5、重大合同/中标 0.0（均因路由误拦，非召回失败） |
| rejection_accuracy | 1.000 | 6 条越界提问全部拒答 |
| reject_route_accuracy | 1.000 | 全部判 out_of_scope |
| robustness 有命中率 | **0.7273** | 22 条真 query 中 16 条有检索结果；6 条无命中 |
| robustness top1 同公司 | **0.5** | 11/22；省略公司名时 top1 常锚定到别家公司 |
| robustness route in_domain | 0.9545 | 1 条口语化业务问题（"电子皮肤供货何时放量"）被误判 out_of_scope |
| 耗时 | 305s | 57 条全走真实 bge + reranker CPU |

**这批数字暴露的真实问题（面试重点讲，比全 1.0 更有价值）**：
1. **扩大评测集立刻抓出 2 个路由边界缺口**——这就是文件化 + 覆盖 16 主题的价值：旧 8 条集看不见，扩到 29 条就暴露了"计提减值/中标 EPCO"的误拦。下一步补关键词/锚点或换意图分类模型。
2. **robustness 的 0.5 实体锚定率是真实信号**——真实提问常省略公司名（"截止1130股东人数谢谢"），top1 命中别家公司（*ST宝馨→*ST仕净、华塑控股→金桥信息）。对应生产方案：**query 层注入公司实体上下文（session/页面元数据）**，即 query rewrite 的可量化收益。
3. **6 条无命中多是"公告 RAG 覆盖不了"的问题**——实时股价、股东户数、子公司业务进展、定增问答进展等需要动态数据工具，公告语料天然不含。这正说明"RAG + 工具调用"分工的必要性，也为阶段三 MCP 工具接入埋了伏笔。
4. **诚实口径**：relevance 的 query 由标题派生（偏简单），0.931 不代表真实难度；robustness 才是真实分布，其 0.5/0.73 反映覆盖率与实体锚定的改进空间。两组指标**分开讲、不混算**。

### 4.3 评测体系工程化升级（2026-12-20，回应"贴合生产、经得起质疑"）

4.2 节的 golden set 解决了"文件化"，但自评仍有硬伤：出题法没落地 T²-RAGBench 的数值推理、只评检索不评生成、无 train/dev 划分、RRF 融合有 bug。这一轮逐条修正。**4.2 的旧数字（recall 0.931）是路由修复前快照，正式数字以本节为准。**

**改动清单**：

| 项 | 之前 | 现在 | 面试价值 |
|---|---|---|---|
| RRF 融合 bug | `_rrf([all_keys])` 只传一路拼接，BM25 排名信息丢失 | `_rrf([vec_keys, bm25_keys])` 两路独立排名求和 | 混合检索名副其实；"能讲清每一步"落到实处 |
| 路由边界误拦 | "计提减值/中标EPCO"卡在阈值下被拒 | 补领域关键词 + 语义锚点，两条转 in_domain | 评测集驱动迭代的可复现记录 |
| train/dev/test | 无划分，又调又报 | 每类固定种子 70/30 划分；dev 调参、test 报告 | 避免过拟合，评测纪律 |
| 出题法 | 全是标题派生的检索题 | 新增 numeric 类：年报 PDF 表格还原的数值推理题 | 落地 T²-RAGBench 式 text+table 题 |
| 生成层 | 只评 recall/MRR | 加 `eval/judge.py`（answer correctness / faithfulness 接口），当前启发式占位、真 LLM 可插拔 | 回答"答案对不对、引用真不真" |
| 真实 query | 只算实体锚定 | 人工标注可回答性 + gold doc（`scripts/annotate_real_queries.py`） | 诚实区分"覆盖不到"与"检索失败" |
| 通用性 | 无 | FinQA（T²-RAGBench 同源）评测，`eval/eval_finqa.py` | 自建集=领域适配、公开集=方法通用性 |

**新增数值推理题（自建，12 道）**：从 cninfo 重抓 3 家真实年报 PDF（银信科技/汉威科技/大禹节水），pdfplumber 还原"主要会计数据"表，自动生成 lookup（查数值）+ calc（同比变化）题，gold 值客观可判分。`scripts/build_numeric_cases.py`。
- **关键发现**：语料是 pypdf 抽的纯文本，表格被拍平——lookup 题的数值能在召回文本里找到（faithfulness 可判），但 calc 题的同比值（如 151.57%）不在语料纯文本里，需 LLM 从原始数值算。这暴露了"纯文本语料做数值推理"的覆盖缺口，是真 LLM judge 的必要性的直接证据。

**公开集通用性评测（FinQA，50 条 val）**：`data/finqa/`（hf-mirror 下载，HF 直连不可达），双口径：
- 证据覆盖率 1.0（gold 证据行能落入 context，数据管线 OK）；
- 启发式答案支持率 0.08（48/50 需一步运算：subtract 23 / divide 16 / add 6，最终答案不字面出现在证据里）——**这是启发式 judge 的能力上限，不是数据集难度**，正面证明必须接真 LLM。

**真实 query 标注的诚实结论**：23 条互动易提问逐条人工标注，**仅 2 条（质押、中标）能被 300 篇公告语料回答，21 条问的是动态数据/业务进展（股价、股东户数、子公司运营、定增进度、业务放量），公告天然不含**——需阶段三 MCP 工具/实时数据。这从数据层面证明"RAG + 工具调用"分工的必要性。

**评测口径升级**：`eval/evaluate.py --split dev|test|all`，默认 test 为正式报告。golden set 扩到 69 条（relevance 29 / reject 6 / robustness 22 / numeric 12）。报告按 split 分文件（`golden_eval_report_{split}.json`）。

**test 集正式结果**（路由修复 + RRF 修复后，22 条）：
- relevance recall@5=1.0、MRR=0.833（2 条误拦已修）；reject=1.0；citation=1.0；
- numeric evidence 命中 0.75、faithfulness 0.75（启发式 judge，4 条 test 数值题）；
- robustness top1 同公司 0.1429（test 随机分到 7 条全是覆盖不到的难例，可回答 0/7——2 条可回答题都在 dev）；
- **dev 集可回答子集 recall=0.5**（2 条可回答真 query：质押命中、中标未命中）——真 query 的 gold doc 检索能力，样本极小仅作参考；
- 样本小导致 test 波动大，这正是"300 篇语料 + 69 条评测集统计意义有限"的诚实体现。

**诚实边界**：截至 4.3，生成层仍是启发式占位；语料 300 篇未扩量（用户决定先补质量维度）；calc 题同比值需 LLM 计算。真 LLM judge 的接入见 4.4（代码已就绪，待配 key 跑真实分数）。

### 4.4 真 LLM Judge 接入（2026-12-20，faithfulness + 数值推理判分做实）

**动机**：只评检索不够。面试官必问"答案对不对、引用真不真"——这要评生成层的两维：
- **Faithfulness（忠实度）**：答案里的每个事实断言是否都能由检索证据支撑（RAGAS 口径，幻觉检测）；
- **Answer Correctness（正确性）**：答案是否在语义/数值上匹配 gold（数值等价容错：千分位/单位/小数精度）。

**关键设计：必须真生成答案，否则 correctness 恒为 1**。此前 `predicted_answer=gold` 是占位——judge 拿 gold 判 gold，correctness 没有意义。这次补上 `AnswerGenerator`：让模型**仅依据检索证据**生成答案，再交给 judge 判分，链路才成立。

**实现（可插拔、解耦编排 LLM）**：
| 文件 | 职责 |
|---|---|
| `src/config/settings.py` | 新增 `JUDGE_*` 配置（enabled/base_url/api_key/model/temperature/timeout/retries），与阶段一 fake 编排 LLM 完全隔离，互不污染 |
| `eval/llm_client.py` | OpenAI 兼容客户端：`chat_json()` 强制 JSON mode + 容错解析（剥 ```json 围栏 / 截取花括号）+ 指数退避重试；可注入 `http_client` 便于 mock |
| `eval/judge.py` | `LLMJudge` 真判两维 0-1 分数 + 理由，越界自动 clamp；`AnswerGenerator` 基于证据真生成；`HeuristicJudge` 保留作对照/降级 |
| `eval/evaluate.py` | numeric 分支：生成答案→真判分，新增 `numeric_correctness`（分母=成功生成数，无生成则 `null`）；可注入 judge/generator/retriever 便于测试 |
| `eval/eval_finqa.py` | 同样真生成+真判分，报 `llm_answer_correctness`；无 key 显示 N/A 不冒称 |
| `tests/test_llm_judge.py` | 8 个测试：`httpx.MockTransport` 模拟 OpenAI 端点，覆盖 JSON 解析、clamp、降级、生成、**端到端 numeric 分支** |

**国产模型兼容**：DeepSeek / 通义 / Kimi 都走 OpenAI 协议，只换 `JUDGE_BASE_URL` + `JUDGE_MODEL`，无需改代码。配法见 `.env.example`：
```
JUDGE_ENABLED=true
JUDGE_BASE_URL=https://api.deepseek.com   # 通义: .../compatible-mode/v1；Kimi: .../v1
JUDGE_API_KEY=<你的key>
JUDGE_MODEL=deepseek-chat
```

**无 key 行为（已验证，不空转）**：`get_judge()` 返回 `HeuristicJudge`，generator 返回 None，`numeric_correctness` 为 `null`，报告 `judge_degraded=true`——**明确标注降级，绝不把启发式分数冒充真评测**。

**真模型配置**：`scripts/setup_judge_env.py` 交互式/命令行把 key 写进 `.env`（getpass 隐藏、脱敏回显、增量 upsert、写回校验；预设 DeepSeek/通义/Kimi/OpenAI）。本次实测用 **DeepSeek（deepseek-chat）**，`.env` 已配置，`judge_configured=true`。

### 4.4.1 真实评测结果（DeepSeek judge，2026-12-20）

**自建 test 集**（4 道数值题，含 2 lookup + 2 calc）：
| 指标 | 数值 |
|---|---|
| numeric correctness | **0.75** |
| numeric faithfulness | 1.0 |
| evidence hit | 1.0 |
| 生成成功 | 4/4 |
| judge_degraded | False（真模型） |

两维被清晰区分：**faithfulness 全 1.0（模型诚实，证据不足就拒答、不编造），但 correctness 只有 0.75（有 1 道 calc 没答对）**——这正是真 judge 相对启发式（faithfulness=correctness 恒等）的核心价值。明细：汉威净利同比 +107.11% 从证据算对（corr=1.0）；银信净利同比 gold=151.57%，模型因检索证据缺 2024 基数而拒答（corr=0.0，但无幻觉）。

**dev 集 8 道数值题**（4 lookup + 4 calc）：correctness **0.25**、faithfulness 1.0。根因是 calc 题所需的 2024 基数/合并口径数据多不在检索证据里（语料表格被 pypdf 拍平 + 部分公告只有单期数据），模型选择诚实拒答而非瞎算。这是**语料覆盖问题，不是 judge/模型问题**——为阶段三"结构化财务工具"接供基数提供直接依据。

**公开集 FinQA**（50 条英文财报 text+table 数值推理，通用性证据）：
| 指标 | 启发式 | 真 LLM（DeepSeek） |
|---|---|---|
| 证据覆盖率 | 1.0 | 1.0 |
| 答案正确率 | 0.08（字面命中） | **0.679** |
| faithfulness | — | 1.0 |

启发式把模型能力低估到 0.08（多数答案是一步运算结果、不字面出现在证据里），真 judge 评出 **0.679** 真实正确率（33 全对 / 16 错 / 1 边界 0.95）。运算符分布：subtract 23 / divide 16 / add 6 / multiply 3 / table_average 2。**这组对比直接证明"必须接真 LLM 评数值推理"**——与 4.3 节"启发式 0.08 是能力上限而非数据集难度"的判断完全吻合。

**中途发现并修复的评测缺陷**：初版 `assign_splits` 只按 category 分层，随机种子恰好把 6 道 calc 题全分到 dev，导致 test 只有 lookup、correctness 虚高到 **1.0**。已改为 numeric 内部按 qtype（lookup/calc）再分层，现 test = 2 lookup + 2 calc、dev = 4+4，重跑后 test correctness 回落到真实的 **0.75**。这本身是"分层评测防过拟合"的生动案例。

**可复现命令**：
```
.venv/bin/python eval/evaluate.py --split test     # 自建集（含 calc）
.venv/bin/python eval/evaluate.py --split dev      # 调参/诊断
.venv/bin/python eval/eval_finqa.py --n 50         # 公开集通用性
```
测试：pytest 23 passed / 1 skipped（8 个 judge 相关测试）。所有数据与分析不构成投资建议。

## 5. 与阶段一的衔接 / 阶段三待办

- 阶段一的 `AgentState.results` 目前由 fake_llm 填充；阶段三把 `research` 角色的产出替换为调用 `HybridRetriever.retrieve()`，并把 `citation()` 串写进 state，供审核节点做"无引用句子打回"校验。
- MCP 的 `search_documents` 工具已可直接作为 specialist 的工具接入。
- 阶段三待办：supervisor 分派三 Agent + handoff + step/token 预算 + AutoGen/DeepAgents 对比模块。
  - 2026-12-20 更新：supervisor + 三 Agent + handoff + 预算/超时降级已落地，见 `docs/05-multi-agent.md`；DeepAgents 对比仍为方案（`docs/02-deepagents-comparison-plan.md`）。
- 模型资产：`models/bge-small-zh-v1.5`（92MB，embedding）+ `models/bge-reranker-base`（1.11GB，精排），均从 ModelScope 下载；2026 语料入库后磁盘约 5.5Gi 剩余，继续扩量需清理旧索引或移走报告类公告。
- 可选优化：Query Router 的锚点/阈值可换成语义分类小模型；rerank 候选数 / 阈值可调。

---

*本阶段为求职面试项目实现记录，不构成任何投资建议。语料规模数据来自公开数据集页面（截至 2026-12）。*
