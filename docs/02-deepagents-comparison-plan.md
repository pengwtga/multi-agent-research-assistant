# DeepAgents 对比模块实现方案

> 定位：不是主流程的替代，而是**附录级对比实现**。目的是面试时能讲清"我为什么选手写 LangGraph，以及什么场景该用 DeepAgents"——展示技术判断力，而非引入运行时依赖。
> 状态：方案阶段，尚未实现。基于 LangChain 官方文档（docs.langchain.com/oss/python/deepagents，2026-12 查证）。

## 1. 目标与边界

用 `create_deep_agent` 复刻投研助手的核心能力，与主流程形成对照：

| 维度 | 主流程（手写 LangGraph） | 对比模块（DeepAgents） |
|---|---|---|
| 规划 | plan 节点显式拆 3 个子任务 | 内置规划工具自动拆解 |
| 多 Agent | supervisor 分派 + 自定义消息协议 | `subagents` 参数 + `task` 委派 |
| 文件系统 | 无（阶段四才做证据存储） | 内置虚拟文件系统（StateBackend） |
| 审核回边 | 手写条件边 + 限次 | middleware 拦截 / interrupt_on |
| 确定性 | 高（Fake 模型可复现） | 中（模型自主决策轨迹不固定） |

## 2. 目录位置

放在 `experiments/` 下，与主干代码隔离，不进 `src/`：

```
experiments/
├── deepagents_version.py    # 对比实现主文件
├── tools.py                 # 复用的领域工具（假数据/检索桩）
└── README.md                # 如何运行 + 与手写版的对比说明
```

依赖用可选组，不污染主环境：

```toml
[project.optional-dependencies]
compare = ["deepagents>=0.7"]
```

运行：`uv sync --extra compare` → `uv run python experiments/deepagents_version.py`

## 3. 核心实现（基于官方 API）

### 3.1 定义领域工具（复用 Fake，保证可比性）

```python
from langchain.tools import tool

@tool
def get_fund_data(query: str) -> str:
    """取基金数据：返回模拟的财务/行情数据"""
    return f"【数据】模拟结果：{query}"

@tool
def search_research(query: str) -> str:
    """检索研报：返回模拟的研报摘要"""
    return f"【研报】模拟结果：{query}"
```

### 3.2 定义三个 subagent（官方 SubAgent 字典格式）

```python
data_agent = {
    "name": "data-agent",
    "description": "负责获取基金财务与行情数据",
    "system_prompt": "你是数据专员，只调用 get_fund_data 取数，不要编造数字。",
    "tools": [get_fund_data],
}
research_agent = {
    "name": "research-agent",
    "description": "负责检索研报与公告",
    "system_prompt": "你是研报分析师，用 search_research 检索，回答要标注来源。",
    "tools": [search_research],
}
analysis_agent = {
    "name": "analysis-agent",
    "description": "负责整合数据与分析",
    "system_prompt": "你是投研分析师，基于已有材料做综合分析。",
    "tools": [],
}
```

### 3.3 组装 Deep Agent

```python
from deepagents import create_deep_agent

agent = create_deep_agent(
    model="openai:gpt-4o-mini",       # 或 Fake 模型（见 3.5）
    tools=[get_fund_data, search_research],
    subagents=[data_agent, research_agent, analysis_agent],
    system_prompt="你是投研助手。先拆解任务，委派给合适的专员，汇总后给出带引用的报告。",
)
result = agent.invoke({"messages": [{"role": "user", "content": "分析某基金的风险敞口"}]})
```

官方提供的关键参数（可直接用）：
- `subagents=`：子 Agent 列表，支持 `name/description/system_prompt/tools/model`
- `middleware=`：注入确定性步骤（如审核、日志），用 `@wrap_tool_call` 拦截工具调用
- `interrupt_on={"tool_name": True}`：指定工具调用前暂停人工批准（HITL）
- `backend=`：文件系统后端，默认 `StateBackend`（内存）
- `checkpointer=`、`store=`：接 LangGraph 的持久化
- `state_schema=`、`response_format=`：自定义状态与结构化输出
- MCP：`from langchain.mcp import MCPAdapter`，`adapter.list_tools()` 后传入 `tools=`

### 3.4 加一个自定义 middleware 做审计（体现"可控性"差异）

```python
from langchain.agents.middleware import wrap_tool_call

@wrap_tool_call
def audit_tool_calls(request, handler):
    print(f"[audit] calling {request.name}")
    return handler(request)

agent = create_deep_agent(..., middleware=[audit_tool_calls])
```

注意官方警告：middleware 实例不要在初始化后改属性（并发 race condition），跨 hook 状态写入 graph state。

### 3.5 模型选择：Fake 还是真模型

- 官方 `create_deep_agent` 的 model 支持任何 tool-calling 模型。
- DeepAgents 的规划/委派是**模型自主决策**，用 Fake 模型会导致规划轨迹不自然。
- 方案：对比模块用真模型（gpt-4o-mini / 便宜模型）或 `ollama` 本地模型；如果不想接 key，可用 LangChain 的 `FakeListChatModel` 但需预置多轮回复，仅演示结构。

## 4. 对比维度与评测（面试讲稿素材）

跑完后整理一张对比表（写入 experiments/README.md）：

| 对比项 | 手写 LangGraph | DeepAgents |
|---|---|---|
| 代码量 | ~200 行（5 节点+路由） | ~50 行（配置式） |
| 规划可控性 | 完全可控，显式 3 子任务 | 模型自主，可能拆 1-5 个 |
| 审核回边 | 精确限次、无死循环 | 需 middleware 或 interrupt_on 定制 |
| 轨迹可复现 | Fake 模型 100% 可复现 | 真模型每次不同 |
| 扩展成本 | 加节点即可 | 加 subagent/工具即可 |
| 适用场景 | 确定性、强可控、可审计 | 探索式、长任务、上下文管理 |

## 5. 风险与注意事项

- **版本变动快**：DeepAgents 2025-07 发布，API 迭代频繁（如 `write_todos` 参数在定制文档中未明确列出，实际为内置规划工具）；实现时以安装版本的官方文档为准。
- **不进主干依赖**：用 `optional-dependencies.compare`，避免面试环境装一堆用不到的包。
- **安全模型**：官方明确 DeepAgents 是 "trust the LLM" 模型，边界要在工具/沙箱层强制，不能指望模型自律——这点正好呼应主方案第 10 节的"提示注入防护"，面试可对比讲。
- **AutoGen 已归档**：目标 JD 里若写 AutoGen，面试要主动说明它已进维护模式、继任者是 Microsoft Agent Framework——见 AutoGen 说明文档。

## 6. 实施时机

放在**阶段三（多 Agent 编排）之后**做，因为那时已理解 supervisor/handoff，对比才有意义。预计 1-2 天。

---

*本方案为求职面试作品设计，不构成任何投资建议。API 细节以 LangChain 官方文档最新版本为准。*
