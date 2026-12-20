"""集中配置：所有环境变量经 pydantic-settings 校验，禁止在代码中硬编码。"""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置。字段与 .env.example 一一对应。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # 应用
    app_env: str = "dev"
    log_level: str = "INFO"

    # LLM：阶段一固定 fake，后续可切 openai
    llm_provider: str = "fake"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # ===== 评测 Judge：真 LLM（OpenAI 兼容协议，DeepSeek/通义/Kimi 均可）=====
    # 独立于编排用的 llm_provider，评测 judge 单独开关，避免污染阶段一 fake 设定。
    # base_url 留空时用 OpenAI 官方；国产模型填各自兼容端点即可，无需改代码。
    judge_enabled: bool = False
    judge_base_url: str = ""            # 例：https://api.deepseek.com / https://dashscope.aliyuncs.com/compatible-mode/v1
    judge_api_key: str = ""
    judge_model: str = "deepseek-chat"
    judge_temperature: float = 0.0
    judge_max_tokens: int = 512
    judge_timeout_seconds: float = 60.0
    judge_max_retries: int = 2

    # Trace：阶段一仅埋点不启用
    langchain_tracing_v2: bool = False
    langchain_project: str = "multi-agent-research-assistant"
    langchain_api_key: str = ""

    # 编排约束
    max_retries: int = 2
    node_timeout_seconds: int = 10

    # ===== 阶段三：supervisor 多 Agent 防跑飞约束 =====
    multi_agent_step_limit: int = 6       # 全局 specialist 步数上限（含重试）
    multi_agent_token_budget: int = 4000  # 全局 token 预算（字符近似估算）
    agent_timeout_seconds: float = 30.0   # 单个 specialist 超时（秒）；含本地模型冷启动余量
    max_agent_retries: int = 1            # 单个子任务失败后的最大重试次数

    # ===== 阶段四：持久化 checkpointer + 人工介入 + 幂等 =====
    # postgres=PostgresSaver（跨进程断点续跑，与 pgvector 同实例、独立 schema）；memory=MemorySaver
    checkpoint_backend: str = "postgres"
    checkpoint_schema: str = "agent_runtime"
    pg_pool_max_size: int = 5
    pg_connect_timeout_seconds: float = 3.0
    human_approval_required: bool = True   # supervisor 图交付前是否必须人工确认（degraded 时强制确认）
    max_review_retries: int = 1            # supervisor 图人工退回重做的最大轮数
    idempotency_backend: str = "postgres"  # postgres=持久幂等账本；memory=进程内（单测/降级）
    idempotency_lease_seconds: int = 120   # running 幂等锁租约；超时视为执行方崩溃，可被重新抢占

    # ===== 阶段二：向量库（pgvector）=====
    pg_host: str = "localhost"
    pg_port: int = 5432
    pg_database: str = "research"
    pg_user: str = "research"
    pg_password: str = "research"
    pg_table: str = "document_chunks"

    # ===== 阶段二：Embedding =====
    # local = sentence-transformers 本地模型；hash = 轻量桩（无需 torch，跑通链路用）
    embedding_provider: str = "local"
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_dim: int = 512
    embedding_device: str = "cpu"

    # ===== 阶段二：检索 =====
    chunk_size: int = 500
    chunk_overlap: int = 80
    top_k: int = 5
    candidate_k: int = 20          # 混合召回候选数，rerank 后取 top_k
    bm25_enabled: bool = True
    rerank_enabled: bool = True    # 出口精排：bge-reranker cross-encoder 重排
    rerank_model: str = "BAAI/bge-reranker-base"
    rerank_threshold: float = 0.5  # reranker 概率阈值（已 sigmoid，0-1），低于视为不相关
    min_relevance_score: float = 0.5  # 向量余弦阈值（无 rerank 时的兜底判据）

    # ===== Query Routing（入口质量关卡）=====
    routing_enabled: bool = True
    # query 与领域锚点的最大余弦相似度低于此值 -> 判为 out_of_scope 直接拒答
    routing_threshold: float = 0.45

    # ===== 阶段二：MCP =====
    mcp_transport: str = "stdio"   # stdio / sse
    mcp_sse_host: str = "0.0.0.0"
    mcp_sse_port: int = 8000

    # 数据目录
    data_dir: str = "data"

    @property
    def is_fake_llm(self) -> bool:
        return self.llm_provider.lower() == "fake"

    @property
    def judge_configured(self) -> bool:
        """真 LLM judge 是否可用：显式开启 + 有 key。base_url 可空（走 OpenAI 官方）。"""
        return self.judge_enabled and bool(self.judge_api_key.strip())

    @property
    def pg_dsn(self) -> str:
        return (
            f"postgresql://{self.pg_user}:{self.pg_password}"
            f"@{self.pg_host}:{self.pg_port}/{self.pg_database}"
        )


@lru_cache
def get_settings() -> Settings:
    """单例配置，避免每次实例化重复读文件。测试可用 cache_clear 重置。"""
    return Settings()
