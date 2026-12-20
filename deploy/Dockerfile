# 面试项目应用镜像：Python 3.12 + uv
FROM python:3.12-slim

WORKDIR /app

# 安装 uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# 先复制依赖清单，利用层缓存
COPY pyproject.toml uv.lock README.md ./
COPY src ./src

# 安装基础依赖（含 torch，CPU 版由 PyPI 自动选择 linux wheel）
RUN uv sync --frozen --extra rag-local --no-install-project

COPY . .

ENV PYTHONPATH=/app
ENV PATH="/app/.venv/bin:$PATH"
ENV PG_HOST=pgvector

CMD ["python", "-m", "src.rag_demo"]
