"""配置真 LLM Judge 的 .env（交互式 / 命令行两种用法）。

只做一件事：把 JUDGE_* 配置写进项目根 .env，不改其他任何配置。
key 用 getpass 隐藏输入（不回显、不进 shell history），写盘后仅脱敏显示。

用法：
    # 交互式（推荐，key 不进命令行历史）
    .venv/bin/python scripts/setup_judge_env.py

    # 非交互（适合自动化；注意 key 会留在 shell 历史）
    .venv/bin/python scripts/setup_judge_env.py --provider deepseek --api-key sk-xxxx

支持的厂商（OpenAI 兼容协议，只换 base_url + model）：
    deepseek / qwen(通义) / kimi / openai / custom
"""
from __future__ import annotations

import argparse
import getpass
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / ".env"
EXAMPLE_PATH = ROOT / ".env.example"

# 厂商预设：base_url 留空表示走 OpenAI 官方端点
PRESETS: dict[str, dict[str, str]] = {
    "deepseek": {"base_url": "https://api.deepseek.com", "model": "deepseek-chat"},
    "qwen": {"base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen-plus"},
    "kimi": {"base_url": "https://api.moonshot.cn/v1", "model": "moonshot-v1-8k"},
    "openai": {"base_url": "", "model": "gpt-4o-mini"},
}


def mask(key: str) -> str:
    """脱敏：只保留前 3 + 后 4 位。"""
    if len(key) <= 7:
        return "*" * len(key)
    return f"{key[:3]}{'*' * (len(key) - 7)}{key[-4:]}"


def upsert_env(path: Path, updates: dict[str, str]) -> None:
    """增量更新 .env：保留已有行/注释，只替换或追加指定的 KEY=。"""
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
    elif EXAMPLE_PATH.exists():
        # 首次运行：以 .env.example 为基底，保留全部注释与默认项
        lines = EXAMPLE_PATH.read_text(encoding="utf-8").splitlines()
    else:
        lines = []

    out: list[str] = []
    seen: set[str] = set()
    for line in lines:
        replaced = False
        for key, value in updates.items():
            # 匹配可选前导空白的 KEY = ...（含被注释掉的 # KEY= 不处理，避免误改说明行）
            if re.match(rf"^\s*{re.escape(key)}\s*=", line):
                out.append(f"{key}={value}")
                seen.add(key)
                replaced = True
                break
        if not replaced:
            out.append(line)

    # 未出现的键追加到末尾（前面留一个换行分隔）
    missing = [(k, v) for k, v in updates.items() if k not in seen]
    if missing:
        if out and out[-1].strip():
            out.append("")
        out.append("# ===== 真 LLM Judge（由 scripts/setup_judge_env.py 写入）=====")
        for key, value in missing:
            out.append(f"{key}={value}")

    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def interactive_provider() -> tuple[str, dict[str, str]]:
    print("选择 Judge 使用的模型厂商：")
    opts = list(PRESETS) + ["custom"]
    labels = ["DeepSeek", "通义千问", "Kimi", "OpenAI 官方", "自定义 base_url + model"]
    for i, (key, label) in enumerate(zip(opts, labels), 1):
        print(f"  {i}. {label}  [{key}]")
    while True:
        choice = input("请输入序号 (1-5，默认 1): ").strip() or "1"
        if choice.isdigit() and 1 <= int(choice) <= len(opts):
            provider = opts[int(choice) - 1]
            break
        print("  无效输入，请重新选择。")

    if provider == "custom":
        base_url = input("  base_url（OpenAI 兼容端点）: ").strip()
        model = input("  model 名称: ").strip()
        preset = {"base_url": base_url, "model": model}
    else:
        preset = PRESETS[provider]
        print(f"  已选 {provider}: base_url={preset['base_url'] or '(OpenAI官方)'} model={preset['model']}")
        override = input(f"  修改 model？(回车保留 {preset['model']}): ").strip()
        if override:
            preset = {**preset, "model": override}
    return provider, preset


def main() -> None:
    ap = argparse.ArgumentParser(description="把真 LLM Judge 配置写入 .env")
    ap.add_argument("--provider", choices=list(PRESETS) + ["custom"], help="厂商，省略则交互式选择")
    ap.add_argument("--api-key", help="API key；省略则交互式隐藏输入")
    ap.add_argument("--base-url", help="custom 厂商的 base_url")
    ap.add_argument("--model", help="覆盖默认 model")
    args = ap.parse_args()

    if args.provider:
        provider = args.provider
        preset = PRESETS.get(provider, {"base_url": args.base_url or "", "model": args.model or ""})
        if provider == "custom":
            if not args.base_url or not args.model:
                ap.error("custom 厂商需提供 --base-url 和 --model")
        if args.model:
            preset = {**preset, "model": args.model}
    else:
        provider, preset = interactive_provider()

    api_key = args.api_key or getpass.getpass("粘贴 API key（输入不显示）: ").strip()
    if not api_key:
        print("错误：API key 不能为空。", file=sys.stderr)
        sys.exit(1)

    updates = {
        "JUDGE_ENABLED": "true",
        "JUDGE_BASE_URL": preset["base_url"],
        "JUDGE_API_KEY": api_key,
        "JUDGE_MODEL": preset["model"],
    }
    upsert_env(ENV_PATH, updates)

    # 校验：读回确认写入正确（仅比对，不打印明文）
    content = ENV_PATH.read_text(encoding="utf-8")
    ok = all(f"{k}={v}" in content for k, v in updates.items())
    if not ok:
        print("错误：写入校验失败，请检查 .env。", file=sys.stderr)
        sys.exit(1)

    print(f"\n✓ 已写入 {ENV_PATH}")
    print(f"  provider   : {provider}")
    print(f"  base_url   : {preset['base_url'] or '(OpenAI官方)'}")
    print(f"  model      : {preset['model']}")
    print(f"  api_key    : {mask(api_key)}  （已隐藏）")
    print("\n接下来跑真评测：")
    print("  .venv/bin/python eval/evaluate.py --split test")
    print("  .venv/bin/python eval/eval_finqa.py --n 50")
    print("\n提示：.env 已在 .gitignore 中，不会被提交。")


if __name__ == "__main__":
    main()
