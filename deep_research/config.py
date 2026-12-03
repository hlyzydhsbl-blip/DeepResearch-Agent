import os
import re
from pathlib import Path
from typing import Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_local_env(env_path: Optional[Path] = None) -> None:
    path = env_path or PROJECT_ROOT / ".env"
    if not path.is_file():
        return

    with path.open("r", encoding="utf-8") as env_file:
        for line_number, line in enumerate(env_file, start=1):
            entry = line.strip()
            if not entry or entry.startswith("#"):
                continue
            if "=" not in entry:
                raise ValueError(f"{path}:{line_number} 配置格式错误，应为 NAME=VALUE。")

            name, value = entry.split("=", 1)
            name = name.strip()
            value = value.strip()
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise ValueError(f"{path}:{line_number} 环境变量名称无效。")
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            os.environ.setdefault(name, value)


def resolve_llm_connection(
    provider: str,
    base_url: str = "",
    api_key_env: str = "",
) -> Tuple[str, str]:
    if provider == "local":
        default_url = "http://localhost:11434/v1"
        configured_url = os.environ.get("LOCAL_LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        default_key_env = "LOCAL_LLM_API_KEY"
        fallback_key = "ollama"
    elif provider == "server":
        default_url = ""
        configured_url = os.environ.get("SERVER_LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        default_key_env = "SERVER_LLM_API_KEY"
        fallback_key = "ollama"
    elif provider == "api":
        default_url = "https://api.openai.com/v1"
        configured_url = os.environ.get("API_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        default_key_env = os.environ.get("API_KEY_ENV", "").strip() or "OPENAI_API_KEY"
        fallback_key = ""
    else:
        raise ValueError(f"不支持的模型来源：{provider}")

    resolved_url = base_url or configured_url or default_url
    if not resolved_url:
        raise ValueError(
            "选择 server 时必须通过 --base-url 或 SERVER_LLM_BASE_URL 配置服务器接口地址。"
        )

    key_env = api_key_env or default_key_env
    api_key = os.environ.get(key_env, "")
    if not api_key and (provider == "api" or api_key_env):
        raise ValueError(f"未设置密钥环境变量 {key_env}；请勿将 API 密钥直接写入命令行。")

    return resolved_url, api_key or fallback_key
