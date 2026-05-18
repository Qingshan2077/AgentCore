"""AgentCore 全局配置 — Pydantic Settings 自动加载 .env。"""

from __future__ import annotations

import os

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """AgentCore 全局配置，自动从 .env 和环境变量加载。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── 模型 ──
    model_name: str = "deepseek-chat"
    model_temperature: float = 0.5
    model_timeout: int = 300
    model_max_tokens: int = 25000

    # ── API 密钥 ──
    deepseek_api_key: str = ""

    # ── Agent ──
    system_prompt: str = "You are a helpful assistant"

    # ── 记忆 ──
    max_history_messages: int = 20
    enable_long_term_memory: bool = False
    summary_max_tokens: int = 500

    # ── 流媒体 ──
    streaming_enabled: bool = False

    # ── LangSmith 调试追踪 ──
    langsmith_api_key: str = ""
    langsmith_project: str = "AgentCore"
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langsmith_tracing_enabled: bool = False


# 全局单例
settings = Settings()

# ── 密钥注入 os.environ ────────────────────────

if settings.deepseek_api_key:
    os.environ.setdefault("DEEPSEEK_API_KEY", settings.deepseek_api_key)


def setup_langsmith() -> None:
    """配置 LangSmith 调试追踪。

    在 Agent 初始化前调用。如果 .env 中设置了 LANGCHAIN_API_KEY
    和 langsmith_tracing_enabled=True，则启用追踪。

    也可以直接设置环境变量:
        LANGCHAIN_TRACING_V2=true
        LANGCHAIN_API_KEY=ls_...
        LANGCHAIN_PROJECT=AgentCore
    """
    if not settings.langsmith_tracing_enabled:
        return

    if settings.langsmith_api_key:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = settings.langsmith_api_key
        os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project
        if settings.langsmith_endpoint:
            os.environ["LANGCHAIN_ENDPOINT"] = settings.langsmith_endpoint
    else:
        # 检查是否已通过环境变量设置
        if os.environ.get("LANGCHAIN_API_KEY"):
            os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
            os.environ.setdefault("LANGCHAIN_PROJECT", settings.langsmith_project)


def is_langsmith_enabled() -> bool:
    """检查 LangSmith 是否已启用。"""
    return (
        os.environ.get("LANGCHAIN_TRACING_V2") == "true"
        and bool(os.environ.get("LANGCHAIN_API_KEY"))
    )
