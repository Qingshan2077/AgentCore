"""自定义中间件 — 基于 LangChain v1.0+ AgentMiddleware。

LangChain v1.0+ 中间件生命周期:
    before_agent → (before_model → wrap_model_call → after_model) × N
                 → (wrap_tool_call) × N
                 → after_agent

自定义中间件只需继承 AgentMiddleware 并重写关心的钩子。
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Callable

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import (
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from langchain_core.messages import ToolMessage

logger = logging.getLogger(__name__)


class ToolCallLogger(AgentMiddleware):
    """记录所有工具调用的中间件。

    输出格式:
        [Tool] get_weather(city='Beijing') → 200ms
    """

    def __init__(self) -> None:
        super().__init__()
        self._tool_times: dict[str, float] = {}

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage],
    ) -> ToolMessage:
        tool_name = request.tool_call.get("name", "unknown")
        tool_args = request.tool_call.get("args", {})

        start = time.perf_counter()
        result = handler(request)
        elapsed = time.perf_counter() - start

        # 截断过长输出
        output_preview = str(result.content)[:200] if hasattr(result, "content") else str(result)[:200]

        logger.info(
            "[Tool] %s(%s) → %.0fms | %s",
            tool_name,
            _format_args(tool_args),
            elapsed * 1000,
            output_preview,
        )
        return result


class ModelCallLogger(AgentMiddleware):
    """记录模型调用的中间件。

    输出格式:
        [Model] 3 messages, 2 tools → 1.2s | 450 tokens
    """

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        msg_count = len(request.messages)
        tool_count = len(request.tools)

        start = time.perf_counter()
        response = handler(request)
        elapsed = time.perf_counter() - start

        # 提取 token 用量
        token_info = ""
        if hasattr(response, "result"):
            for msg in response.result:
                usage = getattr(msg, "response_metadata", {}).get("token_usage", {})
                if usage:
                    token_info = f" | {usage.get('total_tokens', '?')} tokens"
                    break

        logger.info(
            "[Model] %d msgs, %d tools → %.1fs%s",
            msg_count, tool_count, elapsed, token_info,
        )
        return response


class SensitiveWordGuard(AgentMiddleware):
    """敏感内容过滤中间件。

    在模型输出中检测和替换敏感词汇（如 PII、密钥、身份证号等）。
    使用正则表达式匹配常见敏感模式。
    """

    # 常见敏感信息正则
    _PATTERNS: dict[str, str] = {
        # 中国身份证号
        r"\b\d{17}[\dXx]\b": "[ID_CARD]",
        # 手机号
        r"\b1[3-9]\d{9}\b": "[PHONE]",
        # 邮箱
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b": "[EMAIL]",
        # API 密钥（常见格式）
        r"\b(sk-[A-Za-z0-9]{10,})\b": "[API_KEY]",
    }

    def __init__(self, custom_patterns: dict[str, str] | None = None) -> None:
        super().__init__()
        self._patterns = {**self._PATTERNS, **(custom_patterns or {})}

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        response = handler(request)

        # 过滤响应中的敏感信息
        if hasattr(response, "result"):
            for msg in response.result:
                content = getattr(msg, "content", "")
                if isinstance(content, str):
                    filtered = self._filter(content)
                    if filtered != content:
                        msg.content = filtered
                        logger.warning("[Guard] Filtered sensitive content in model output")

        return response

    def _filter(self, text: str) -> str:
        for pattern, replacement in self._patterns.items():
            text = re.sub(pattern, replacement, text)
        return text


class ResponseTimer(AgentMiddleware):
    """记录完整请求处理时间的中间件。"""

    def __init__(self) -> None:
        super().__init__()
        self._start_time: float = 0.0

    def before_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        self._start_time = time.perf_counter()
        return None

    def after_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        elapsed = time.perf_counter() - self._start_time
        logger.info("[Timer] Agent processing: %.2fs", elapsed)
        return None


# ═══════════════════════════════════════════════
# 辅助函数
# ═══════════════════════════════════════════════

def _format_args(args: dict[str, Any]) -> str:
    """格式化工具参数为简短字符串。"""
    if not args:
        return ""
    parts = []
    for k, v in args.items():
        s = str(v)
        if len(s) > 30:
            s = s[:27] + "..."
        parts.append(f"{k}={s}")
    return ", ".join(parts)
