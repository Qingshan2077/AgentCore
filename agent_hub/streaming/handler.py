"""流式事件处理器 — 封装 LangChain v1.0+ astream_events。

将 Raw astream_events 事件转换为类型化的 StreamEvent，
供前端/CLI 消费。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator


class StreamEventType(Enum):
    TOKEN = "token"            # LLM 逐 token 输出
    THINKING = "thinking"      # 推理/思考内容（DeepSeek-R1 等）
    TOOL_START = "tool_start"  # 工具调用开始
    TOOL_END = "tool_end"      # 工具调用完成
    DONE = "done"              # 最终响应完成
    ERROR = "error"            # 错误


@dataclass
class StreamEvent:
    """流式事件。"""

    event_type: StreamEventType
    content: str = ""
    tool_name: str = ""
    tool_input: dict[str, Any] = field(default_factory=dict)
    tool_output: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class StreamHandler:
    """处理 LangGraph astream_events 并产出 StreamEvent。"""

    # LangChain 事件名 → StreamEventType
    _EVENT_MAP = {
        "on_chat_model_stream": StreamEventType.TOKEN,
        "on_tool_start": StreamEventType.TOOL_START,
        "on_tool_end": StreamEventType.TOOL_END,
    }

    async def process(
        self, astream_events: AsyncIterator[dict[str, Any]]
    ) -> AsyncIterator[StreamEvent]:
        """异步处理流式事件。

        Args:
            astream_events: agent.astream_events() 的返回值

        Yields:
            StreamEvent: 类型化的流式事件
        """
        async for raw in astream_events:
            event = self._convert(raw)
            if event is not None:
                yield event

        # 发送完成信号
        yield StreamEvent(event_type=StreamEventType.DONE)

    def _convert(self, raw: dict[str, Any]) -> StreamEvent | None:
        """将单条 astream_events 原始事件转为 StreamEvent。"""
        event_name = raw.get("event", "")
        stream_type = self._EVENT_MAP.get(event_name)
        if stream_type is None:
            return None

        data = raw.get("data", {})

        if stream_type == StreamEventType.TOKEN:
            chunk = data.get("chunk")
            if chunk is None:
                return None
            content = _extract_chunk_content(chunk)
            if not content:
                return None

            # 区分思考内容和普通输出
            additional_kwargs = getattr(chunk, "additional_kwargs", {}) or {}
            reasoning = additional_kwargs.get("reasoning_content", "")
            if reasoning:
                return StreamEvent(
                    event_type=StreamEventType.THINKING,
                    content=reasoning,
                )

            return StreamEvent(
                event_type=StreamEventType.TOKEN,
                content=content,
            )

        elif stream_type == StreamEventType.TOOL_START:
            tool_name = raw.get("name", "unknown")
            tool_input = data.get("input", {})
            return StreamEvent(
                event_type=StreamEventType.TOOL_START,
                tool_name=tool_name,
                tool_input=tool_input,
            )

        elif stream_type == StreamEventType.TOOL_END:
            tool_name = raw.get("name", "unknown")
            output = data.get("output")
            tool_output = _safe_str(output) if output else ""
            return StreamEvent(
                event_type=StreamEventType.TOOL_END,
                tool_name=tool_name,
                tool_output=tool_output,
            )

        return None


def _extract_chunk_content(chunk: Any) -> str:
    """从 AIMessageChunk 中提取文本内容。"""
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(content) if content else ""


def _safe_str(value: Any) -> str:
    """安全转换为字符串。"""
    if isinstance(value, str):
        return value
    try:
        return str(value)
    except Exception:
        return ""
