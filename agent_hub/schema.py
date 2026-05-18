"""AgentCore 标准化数据模型。

所有模型基于 Pydantic v2，与 LangChain v1.0+ 消息类型互通。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field


class AgentRequest(BaseModel):
    """Agent 输入请求。"""

    user_input: str = Field(..., description="用户输入的文本")
    session_id: str | None = Field(default=None, description="会话 ID，用于记忆关联")
    metadata: dict[str, Any] = Field(default_factory=dict, description="附加元数据")

    def to_langchain_message(self) -> HumanMessage:
        """转换为 LangChain HumanMessage。"""
        return HumanMessage(content=self.user_input)


class ToolCallRecord(BaseModel):
    """单次工具调用记录。"""

    tool_name: str
    tool_input: dict[str, Any]
    tool_output: str | None = None
    timestamp: datetime = Field(default_factory=datetime.now)


class AgentResponse(BaseModel):
    """Agent 输出响应。"""

    content: str = Field(..., description="最终回复文本")
    messages: list[dict[str, Any]] = Field(
        default_factory=list, description="完整对话历史（LangChain 消息序列化格式）"
    )
    tool_calls: list[ToolCallRecord] = Field(
        default_factory=list, description="本次请求涉及的工具调用"
    )
    token_usage: dict[str, int] = Field(
        default_factory=dict, description="token 用量统计"
    )
    session_id: str | None = None
    finish_reason: str | None = None

    @classmethod
    def from_langchain_result(cls, result: dict[str, Any], session_id: str | None = None) -> "AgentResponse":
        """从 LangChain agent.invoke() 的返回结果构造 AgentResponse。"""
        messages = result.get("messages", [])
        serialized_messages = []
        tool_calls: list[ToolCallRecord] = []
        final_content = ""
        token_usage: dict[str, int] = {}

        for msg in messages:
            if isinstance(msg, BaseMessage):
                serialized = {
                    "role": msg.__class__.__name__,
                    "content": _safe_get_content(msg),
                }
                # 提取工具调用
                if isinstance(msg, AIMessage) and msg.tool_calls:
                    for tc in msg.tool_calls:
                        tool_calls.append(
                            ToolCallRecord(
                                tool_name=tc.get("name", "unknown"),
                                tool_input=tc.get("args", {}),
                            )
                        )
                # 提取 token 用量
                if hasattr(msg, "response_metadata"):
                    usage = msg.response_metadata.get("token_usage", {})
                    if usage:
                        token_usage = {
                            "input": usage.get("input_tokens", 0),
                            "output": usage.get("output_tokens", 0),
                            "total": usage.get("total_tokens", 0),
                        }
                serialized_messages.append(serialized)

        # 最后一条 AI 消息的内容作为最终回复
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                final_content = _safe_get_content(msg)
                break

        # 为工具调用匹配输出
        _resolve_tool_outputs(tool_calls, messages)

        return cls(
            content=final_content,
            messages=serialized_messages,
            tool_calls=tool_calls,
            token_usage=token_usage,
            session_id=session_id,
        )


def _safe_get_content(msg: BaseMessage) -> str:
    """安全提取消息文本内容（兼容 content 为 str 或 list 的情况）。"""
    content = msg.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", "") or str(block))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(content)


def _resolve_tool_outputs(tool_calls: list[ToolCallRecord], messages: list[BaseMessage]) -> None:
    """将 ToolMessage 的输出关联到对应的 ToolCallRecord。"""
    tool_msg_map: dict[str, str] = {}
    for msg in messages:
        if isinstance(msg, ToolMessage):
            tool_msg_map[msg.tool_call_id] = _safe_get_content(msg)

    for tc in tool_calls:
        # 按名称或 tool_call_id 匹配
        for tid, output in tool_msg_map.items():
            if tc.tool_name in tid or tid.endswith(tc.tool_name):
                tc.tool_output = output
                break
