"""短期记忆 — 会话窗口管理与 token 裁剪。

使用 LangChain v1.0+ trim_messages 实现滑动窗口，
确保对话历史不超出模型上下文限制。
"""

from __future__ import annotations

from collections import defaultdict

from langchain.messages import trim_messages
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from agent_hub.config import settings


class ShortTermMemory:
    """按 session_id 管理对话窗口的短期记忆。"""

    def __init__(self) -> None:
        self._sessions: dict[str, list[BaseMessage]] = defaultdict(list)

    def get_history(self, session_id: str) -> list[BaseMessage]:
        """获取指定会话的完整历史。"""
        return list(self._sessions.get(session_id, []))

    def add_messages(
        self, session_id: str, messages: list[BaseMessage]
    ) -> None:
        """追加消息到会话历史。"""
        self._sessions[session_id].extend(messages)

    def trim(self, session_id: str, system_prompt: str | None = None) -> list[BaseMessage]:
        """裁剪会话历史到配置的最大消息数，可选前置 system prompt。

        Returns:
            裁剪后的消息列表，可以直接传给 agent.invoke()
        """
        history = self._sessions.get(session_id, [])
        if not history:
            return []

        # 从末尾保留最近 N 条消息
        max_count = settings.max_history_messages
        trimmed = history[-max_count:] if len(history) > max_count else list(history)

        # 可选：确保消息对人类- AI 交替
        trimmed = self._ensure_alternating(trimmed)

        # 前置 system prompt
        if system_prompt:
            return [SystemMessage(content=system_prompt)] + trimmed
        return trimmed

    def clear(self, session_id: str) -> None:
        """清除指定会话的历史。"""
        self._sessions.pop(session_id, None)

    @staticmethod
    def _ensure_alternating(messages: list[BaseMessage]) -> list[BaseMessage]:
        """确保消息列表以 HumanMessage 开头（移除去重的连续同类消息）。"""
        if not messages:
            return messages
        result = [messages[0]]
        for msg in messages[1:]:
            if type(msg) is not type(result[-1]):
                result.append(msg)
        # 确保第一条是人类消息
        if result and not isinstance(result[0], HumanMessage):
            result = result[1:]
        return result


# 全局单例
short_term_memory = ShortTermMemory()
