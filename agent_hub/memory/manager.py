"""记忆管理器 — 协调短期/长期记忆，提供 Agent 集成接口。

职责：
- 管理 LangGraph MemorySaver（checkpoint 持久化）
- 协调 ShortTermMemory（窗口管理）和 LongTermMemory（摘要/画像）
- 在 Agent 调用前后执行记忆的读取和更新
"""

from __future__ import annotations

from typing import Any

from langchain.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.memory import MemorySaver

from agent_hub.config import settings
from agent_hub.memory.long_term import LongTermMemory
from agent_hub.memory.short_term import ShortTermMemory


class MemoryManager:
    """统一记忆管理器。

    使用方式:
        manager = MemoryManager(model)
        # 传入 create_agent
        agent = create_agent(..., checkpointer=manager.checkpointer)
        # 每次调用前获取 config
        config = manager.get_runnable_config(session_id)
        # 调用前准备上下文
        context = manager.before_invoke(session_id, user_message)
        # 调用后更新记忆
        manager.after_invoke(session_id, all_messages)
    """

    def __init__(self, model: BaseChatModel) -> None:
        self.checkpointer = MemorySaver()
        self.short_term = ShortTermMemory()
        self.long_term = LongTermMemory(model)

    # ── Runnable 配置 ──────────────────────────

    def get_runnable_config(self, session_id: str) -> dict[str, Any]:
        """获取传给 agent.invoke() 的 config（包含 thread_id）。"""
        return {"configurable": {"thread_id": session_id}}

    # ── Agent 调用前后钩子 ──────────────────────

    def before_invoke(
        self, session_id: str
    ) -> str:
        """Agent 调用前：返回需要注入的长期记忆上下文文本。

        如果不为空，调用方应将此文本追加到 system prompt 中。
        """
        parts: list[str] = []

        summary = self.long_term.get_summary(session_id)
        if summary:
            parts.append(f"[对话历史摘要]\n{summary}")

        profile = self.long_term.get_user_profile(session_id)
        if profile:
            profile_text = _format_profile(profile)
            if profile_text:
                parts.append(f"[用户画像]\n{profile_text}")

        return "\n\n".join(parts) if parts else ""

    def after_invoke(
        self,
        session_id: str,
        messages: list[BaseMessage],
    ) -> None:
        """Agent 调用后：更新短期和长期记忆。

        Args:
            session_id: 会话 ID
            messages: 本轮完整的消息列表
        """
        # 更新短期记忆
        self.short_term.add_messages(session_id, messages)

        # 每轮提取用户画像
        self.long_term.extract_user_facts(session_id, messages)

        # 消息溢出时触发摘要（裁剪旧消息送去压缩）
        history = self.short_term.get_history(session_id)
        if len(history) > settings.max_history_messages:
            overflow = history[: -settings.max_history_messages]
            if overflow:
                self.long_term.summarize(session_id, overflow)


def _format_profile(profile: dict[str, Any]) -> str:
    """格式化用户画像为文本。"""
    lines: list[str] = []
    if profile.get("name"):
        lines.append(f"- 称呼: {profile['name']}")
    if profile.get("preferences"):
        lines.append(f"- 偏好: {', '.join(profile['preferences'])}")
    if profile.get("facts"):
        for fact in profile["facts"]:
            lines.append(f"- {fact}")
    if profile.get("pending_issues"):
        lines.append(f"- 待处理: {', '.join(profile['pending_issues'])}")
    return "\n".join(lines)
