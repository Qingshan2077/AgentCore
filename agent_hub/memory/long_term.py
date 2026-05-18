"""长期记忆 — LLM 驱动的对话摘要与用户画像。

使用 LangChain ChatPromptTemplate + LLM 调用实现：
- 对话历史自动摘要
- 用户关键信息（偏好、事实）提取
- 跨会话记忆持久化（内存 + 可选 JSON 文件）
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate

_SUMMARIZE_SYSTEM = """\
逐步压缩对话历史为简洁摘要（不超过 {max_tokens} 字），只保留关键信息：
- 用户的核心需求、问题和偏好
- 已提供的解决方案或重要结论
- 未完待解决的问题
不要包含无关细节或客套话。"""

_SUMMARIZE_USER = "对话历史：\n{conversation}"

_EXTRACT_USER_FACTS_SYSTEM = """\
从以下对话中提取用户的关键信息，以 JSON 格式返回：
{{
  "name": "用户称呼（未知则为 null）",
  "preferences": ["偏好1", "偏好2"],
  "facts": ["重要事实1", "事实2"],
  "pending_issues": ["未解决的问题"]
}}
只返回 JSON，不要其他内容。"""

_EXTRACT_USER_FACTS_USER = "对话历史：\n{conversation}"


class LongTermMemory:
    """LLM 驱动的长期记忆，支持摘要生成和用户画像管理。"""

    def __init__(self, model: BaseChatModel) -> None:
        self._model = model
        self._summaries: dict[str, str] = {}  # session_id → summary
        self._user_profiles: dict[str, dict[str, Any]] = {}  # session_id → profile
        self._storage_path: Path | None = None

    # ── 摘要 ───────────────────────────────────

    def summarize(
        self, session_id: str, messages: list[BaseMessage], max_tokens: int = 500
    ) -> str:
        """对对话历史生成摘要，合并已有摘要实现增量更新。

        Args:
            session_id: 会话 ID
            messages: 需要摘要的新消息（通常是被裁剪掉的部分）
            max_tokens: 摘要最大 token 数

        Returns:
            生成的摘要文本
        """
        existing = self._summaries.get(session_id, "")

        conversation_text = _messages_to_text(messages)
        if not conversation_text.strip():
            return existing

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _SUMMARIZE_SYSTEM),
                ("user", _SUMMARIZE_USER),
            ]
        )

        chain = prompt | self._model
        response = chain.invoke(
            {
                "max_tokens": max_tokens,
                "conversation": (
                    f"已有摘要：{existing}\n\n新对话：{conversation_text}"
                    if existing
                    else conversation_text
                ),
            }
        )

        summary = response.content if isinstance(response.content, str) else str(response.content)
        self._summaries[session_id] = summary
        return summary

    def get_summary(self, session_id: str) -> str | None:
        """获取会话的累积摘要。"""
        return self._summaries.get(session_id)

    # ── 用户画像 ───────────────────────────────

    def extract_user_facts(self, session_id: str, messages: list[BaseMessage]) -> dict[str, Any]:
        """从对话中提取用户关键信息，合并到已有画像。

        Returns:
            更新后的用户画像 dict
        """
        conversation_text = _messages_to_text(messages)
        if not conversation_text.strip():
            return self._user_profiles.get(session_id, {})

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _EXTRACT_USER_FACTS_SYSTEM),
                ("user", _EXTRACT_USER_FACTS_USER),
            ]
        )

        chain = prompt | self._model
        response = chain.invoke({"conversation": conversation_text})
        raw = response.content if isinstance(response.content, str) else str(response.content)

        try:
            new_facts = json.loads(raw)
        except json.JSONDecodeError:
            new_facts = {"preferences": [], "facts": [], "pending_issues": []}

        # 合并到已有画像
        existing = self._user_profiles.get(session_id, {})
        merged = self._merge_profiles(existing, new_facts)
        self._user_profiles[session_id] = merged
        return merged

    def get_user_profile(self, session_id: str) -> dict[str, Any]:
        """获取用户画像。"""
        return self._user_profiles.get(session_id, {})

    # ── 持久化 ─────────────────────────────────

    def save_to_file(self, path: str | Path) -> None:
        """将记忆持久化到 JSON 文件。"""
        self._storage_path = Path(path)
        data = {
            "summaries": self._summaries,
            "profiles": self._user_profiles,
        }
        self._storage_path.parent.mkdir(parents=True, exist_ok=True)
        self._storage_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_from_file(self, path: str | Path) -> None:
        """从 JSON 文件加载记忆。"""
        p = Path(path)
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            self._summaries = data.get("summaries", {})
            self._user_profiles = data.get("profiles", {})

    # ── 私有方法 ────────────────────────────────

    @staticmethod
    def _merge_profiles(
        existing: dict[str, Any], new: dict[str, Any]
    ) -> dict[str, Any]:
        """合并新旧用户画像，去重。"""
        merged: dict[str, Any] = {}

        # name: 新值优先
        merged["name"] = new.get("name") or existing.get("name")

        # 列表字段：合并去重
        for key in ("preferences", "facts", "pending_issues"):
            old_list = existing.get(key, [])
            new_list = new.get(key, [])
            seen = set()
            merged_list = []
            for item in new_list + old_list:
                if item not in seen:
                    seen.add(item)
                    merged_list.append(item)
            merged[key] = merged_list

        return merged


def _messages_to_text(messages: list[BaseMessage]) -> str:
    """将消息列表转换为纯文本，供摘要/提取使用。"""
    lines: list[str] = []
    for msg in messages:
        role = msg.__class__.__name__.replace("Message", "").lower()
        content = msg.content
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = " ".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in content
            )
        else:
            text = str(content)
        if text.strip():
            lines.append(f"[{role}]: {text}")
    return "\n".join(lines)
