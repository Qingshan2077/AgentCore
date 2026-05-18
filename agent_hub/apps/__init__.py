"""应用层 — 可用的 AI 应用。

- CustomerServiceApp: AI 客服（多智能体 + 结构化路由 + 记忆）
- AIPetApp: AI 电子宠物（角色扮演 + 情感共鸣 + 陪伴）
- Persona: 角色人设系统（预设 + 自定义）
"""

from agent_hub.apps.customer_service import CustomerServiceApp
from agent_hub.apps.persona import Persona, SpeakingStyle
from agent_hub.apps.pet import AIPetApp

__all__ = [
    "AIPetApp",
    "CustomerServiceApp",
    "Persona",
    "SpeakingStyle",
]
