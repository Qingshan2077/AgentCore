"""AgentCore — 基于 LangChain v1.0+ 的 AI Agent 框架。

特性:
- ReAct 推理 (create_agent)
- 工具调用 (@tool + BaseTool 反射)
- 长短期记忆 (MemorySaver + LLM 摘要 + 用户画像)
- 流媒体输出 (astream_events)
- 标准化响应 (AgentRequest/AgentResponse)
"""

from agent_hub.agent import Agent
from agent_hub.config import Settings, settings
from agent_hub.memory import MemoryManager
from agent_hub.schema import AgentRequest, AgentResponse
from agent_hub.Tools import AgentTools

__all__ = [
    "Agent",
    "AgentTools",
    "AgentRequest",
    "AgentResponse",
    "MemoryManager",
    "Settings",
    "settings",
]
