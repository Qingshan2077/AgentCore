"""结构化输出模块 — LangChain v1.0+ with_structured_output。

提供:
- StructuredModel: 带重试的类型安全结构化生成
- MultiAnalyzer: 多维度并行分析（意图 + 情感 + 实体）
- IntentRouter: 基于结构化分析的智能路由
- create_structured_agent: 结构化输出 ReAct Agent
"""

from agent_hub.structured.intent_router import IntentRouter, RouteResult
from agent_hub.structured.parser import (
    MultiAnalyzer,
    StructuredModel,
    create_structured_agent,
)

__all__ = [
    "IntentRouter",
    "MultiAnalyzer",
    "RouteResult",
    "StructuredModel",
    "create_structured_agent",
]
