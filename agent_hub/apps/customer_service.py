"""AI 客服应用 — 集成多智能体 + 结构化路由 + 长短期记忆。

使用方式:
    cs = CustomerServiceApp()
    response = cs.chat("我想退货")
    # 或流式
    for event in cs.stream_chat("我的订单在哪里？"):
        ...
"""

from __future__ import annotations

from agent_hub import Agent
from agent_hub.apps.persona import Persona
from agent_hub.multi_agent import MultiAgentOrchestrator
from agent_hub.streaming import StreamEvent


class CustomerServiceApp:
    """AI 客服应用。

    集成:
    - MultiAgentOrchestrator: Supervisor → FAQ/Complaint/General/Chitchat Worker
    - Agent (带 MemoryManager): 长短期记忆
    - Persona: 角色人设
    - StructuredModel: 意图分析

    特点:
    - 自动识别投诉并升级处理
    - 记忆用户历史，提供个性化服务
    - 支持同步和流式两种模式
    """

    def __init__(self, persona: Persona | None = None) -> None:
        self.persona = persona or Persona.premade("customer_service")
        self._orchestrator = MultiAgentOrchestrator()
        self._agent = Agent(
            enable_structured_routing=True,
            middleware_profile="production",
        )

    def chat(self, user_input: str, session_id: str | None = None) -> str:
        """同步对话接口。

        流程:
            1. Agent.analyze() 进行意图分类 + 情感分析
            2. 如果是复杂请求 → MultiAgentOrchestrator 路由到专业 Worker
            3. 如果是简单对话 → Agent.run() 直接处理
            4. 注入角色人设和记忆上下文

        Args:
            user_input: 用户输入
            session_id: 会话 ID（用于记忆关联）

        Returns:
            AI 回复文本
        """
        sid = session_id or "default"

        # 结构化分析
        route_result = self._agent.analyze(user_input)

        # 根据优先级和意图选择处理路径
        if route_result.analysis.needs_escalation or route_result.analysis.priority.value in ("high", "critical"):
            # 复杂/紧急请求：使用多智能体编排
            raw_response = self._orchestrator.run(user_input)
            # 注入角色人设包装
            final = self._wrap_with_persona(user_input, raw_response)
        else:
            # 常规请求：使用 Agent 直接处理
            response = self._agent.run(user_input, session_id=sid)
            final = response.content

        return final

    def stream_chat(
        self, user_input: str, session_id: str | None = None
    ) -> list[StreamEvent]:
        """流式对话接口。"""
        return self._agent.stream(user_input, session_id)

    def analyze(self, user_input: str):
        """分析用户消息（调试用）。"""
        return self._agent.analyze(user_input)

    def _wrap_with_persona(self, user_input: str, worker_response: str) -> str:
        """将 Worker 回复包装为角色人设风格（简单实现）。"""
        # 如果 Worker 回复已经很长，直接返回
        if len(worker_response) > 100:
            return worker_response
        # 否则通过 Agent 润色
        prompt = (
            f"以下是一个客服回复，请用 {self.persona.name} 的语气和风格改写，但保留所有关键信息:\n\n"
            f"原始回复: {worker_response}\n\n"
            f"用户原话: {user_input}"
        )
        response = self._agent.run(prompt)
        return response.content
