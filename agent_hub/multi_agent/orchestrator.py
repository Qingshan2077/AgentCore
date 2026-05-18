"""多智能体编排器 — LangGraph StateGraph 驱动的 Supervisor/Worker 架构。

架构:
    User Input → [Supervisor Agent] → 选择 Worker → [Worker Agent] → 最终回复
                      ↑                    ↓
                      └── 可选：回环确认 ──┘

使用 LangChain v1.0+ 原生模式：
- 每个 Worker Agent 被包装为 tool
- Supervisor 通过 tool calling 自动路由到合适的 Worker
- 利用 create_agent 的 middleware 和 checkpointer
"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain.chat_models import BaseChatModel, init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage

from agent_hub.config import settings
from agent_hub.multi_agent.workers import WORKER_CONFIGS, WorkerPool
from agent_hub.Tools import AgentTools

# ═══════════════════════════════════════════════
# Supervisor 系统提示词
# ═══════════════════════════════════════════════

_SUPERVISOR_PROMPT = """\
You are a Supervisor Agent in a multi-agent customer service system.

Your role is NOT to answer customer questions directly. Instead, you:
1. Analyze the customer's message to understand their needs
2. Route the request to the most appropriate specialist agent using the available tools:
   - `faq_agent`: For product inquiries, order status, shipping, return policies, and factual questions
   - `complaint_agent`: For complaints, frustrations, anger, and negative experiences
   - `general_agent`: For technical support, account issues, and other miscellaneous requests
   - `chitchat_agent`: For casual conversation, greetings, and non-business chat

Rules:
- ALWAYS route to a specialist agent — never answer directly
- If the customer is angry or frustrated, route to `complaint_agent`
- If unclear, route to `general_agent`
- Pass the FULL customer message when calling a worker agent
- After the worker responds, present their response without modification"""


class MultiAgentOrchestrator:
    """多智能体编排器。

    使用方式:
        orch = MultiAgentOrchestrator()
        result = orch.run("I want to return a defective product!")
    """

    def __init__(self, model: BaseChatModel | None = None) -> None:
        self._model = model or init_chat_model(
            settings.model_name,
            temperature=0.3,
            timeout=settings.model_timeout,
            max_tokens=settings.model_max_tokens,
        )
        self._worker_pool = WorkerPool(self._model)
        self._supervisor = self._build_supervisor()

    def run(self, user_input: str) -> str:
        """执行多智能体推理流程。

        Args:
            user_input: 用户输入

        Returns:
            最终回复文本
        """
        result = self._supervisor.invoke(
            {"messages": [HumanMessage(content=user_input)]}
        )
        messages = result.get("messages", [])
        if messages:
            last_msg = messages[-1]
            content = last_msg.content
            return content if isinstance(content, str) else str(content)
        return "抱歉，无法处理您的请求。"

    def _build_supervisor(self):
        """构建 Supervisor Agent，将 Worker 包装为 tool。

        核心技巧：每个 Worker Agent 被封装为 @tool，
        Supervisor 通过 Function Calling 自动选择并调用。
        """
        pool = self._worker_pool

        @tool
        def faq_agent(query: str) -> str:
            """Route to FAQ specialist. Use for: product questions, order status,
            shipping info, return policies, store hours, pricing questions."""
            worker = pool.get("faq")
            result = worker.invoke(
                {"messages": [HumanMessage(content=query)]}
            )
            return _extract_response(result)

        @tool
        def complaint_agent(query: str) -> str:
            """Route to Complaint specialist. Use for: customer complaints,
            frustration, anger, negative feedback, refund demands, bad experiences."""
            worker = pool.get("complaint")
            result = worker.invoke(
                {"messages": [HumanMessage(content=query)]}
            )
            return _extract_response(result)

        @tool
        def general_agent(query: str) -> str:
            """Route to General support. Use for: technical support, account issues,
            miscellaneous requests, or when no other specialist fits."""
            worker = pool.get("general")
            result = worker.invoke(
                {"messages": [HumanMessage(content=query)]}
            )
            return _extract_response(result)

        @tool
        def chitchat_agent(query: str) -> str:
            """Route to Chitchat specialist. Use for: casual conversation,
            greetings, small talk, non-business chat."""
            worker = pool.get("chitchat")
            result = worker.invoke(
                {"messages": [HumanMessage(content=query)]}
            )
            return _extract_response(result)

        return create_agent(
            model=self._model,
            tools=[
                faq_agent,
                complaint_agent,
                general_agent,
                chitchat_agent,
            ],
            system_prompt=_SUPERVISOR_PROMPT,
        )


def _extract_response(result: dict) -> str:
    """从 agent.invoke() 结果中提取最终回复文本。"""
    messages = result.get("messages", [])
    if not messages:
        return "No response from specialist."
    last = messages[-1]
    content = getattr(last, "content", str(last))
    return content if isinstance(content, str) else str(content)
