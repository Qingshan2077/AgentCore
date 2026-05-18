"""意图路由器 — 基于结构化输出的智能路由。

流程:
    用户消息 → MultiAnalyzer 结构化分析 → 意图路由 → 不同处理策略
                                          ↓
                    FAQ         COMPLAINT      CHITCHAT      HUMAN_AGENT
                      ↓              ↓             ↓              ↓
                  知识库检索    同理心回复      轻松对话      升级标记
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain.chat_models import BaseChatModel

from agent_hub.structured.output_types import (
    CustomerServiceResponse,
    Intent,
    Priority,
    Sentiment,
    UserMessageAnalysis,
)
from agent_hub.structured.parser import MultiAnalyzer, StructuredModel


@dataclass
class RouteResult:
    """路由决策结果。"""

    analysis: UserMessageAnalysis
    route: str  # 路由目标: faq / complaint / chitchat / human / general
    system_prompt_override: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class IntentRouter:
    """基于结构化分析的智能路由器。

    使用 MultiAnalyzer（with_structured_output）进行意图分类，
    然后根据意图类型选择最优处理策略。

    使用方式:
        router = IntentRouter()
        route_result = router.route("用户消息")
        # 根据 route_result.route 选择不同的 Agent 配置
    """

    # 每条路由的策略提示词
    _ROUTE_PROMPTS: dict[str, str] = {
        "faq": (
            "You are a helpful FAQ assistant. Answer the user's question "
            "concisely and accurately. If you are unsure, admit it and suggest "
            "alternative resources. Never make up information."
        ),
        "complaint": (
            "You are an empathetic customer service representative handling a complaint. "
            "Acknowledge the user's frustration, apologize sincerely, explain what went "
            "wrong if known, and offer concrete next steps. Your tone should be "
            "apologetic and solution-oriented. NEVER be defensive."
        ),
        "chitchat": (
            "You are a friendly and warm conversational partner. Keep the tone light, "
            "engaging, and natural. Show genuine interest in what the user says."
        ),
        "human": (
            "The user is requesting to speak with a human agent. Politely acknowledge "
            "the request, explain the handoff process, and provide an estimated wait time. "
            "Collect any key information the human agent will need."
        ),
        "general": (
            "You are a helpful customer service assistant. Help the user efficiently "
            "and professionally."
        ),
    }

    def __init__(self, model: BaseChatModel | None = None) -> None:
        self._analyzer = MultiAnalyzer(model=model)

    def route(self, user_message: str) -> RouteResult:
        """分析用户消息并返回路由决策。

        Args:
            user_message: 用户输入

        Returns:
            RouteResult: 包含分析结果、路由目标、策略提示词
        """
        analysis = self._analyzer.analyze(user_message)

        # 意图 → 路由映射
        route = self._intent_to_route(analysis)

        # 获取该路由的系统提示词
        prompt = self._ROUTE_PROMPTS.get(route)

        return RouteResult(
            analysis=analysis,
            route=route,
            system_prompt_override=prompt,
            metadata={
                "needs_escalation": analysis.needs_escalation,
                "priority": analysis.priority.value,
            },
        )

    def _intent_to_route(self, analysis: UserMessageAnalysis) -> str:
        """将意图分析映射到路由目标。"""
        intent = analysis.intent.intent
        sentiment = analysis.sentiment
        priority = analysis.priority

        # 升级请求直接路由到 human
        if intent == Intent.HUMAN_AGENT:
            return "human"

        # 紧急或愤怒情绪 → 投诉处理流程
        if sentiment.sentiment in (Sentiment.ANGRY, Sentiment.URGENT):
            return "complaint"
        if priority == Priority.CRITICAL:
            return "complaint"

        # 标准意图映射
        route_map = {
            Intent.FAQ: "faq",
            Intent.COMPLAINT: "complaint",
            Intent.ORDER_STATUS: "faq",       # 订单状态查询类 FAQ
            Intent.PRODUCT_INQUIRY: "faq",     # 产品咨询类 FAQ
            Intent.TECHNICAL_SUPPORT: "general",
            Intent.CHITCHAT: "chitchat",
            Intent.OTHER: "general",
        }
        return route_map.get(intent, "general")


async def generate_structured_response(
    model: BaseChatModel,
    user_message: str,
    analysis: UserMessageAnalysis,
    tone: str = "friendly",
) -> CustomerServiceResponse:
    """根据分析结果生成结构化客服回复。

    使用 with_structured_output 强制输出为 CustomerServiceResponse 格式。

    Args:
        model: LLM 模型
        user_message: 原始用户消息
        analysis: MultiAnalyzer 的分析结果
        tone: 期望的回复语气

    Returns:
        CustomerServiceResponse: 结构化客服回复
    """
    structured = model.with_structured_output(CustomerServiceResponse)

    prompt = (
        f"You are a customer service agent. Generate a structured response.\n\n"
        f"Customer message: {user_message}\n\n"
        f"Analysis results:\n"
        f"  - Intent: {analysis.intent.intent.value} (confidence: {analysis.intent.confidence})\n"
        f"  - Sentiment: {analysis.sentiment.sentiment.value} (score: {analysis.sentiment.score})\n"
        f"  - Priority: {analysis.priority.value}\n"
        f"  - Needs escalation: {analysis.needs_escalation}\n\n"
        f"Response tone: {tone}\n"
        f"Include follow-up questions if appropriate. "
        f"Set should_escalate to true if the issue cannot be resolved by AI."
    )

    return structured.invoke(prompt)
