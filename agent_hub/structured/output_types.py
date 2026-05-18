"""结构化输出类型 — 客服/宠物场景的 Pydantic 模型。

所有模型均可用于 with_structured_output() 或 create_agent(response_format=...)，
利用 LLM 原生 JSON Mode / Function Calling 生成结构化数据。
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


# ═══════════════════════════════════════════════
# 枚举定义
# ═══════════════════════════════════════════════

class Intent(str, Enum):
    FAQ = "faq"
    COMPLAINT = "complaint"
    ORDER_STATUS = "order_status"
    PRODUCT_INQUIRY = "product_inquiry"
    TECHNICAL_SUPPORT = "technical_support"
    HUMAN_AGENT = "human_agent"
    CHITCHAT = "chitchat"
    OTHER = "other"


class Sentiment(str, Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"
    ANGRY = "angry"
    URGENT = "urgent"


class Priority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class EscalationReason(str, Enum):
    OUT_OF_SCOPE = "out_of_scope"
    NEEDS_HUMAN = "needs_human"
    LEGAL_CONCERN = "legal_concern"
    TECHNICAL_ISSUE = "technical_issue"
    REFUND_REQUIRED = "refund_required"


# ═══════════════════════════════════════════════
# 结构化输出模型
# ═══════════════════════════════════════════════

class IntentResult(BaseModel):
    """意图分类结果。"""

    intent: Intent = Field(description="用户意图类别")
    confidence: float = Field(ge=0, le=1, description="置信度 [0, 1]")
    sub_intent: str | None = Field(
        default=None, description="子意图，如 faq 下的 '退换货政策'"
    )
    reasoning: str = Field(
        default="", description="分类依据（简短说明）"
    )


class SentimentResult(BaseModel):
    """情感分析结果。"""

    sentiment: Sentiment = Field(description="主导情感")
    score: float = Field(ge=-1, le=1, description="情感极性分数 [-1, 1]")
    secondary_sentiment: Sentiment | None = Field(
        default=None, description="次要情感"
    )
    keywords: list[str] = Field(
        default_factory=list, description="触发情感的关键词"
    )
    requires_immediate_attention: bool = Field(
        default=False, description="是否需要立即关注（怒/紧急）"
    )


class ExtractedEntity(BaseModel):
    """提取的实体。"""

    entity_type: str = Field(description="实体类型: product/order_id/person/date/location")
    value: str = Field(description="实体值")
    confidence: float = Field(default=1.0, ge=0, le=1)


class EntityResult(BaseModel):
    """实体提取结果。"""

    entities: list[ExtractedEntity] = Field(default_factory=list)
    raw_message_summary: str = Field(default="", description="消息要点摘要")


class CustomerServiceResponse(BaseModel):
    """客服回复（结构化）。"""

    answer: str = Field(description="回复正文")
    tone: Literal["formal", "friendly", "empathetic", "apologetic"] = Field(
        default="friendly", description="回复语气"
    )
    follow_up_questions: list[str] = Field(
        default_factory=list, description="追问列表（最多 3 个）"
    )
    actions_taken: list[str] = Field(
        default_factory=list, description="已执行的操作"
    )
    references: list[str] = Field(
        default_factory=list, description="引用的知识库条目或政策"
    )
    should_escalate: bool = Field(
        default=False, description="是否需要升级到人工"
    )
    escalation_reason: EscalationReason | None = Field(default=None)


class ConversationSummary(BaseModel):
    """对话摘要（结构化）。"""

    topic: str = Field(description="对话主题（一句话）")
    resolution: Literal["resolved", "pending", "escalated", "abandoned"] = Field(
        description="解决状态"
    )
    key_points: list[str] = Field(default_factory=list, description="关键节点")
    customer_satisfaction_estimate: float = Field(
        ge=0, le=5, description="预估满意度 [0, 5]"
    )
    summary_text: str = Field(default="", description="摘要文本")


# ═══════════════════════════════════════════════
# 聚合类型
# ═══════════════════════════════════════════════

class UserMessageAnalysis(BaseModel):
    """对单条用户消息的完整分析。"""

    intent: IntentResult
    sentiment: SentimentResult
    entities: EntityResult
    priority: Priority = Field(description="处理优先级")
    raw_message: str = Field(default="")

    @property
    def needs_escalation(self) -> bool:
        return (
            self.intent.intent == Intent.HUMAN_AGENT
            or self.sentiment.requires_immediate_attention
            or self.priority == Priority.CRITICAL
        )
