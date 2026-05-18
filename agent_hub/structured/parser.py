"""结构化输出解析器 — LangChain v1.0+ with_structured_output 封装。

提供:
- StructuredModel: 带重试的 with_structured_output 封装
- MultiAnalyzer: 多维度并行分析（意图 + 情感 + 实体）
- create_structured_agent: 创建支持结构化输出的 ReAct Agent
"""

from __future__ import annotations

from typing import Any, TypeVar

from langchain.agents import create_agent
from langchain.chat_models import BaseChatModel, init_chat_model
from langchain_core.runnables import Runnable
from pydantic import BaseModel, ValidationError

from agent_hub.config import settings
from agent_hub.structured.output_types import (
    CustomerServiceResponse,
    EntityResult,
    IntentResult,
    SentimentResult,
    UserMessageAnalysis,
)

T = TypeVar("T", bound=BaseModel)

# 结构化任务专用模型（低温度以保证输出稳定）
_structured_model: BaseChatModel | None = None


def _get_structured_model() -> BaseChatModel:
    """获取结构化输出专用模型（单例，temperature=0）。"""
    global _structured_model
    if _structured_model is None:
        _structured_model = init_chat_model(
            settings.model_name,
            temperature=0,  # 结构化输出需要确定性
            timeout=settings.model_timeout,
            max_tokens=4096,
        )
    return _structured_model


class StructuredModel(Runnable[Any, T]):
    """带自动重试的 with_structured_output 封装。

    使用方式:
        analyzer = StructuredModel(IntentResult)
        result = analyzer.invoke("用户消息")

    特性:
    - 利用 LLM 原生 Function Calling / JSON Mode
    - 输出校验失败时自动重试（最多 N 次）
    - Pydantic 类型安全，返回强类型实例
    """

    def __init__(
        self,
        schema: type[T],
        model: BaseChatModel | None = None,
        max_retries: int = 2,
    ) -> None:
        self.schema = schema
        self.max_retries = max_retries
        self._model = model or _get_structured_model()
        self._structured = self._model.with_structured_output(schema)

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> T:
        """同步调用，失败时自动重试。"""
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                result = self._structured.invoke(input, config, **kwargs)
                # 二次校验
                if isinstance(result, self.schema):
                    return result
                # with_structured_output 可能返回 dict 而非 model 实例
                return self.schema.model_validate(result)
            except ValidationError as e:
                last_error = e
                if attempt < self.max_retries:
                    # 将校验错误反馈给模型
                    error_feedback = (
                        f"Previous output failed validation: {e.errors()}. "
                        f"Please ensure the output matches the required schema exactly."
                    )
                    if isinstance(input, str):
                        input = f"{input}\n\n[Validation Error]: {error_feedback}"
                    # 下一轮循环重试
            except Exception as e:
                last_error = e
                if attempt < self.max_retries:
                    continue

        raise last_error  # type: ignore[misc]


class MultiAnalyzer:
    """多维度并行分析器 — 一次调用完成意图 + 情感 + 实体分析。

    使用 LangChain v1.0+ 的链式组合实现批量结构化提取。

    使用方式:
        analyzer = MultiAnalyzer()
        analysis = analyzer.analyze("用户消息")
        print(analysis.intent.intent)   # Intent.FAQ
        print(analysis.sentiment.score) # 0.8
    """

    def __init__(self, model: BaseChatModel | None = None) -> None:
        self._model = model or _get_structured_model()
        # 使用 UserMessageAnalysis 进行一次完整的结构化提取
        self._analyzer = StructuredModel(UserMessageAnalysis, model=self._model)

    def analyze(self, user_message: str) -> UserMessageAnalysis:
        """对用户消息进行完整分析。

        Args:
            user_message: 用户输入文本

        Returns:
            UserMessageAnalysis: 包含意图、情感、实体、优先级的完整分析
        """
        prompt = (
            f"Analyze the following customer service message. "
            f"Identify intent, sentiment, entities, and priority.\n\n"
            f'Customer message: """{user_message}"""'
        )
        result = self._analyzer.invoke(prompt)
        result.raw_message = user_message
        return result

    def analyze_intent_only(self, user_message: str) -> IntentResult:
        """仅分析意图（更轻量）。"""
        analyzer = StructuredModel(IntentResult, model=self._model)
        return analyzer.invoke(
            f"Classify the intent of this message: {user_message}"
        )

    def analyze_sentiment_only(self, user_message: str) -> SentimentResult:
        """仅分析情感。"""
        analyzer = StructuredModel(SentimentResult, model=self._model)
        return analyzer.invoke(
            f"Analyze the sentiment of this message: {user_message}"
        )

    def extract_entities(self, user_message: str) -> EntityResult:
        """仅提取实体。"""
        analyzer = StructuredModel(EntityResult, model=self._model)
        return analyzer.invoke(
            f"Extract entities from: {user_message}"
        )


def create_structured_agent(
    tools: list,
    system_prompt: str,
    checkpointer: Any = None,
) -> Runnable:
    """创建支持结构化输出的 ReAct Agent。

    通过 create_agent(response_format=...) 参数，
    Agent 的最终输出将被强制解析为 CustomerServiceResponse 结构。

    Args:
        tools: 工具列表
        system_prompt: 系统提示词
        checkpointer: 可选的 checkpoint 存储器

    Returns:
        配置了结构化输出的 CompiledStateGraph
    """
    return create_agent(
        model=_get_structured_model(),
        tools=tools,
        system_prompt=(
            f"{system_prompt}\n\n"
            "IMPORTANT: Your final response MUST be structured as a JSON object "
            "with the following fields: answer (string), tone (one of: formal/friendly/empathetic/apologetic), "
            "follow_up_questions (list of strings), actions_taken (list of strings), "
            "references (list of strings), should_escalate (boolean), escalation_reason (string or null)."
        ),
        response_format=CustomerServiceResponse,
        checkpointer=checkpointer,
    )
