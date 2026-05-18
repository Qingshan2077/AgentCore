"""AgentCore 核心 Agent 类。

基于 LangChain v1.0+ create_agent 的 ReAct Agent 实现，
集成 MemoryManager（长短期记忆）、StreamHandler（流媒体）、
IntentRouter（结构化意图路由）、AgentMiddleware（中间件系统）。
"""

from __future__ import annotations

import asyncio
import logging
from typing import AsyncIterator

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ModelRetryMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    TodoListMiddleware,
)
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

from agent_hub.config import is_langsmith_enabled, settings, setup_langsmith
from agent_hub.memory import MemoryManager
from agent_hub.middleware.custom_middleware import (
    ModelCallLogger,
    ResponseTimer,
    SensitiveWordGuard,
    ToolCallLogger,
)
from agent_hub.schema import AgentRequest, AgentResponse
from agent_hub.streaming import StreamEvent, StreamEventType, StreamHandler
from agent_hub.structured.intent_router import IntentRouter, RouteResult
from agent_hub.Tools import AgentTools

logger = logging.getLogger(__name__)


class Agent:
    """ReAct Agent，集成了记忆、流媒体、结构化路由、中间件系统。

    使用方式:
        # 开发模式（详细日志）
        agent = Agent(middleware_profile="development")

        # 生产模式（重试 + 过滤 + 限流）
        agent = Agent(middleware_profile="production")

        # 全功能模式
        agent = Agent(middleware_profile="full")
    """

    # 预定义中间件配置
    _MIDDLEWARE_PROFILES: dict[str, list] = {
        "minimal": [],
        "development": [
            ToolCallLogger(),
            ModelCallLogger(),
            ResponseTimer(),
        ],
        "production": [
            ModelRetryMiddleware(max_retries=2),
            ModelCallLimitMiddleware(run_limit=50, exit_behavior="error"),
            ToolCallLimitMiddleware(run_limit=20),
            SensitiveWordGuard(),
        ],
        "full": [
            ModelRetryMiddleware(max_retries=3),
            ModelCallLimitMiddleware(run_limit=100),
            ToolCallLimitMiddleware(run_limit=30),
            SensitiveWordGuard(),
            ToolCallLogger(),
            ModelCallLogger(),
            ResponseTimer(),
        ],
    }

    def __init__(
        self,
        enable_structured_routing: bool = False,
        middleware_profile: str = "minimal",
        custom_middleware: list[AgentMiddleware] | None = None,
    ) -> None:
        # 初始化 LangSmith 追踪（如果已配置）
        setup_langsmith()

        self._model = init_chat_model(
            settings.model_name,
            temperature=settings.model_temperature,
            timeout=settings.model_timeout,
            max_tokens=settings.model_max_tokens,
        )
        self._memory = MemoryManager(self._model)
        self._stream_handler = StreamHandler()
        self._enable_routing = enable_structured_routing
        self._router = IntentRouter() if enable_structured_routing else None

        # 组装中间件链
        mw_list = list(self._MIDDLEWARE_PROFILES.get(middleware_profile, []))
        if custom_middleware:
            mw_list.extend(custom_middleware)
        # 如果启用了结构化路由，添加 TodoList 中间件辅助复杂任务
        if enable_structured_routing and middleware_profile == "full":
            mw_list.append(TodoListMiddleware())

        logger.info(
            "Agent initialized with %d middleware(s): %s",
            len(mw_list),
            [m.__class__.__name__ for m in mw_list],
        )

        self._agent = create_agent(
            model=self._model,
            tools=AgentTools.get_tools(),
            system_prompt=settings.system_prompt,
            checkpointer=self._memory.checkpointer,
            middleware=mw_list,
        )

    # ── 同步模式 ───────────────────────────────

    def run(self, user_input: str, session_id: str | None = None) -> AgentResponse:
        """执行 Agent 推理循环，自动管理记忆。

        Args:
            user_input: 用户输入文本
            session_id: 会话 ID，同一 ID 共享记忆

        Returns:
            AgentResponse: 包含回复内容、工具调用记录、token 用量等
        """
        sid = session_id or "default"
        effective_input = self._prepare_input(user_input, sid)
        run_config = self._memory.get_runnable_config(sid)

        try:
            result = self._agent.invoke(
                {"messages": [HumanMessage(content=effective_input)]},
                config=run_config,
            )
        except Exception:
            return AgentResponse(
                content="抱歉，处理您的请求时发生了内部错误，请稍后重试。",
                session_id=sid,
            )

        messages = result.get("messages", [])
        self._memory.after_invoke(sid, messages)
        return AgentResponse.from_langchain_result(result, session_id=sid)

    # ── 流式模式 ───────────────────────────────

    async def astream(
        self, user_input: str, session_id: str | None = None
    ) -> AsyncIterator[StreamEvent]:
        """异步流式执行 Agent，逐 token 产出事件。

        使用方式:
            async for event in agent.astream("你好"):
                if event.event_type == StreamEventType.TOKEN:
                    print(event.content, end="", flush=True)
                elif event.event_type == StreamEventType.TOOL_START:
                    print(f"\n[调用工具: {event.tool_name}]")

        Args:
            user_input: 用户输入文本
            session_id: 会话 ID

        Yields:
            StreamEvent: TOKEN / TOOL_START / TOOL_END / DONE / ERROR
        """
        sid = session_id or "default"
        effective_input = self._prepare_input(user_input, sid)
        run_config = self._memory.get_runnable_config(sid)

        try:
            events = self._agent.astream_events(
                {"messages": [HumanMessage(content=effective_input)]},
                config=run_config,
                version="v2",
            )
            async for event in self._stream_handler.process(events):
                yield event
        except Exception as e:
            yield StreamEvent(event_type=StreamEventType.ERROR, content=str(e))

        # 流式结束后，获取最终状态以更新记忆
        try:
            final_state = await self._agent.aget_state(run_config)
            if final_state and final_state.values:
                messages = final_state.values.get("messages", [])
                self._memory.after_invoke(sid, messages)
        except Exception:
            pass  # 记忆更新失败不影响主流程

    def stream(
        self, user_input: str, session_id: str | None = None
    ) -> list[StreamEvent]:
        """同步流式执行，返回全部事件列表。

        适合 CLI / 同步环境使用:
            for event in agent.stream("你好"):
                if event.event_type == StreamEventType.TOKEN:
                    print(event.content, end="", flush=True)
        """
        return asyncio.run(self._collect_events(user_input, session_id))

    async def _collect_events(
        self, user_input: str, session_id: str | None
    ) -> list[StreamEvent]:
        """异步收集全部流式事件。"""
        events: list[StreamEvent] = []
        async for event in self.astream(user_input, session_id):
            events.append(event)
        return events

    # ── 结构化路由 ──────────────────────────────

    def analyze(self, user_input: str) -> RouteResult:
        """对用户消息进行结构化分析（意图 + 情感 + 实体 + 优先级）。

        Args:
            user_input: 用户输入文本

        Returns:
            RouteResult: 包含完整分析和路由决策
        """
        if self._router is None:
            self._router = IntentRouter()
        return self._router.route(user_input)

    def run_with_analysis(
        self, user_input: str, session_id: str | None = None
    ) -> tuple[RouteResult, AgentResponse]:
        """先分析再执行：意图路由 + Agent 推理。

        流程:
            analyze() → 选择策略提示词 → run()

        Args:
            user_input: 用户输入文本
            session_id: 会话 ID

        Returns:
            (RouteResult, AgentResponse): 路由分析结果 + Agent 响应
        """
        route_result = self.analyze(user_input)

        sid = session_id or "default"
        effective_input = self._prepare_input(user_input, sid)

        # 如果路由提供了策略提示词，注入到输入中
        if route_result.system_prompt_override:
            effective_input = (
                f"[处理策略: {route_result.system_prompt_override}]\n\n"
                f"用户消息: {effective_input}"
            )

        run_config = self._memory.get_runnable_config(sid)

        try:
            result = self._agent.invoke(
                {"messages": [HumanMessage(content=effective_input)]},
                config=run_config,
            )
        except Exception:
            return route_result, AgentResponse(
                content="抱歉，处理您的请求时发生了内部错误，请稍后重试。",
                session_id=sid,
            )

        messages = result.get("messages", [])
        self._memory.after_invoke(sid, messages)
        response = AgentResponse.from_langchain_result(result, session_id=sid)
        return route_result, response

    # ── 内部方法 ────────────────────────────────

    def _prepare_input(self, user_input: str, session_id: str) -> str:
        """准备带记忆上下文的用户输入。"""
        memory_context = self._memory.before_invoke(session_id)
        if not memory_context:
            return user_input
        return (
            f"[以下是关于用户的历史记忆，仅供参考]\n"
            f"{memory_context}\n\n"
            f"---\n"
            f"用户当前消息: {user_input}"
        )
