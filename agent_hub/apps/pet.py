"""AI 电子宠物应用 — 温暖治愈的陪伴体验。

基于 Agent + Persona + Memory，提供:
- 个性化陪伴（记住主人喜好）
- 情感共鸣（识别情绪并做出恰当反应）
- 日常互动（问候、鼓励、玩耍、讲故事）
"""

from __future__ import annotations

from agent_hub import Agent
from agent_hub.apps.persona import Persona
from agent_hub.streaming import StreamEvent


class AIPetApp:
    """AI 电子宠物。

    特点:
    - 使用 Pet 角色人设（温暖治愈的小柴犬）
    - 长期记忆：记住主人的名字、喜好、日常
    - 情感适配：根据主人情绪调整互动方式
    - 轻量级：不需要多智能体，只需要简单的陪伴回复

    使用方式:
        pet = AIPetApp()
        response = pet.chat("今天好累啊...")
    """

    def __init__(self, persona: Persona | None = None) -> None:
        self.persona = persona or Persona.premade("ai_pet")
        self._agent = Agent(
            enable_structured_routing=True,
            middleware_profile="development",
        )
        # 初始化后将角色提示词注入 agent（通过自定义 system_prompt 方式）
        self._pet_prompt = self.persona.build_system_prompt()

    def chat(self, user_input: str, session_id: str | None = None) -> str:
        """同步互动接口。

        流程:
            1. 分析主人情绪
            2. 检索记忆（主人档案 + 历史摘要）
            3. 用小柴犬风格回复
        """
        sid = session_id or "default"

        # 结构化分析主人情绪
        route_result = self._agent.analyze(user_input)

        # 根据情绪调整互动策略
        sentiment = route_result.analysis.sentiment
        emotional_guidance = ""
        if sentiment.sentiment.value in ("angry", "urgent"):
            emotional_guidance = (
                "\n主人现在心情不太好，要多安慰、撒娇，转移注意力到开心的事。"
            )
        elif sentiment.sentiment.value == "negative":
            emotional_guidance = (
                "\n主人似乎有点低落，要温柔地陪伴，可以提议一起做开心的事。"
            )

        # 构建带角色人设的输入
        effective_input = (
            f"{self._pet_prompt}\n\n"
            f"{emotional_guidance}\n"
            f"主人说: {user_input}"
        )

        response = self._agent.run(effective_input, session_id=sid)
        return response.content

    def stream_chat(
        self, user_input: str, session_id: str | None = None
    ) -> list[StreamEvent]:
        """流式互动接口。"""
        sid = session_id or "default"
        route_result = self._agent.analyze(user_input)
        effective_input = (
            f"{self._pet_prompt}\n\n"
            f"主人说: {user_input}"
        )
        return self._agent.stream(effective_input, session_id=sid)

    def get_memory(self, session_id: str) -> dict:
        """获取对主人的记忆（调试用）。"""
        profile = self._agent._memory.long_term.get_user_profile(session_id)
        summary = self._agent._memory.long_term.get_summary(session_id)
        return {"profile": profile, "summary": summary}
