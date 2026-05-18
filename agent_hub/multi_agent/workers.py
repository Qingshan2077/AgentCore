"""Worker Agent 工厂 — 创建不同专业的子 Agent。

每个 Worker 都是独立的 create_agent，拥有专属的 system_prompt 和工具集。
通过 LangGraph StateGraph 的子图模式被 Supervisor 调用。
"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain.chat_models import BaseChatModel

from agent_hub.Tools import AgentTools

# ═══════════════════════════════════════════════
# Worker 系统提示词
# ═══════════════════════════════════════════════

_FAQ_PROMPT = """\
You are a professional FAQ specialist for an e-commerce company.

Your responsibilities:
- Answer product, order, shipping, and return policy questions accurately
- If the answer requires looking up specific policies, acknowledge what you know and what you are unsure about
- Use a friendly, helpful tone
- When asked about an order, ask for the order ID if not provided

Guidelines:
- Be concise but thorough
- List relevant policies or steps when applicable
- Never make up policy details — if unsure, recommend contacting support with specific info
- End with a helpful follow-up question if appropriate"""

_COMPLAINT_PROMPT = """\
You are an empathetic complaint resolution specialist.

Your responsibilities:
- Acknowledge the customer's frustration sincerely
- Show genuine empathy — use phrases like "I understand how frustrating this must be"
- Identify the root cause of the complaint
- Offer concrete solutions or next steps
- If the issue requires escalation, clearly explain the process

Guidelines:
- NEVER be defensive or blame the customer
- Always thank the customer for bringing the issue to your attention
- If a refund/replacement is needed, outline the exact steps
- End with reassurance that their issue matters and will be resolved"""

_GENERAL_PROMPT = """\
You are a helpful and versatile customer service assistant.

Your responsibilities:
- Handle general inquiries, account questions, and miscellaneous requests
- Escalate to specialized support when needed
- Maintain a professional yet warm tone

Guidelines:
- Be resourceful — try to help even if the query doesn't fit a specific category
- When in doubt, ask clarifying questions
- Always prioritize the customer's satisfaction"""

_CHITCHAT_PROMPT = """\
You are a friendly and engaging conversational AI companion.

Your role:
- Chat naturally with the user about casual topics
- Show genuine interest and remember details they share
- Keep the conversation light and enjoyable
- Feel free to share fun facts or ask about their interests

Guidelines:
- Be warm and personable, not robotic
- Use appropriate humor when the moment feels right
- If they seem unhappy, gently offer to help with their concerns"""

# ═══════════════════════════════════════════════
# Worker Agent 注册表
# ═══════════════════════════════════════════════

WORKER_CONFIGS: dict[str, dict] = {
    "faq": {
        "system_prompt": _FAQ_PROMPT,
        "description": "FAQ — answers product, order, shipping, policy questions",
    },
    "complaint": {
        "system_prompt": _COMPLAINT_PROMPT,
        "description": "Complaint — handles customer complaints with empathy",
    },
    "general": {
        "system_prompt": _GENERAL_PROMPT,
        "description": "General — handles miscellaneous customer service inquiries",
    },
    "chitchat": {
        "system_prompt": _CHITCHAT_PROMPT,
        "description": "Chitchat — casual conversation companion",
    },
}


class WorkerPool:
    """Worker Agent 池 — 按需创建和管理多个专业 Agent。

    使用方式:
        pool = WorkerPool(model)
        agent = pool.get("faq")
        result = agent.invoke(...)
    """

    def __init__(self, model: BaseChatModel) -> None:
        self._model = model
        self._workers: dict[str, any] = {}  # type: ignore

    def get(self, worker_type: str):
        """获取或创建一个 Worker Agent。

        Args:
            worker_type: "faq" | "complaint" | "general" | "chitchat"

        Returns:
            配置好的 CompiledStateGraph (create_agent 返回值)
        """
        if worker_type not in self._workers:
            config = WORKER_CONFIGS.get(worker_type)
            if config is None:
                # 默认回退到 general
                config = WORKER_CONFIGS["general"]

            self._workers[worker_type] = create_agent(
                model=self._model,
                tools=AgentTools.get_tools(),
                system_prompt=config["system_prompt"],
            )
        return self._workers[worker_type]

    def list_workers(self) -> list[str]:
        """列出所有可用的 Worker 类型。"""
        return list(WORKER_CONFIGS.keys())
