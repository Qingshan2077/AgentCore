"""多智能体模块 — Supervisor/Worker 架构。

基于 LangChain v1.0+ create_agent + tool-calling 实现:
- Supervisor Agent: 分析意图，路由到专业 Worker
- Worker Agents: FAQ / Complaint / General / Chitchat 四个专业 Agent
- Worker-as-Tool 模式: Worker 被封装为 tool，Supervisor 通过 Function Calling 自动选择
"""

from agent_hub.multi_agent.orchestrator import MultiAgentOrchestrator
from agent_hub.multi_agent.workers import WORKER_CONFIGS, WorkerPool

__all__ = [
    "MultiAgentOrchestrator",
    "WORKER_CONFIGS",
    "WorkerPool",
]
