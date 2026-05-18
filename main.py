"""AgentCore 入口。支持多种演示模式。

模式:
  --mode tools   : 工具系统演示（天气、搜索、计算器、时间）
  --mode pet     : AI 电子宠物
  --mode cs      : AI 客服
  --mode stream  : 流式输出
  --mode analyze : 结构化分析
  --mode mw      : 中间件对比
"""

import sys

from agent_hub import Agent
from agent_hub.Tools import AgentTools
from agent_hub.config import is_langsmith_enabled, settings
from agent_hub.streaming import StreamEventType


def _safe_print(text: str) -> None:
    encoded = text.encode(sys.stdout.encoding, errors="replace").decode(
        sys.stdout.encoding
    )
    print(encoded)


def _print_banner() -> None:
    _safe_print("=" * 50)
    _safe_print("  AgentCore - LangChain v1.0+ AI Agent Framework")
    _safe_print("=" * 50)
    _safe_print(f"  Model: {settings.model_name}")
    _safe_print(f"  Tools: {AgentTools.list_tool_names()}")
    _safe_print(f"  LangSmith: {'Enabled' if is_langsmith_enabled() else 'Disabled'}")
    _safe_print("=" * 50)


def demo_tools() -> None:
    """工具系统完整演示。"""
    _print_banner()
    _safe_print("")

    agent = Agent(middleware_profile="development")

    queries = [
        "What is the weather in Tokyo?",
        "Search the web for the latest news about AI agents.",
        "Calculate sqrt(256) + 15 * 3",
        "What time is it in Shanghai right now?",
        "Look up Python programming language on Wikipedia.",
    ]

    for q in queries:
        _safe_print(f"\n[Query] {q}")
        response = agent.run(q)
        _safe_print(f"[Response] {response.content[:300]}...")


def demo_pet() -> None:
    """AI 电子宠物演示。"""
    _print_banner()
    from agent_hub.apps import AIPetApp

    pet = AIPetApp()
    session = "pet-demo"

    for msg in [
        "你好呀！我叫小明，我们可以做朋友吗？",
        "今天工作好累啊...",
        "你还记得我叫什么名字吗？",
    ]:
        _safe_print(f"\n[Owner] {msg}")
        response = pet.chat(msg, session_id=session)
        _safe_print(f"[Pet] {response.content[:250]}...")

    memory = pet.get_memory(session)
    _safe_print(f"\n[Memory] Profile: {memory['profile']}")


def demo_cs() -> None:
    """AI 客服演示。"""
    _print_banner()
    from agent_hub.apps import CustomerServiceApp

    cs = CustomerServiceApp()
    session = "cs-demo"

    for msg in [
        "你好，我想了解一下退换货政策",
        "我上周买的耳机订单号 #88765 还没收到！",
    ]:
        _safe_print(f"\n[Customer] {msg}")
        analysis = cs.analyze(msg)
        _safe_print(f"[Analysis] {analysis.route} | {analysis.analysis.intent.intent.value}")
        response = cs.chat(msg, session_id=session)
        _safe_print(f"[Agent] {response[:300]}...")


def demo_stream() -> None:
    """流式输出演示。"""
    _print_banner()
    agent = Agent()

    for ev in agent.stream("What is the weather in London? Use get_weather."):
        if ev.event_type == StreamEventType.TOKEN:
            print(ev.content, end="", flush=True)
        elif ev.event_type == StreamEventType.TOOL_START:
            _safe_print(f"\n[Tool: {ev.tool_name}]")
        elif ev.event_type == StreamEventType.DONE:
            print("\n")


def demo_analyze() -> None:
    """结构化分析演示。"""
    _print_banner()
    agent = Agent()

    for msg in [
        "I love your product!",
        "Where is my order #12345?! I'm angry!",
    ]:
        r = agent.analyze(msg)
        _safe_print(f"\n[Message] {msg}")
        _safe_print(f"  Intent: {r.analysis.intent.intent.value} | "
                     f"Sentiment: {r.analysis.sentiment.sentiment.value} | "
                     f"Route: {r.route}")


def demo_mw() -> None:
    """中间件对比演示。"""
    _print_banner()
    for profile in ["development", "production"]:
        _safe_print(f"\n[{profile.upper()} Profile]")
        agent = Agent(middleware_profile=profile)
        agent.run("What is the weather in Beijing? Use get_weather.")


if __name__ == "__main__":
    import argparse
    import logging

    logging.basicConfig(level=logging.WARNING, format="%(name)s | %(message)s")

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["tools", "pet", "cs", "stream", "analyze", "mw"],
        default="tools",
    )
    args = parser.parse_args()

    demos = {
        "tools": demo_tools,
        "pet": demo_pet,
        "cs": demo_cs,
        "stream": demo_stream,
        "analyze": demo_analyze,
        "mw": demo_mw,
    }
    demos[args.mode]()
