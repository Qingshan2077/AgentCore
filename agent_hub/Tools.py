"""AgentCore 工具集 — 基于 LangChain v1.0+ @tool 的真实工具实现。

提供:
- get_weather:         真实天气查询（wttr.in 免费 API）
- web_search:          DuckDuckGo 网络检索
- wikipedia_search:    Wikipedia 百科查询
- calculator:          安全数学计算
- get_current_time:    当前时间/日期
- fetch_webpage:       网页内容抓取与摘要

所有工具通过 @tool 装饰器注册，get_tools() 反射自动发现。
"""

from __future__ import annotations

import json
import math
import operator
import re
from datetime import datetime, timezone
from typing import Any

import httpx
from langchain.tools import BaseTool, tool

# ═══════════════════════════════════════════════
# 天气查询（wttr.in 免费 API）
# ═══════════════════════════════════════════════

@tool
def get_weather(city: str) -> str:
    """Get real-time weather for a city. Returns temperature, conditions, humidity, wind.

    Args:
        city: City name in English (e.g., 'Beijing', 'Tokyo', 'London')
              Can include country code (e.g., 'Paris,FR')
    """
    try:
        # wttr.in 免费天气 API，返回 JSON 格式
        url = f"https://wttr.in/{city}?format=j1"
        resp = httpx.get(url, timeout=10.0, follow_redirects=True)
        resp.raise_for_status()
        data = resp.json()

        current = data.get("current_condition", [{}])[0]
        if not current:
            return f"Weather data not available for '{city}'. Please check the city name."

        # 获取今日天气预报
        forecast = data.get("weather", [{}])[0]

        temp_c = current.get("temp_C", "N/A")
        feels_like = current.get("FeelsLikeC", "N/A")
        humidity = current.get("humidity", "N/A")
        wind_speed = current.get("windspeedKmph", "N/A")
        wind_dir = current.get("winddir16Point", "N/A")
        weather_desc = current.get("weatherDesc", [{}])[0].get("value", "N/A")
        visibility = current.get("visibility", "N/A")
        uv_index = current.get("uvIndex", "N/A")

        max_temp = forecast.get("maxtempC", "N/A")
        min_temp = forecast.get("mintempC", "N/A")
        sunrise = forecast.get("astronomy", [{}])[0].get("sunrise", "N/A")
        sunset = forecast.get("astronomy", [{}])[0].get("sunset", "N/A")

        return (
            f"Weather in {city}:\n"
            f"  Temperature: {temp_c}°C (feels like {feels_like}°C)\n"
            f"  Conditions: {weather_desc}\n"
            f"  Humidity: {humidity}%\n"
            f"  Wind: {wind_speed} km/h {wind_dir}\n"
            f"  Visibility: {visibility} km | UV Index: {uv_index}\n"
            f"  Today: {min_temp}°C ~ {max_temp}°C\n"
            f"  Sunrise: {sunrise} | Sunset: {sunset}"
        )
    except httpx.HTTPError:
        return f"Unable to fetch weather for '{city}'. Please try again later."
    except Exception as e:
        return f"Weather query failed: {str(e)}"


# ═══════════════════════════════════════════════
# 网络检索（DuckDuckGo）
# ═══════════════════════════════════════════════

@tool
def web_search(query: str) -> str:
    """Search the web for current information. Use this for real-time data, news,
    facts, or any information that may not be in the model's training data.

    Args:
        query: Search query string
    """
    try:
        from langchain_community.tools import DuckDuckGoSearchRun

        search = DuckDuckGoSearchRun()
        result = search.invoke(query)
        # 截断过长结果
        if len(result) > 2000:
            result = result[:2000] + "\n... (results truncated)"
        return result
    except ImportError:
        return "Web search is not available (missing langchain-community or ddgs)."
    except Exception as e:
        return f"Web search failed: {str(e)}"


# ═══════════════════════════════════════════════
# Wikipedia 百科查询
# ═══════════════════════════════════════════════

@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia for encyclopedic information. Best for factual knowledge,
    historical events, scientific concepts, biographies, and definitions.

    Args:
        query: Search term or topic
    """
    try:
        from langchain_community.tools import WikipediaQueryRun
        from langchain_community.utilities import WikipediaAPIWrapper

        wiki = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=2))
        result = wiki.invoke(query)
        if len(result) > 2000:
            result = result[:2000] + "\n... (content truncated)"
        return result
    except ImportError:
        return "Wikipedia search is not available (missing langchain-community or wikipedia)."
    except Exception as e:
        return f"Wikipedia search failed: {str(e)}"


# ═══════════════════════════════════════════════
# 数学计算器
# ═══════════════════════════════════════════════

# 安全的数学运算符白名单
_SAFE_OPS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "pow": pow,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "pi": math.pi,
    "e": math.e,
    "ceil": math.ceil,
    "floor": math.floor,
    **{op: getattr(operator, op) for op in ("add", "sub", "mul", "truediv", "mod")},
}


@tool
def calculator(expression: str) -> str:
    """Safely evaluate a mathematical expression. Supports:
    +, -, *, /, **, %, sqrt, sin, cos, tan, log, abs, round, pi, e

    Args:
        expression: Math expression (e.g., 'sqrt(144) + 3 * 5')
    """
    # 白名单校验：只允许数字、运算符、小数点、括号、空格、函数名
    allowed_pattern = re.compile(r'^[\d\s+\-*/().,%]|sqrt|sin|cos|tan|log|abs|round|pow|pi|e|ceil|floor|exp$')
    tokens = re.findall(r'[a-zA-Z_]+|\d+\.?\d*|[+\-*/()%]', expression)
    for token in tokens:
        if token.replace(".", "").isdigit():
            continue
        if token in _SAFE_OPS:
            continue
        if token in ("(", ")", "+", "-", "*", "/", "**", "%", ","):
            continue
        return f"Error: '{token}' is not allowed. Only basic math operations are supported."

    try:
        result = eval(expression, {"__builtins__": {}}, _SAFE_OPS)
        return f"Result: {result}"
    except Exception as e:
        return f"Calculation error: {str(e)}"


# ═══════════════════════════════════════════════
# 时间日期工具
# ═══════════════════════════════════════════════

@tool
def get_current_time(timezone_name: str = "UTC") -> str:
    """Get the current date and time. Use for 'what time is it', 'what day is today',
    or to calculate dates and durations.

    Args:
        timezone_name: Timezone (e.g., 'UTC', 'Asia/Shanghai', 'America/New_York').
                       Defaults to 'UTC'. Use 'list' to see common timezones.
    """
    if timezone_name.lower() == "list":
        return (
            "Common timezones: UTC, Asia/Shanghai (China), Asia/Tokyo (Japan), "
            "America/New_York (US East), America/Los_Angeles (US West), "
            "Europe/London (UK), Europe/Paris (France), Asia/Kolkata (India)"
        )

    try:
        from zoneinfo import ZoneInfo

        tz = ZoneInfo(timezone_name)
        now = datetime.now(tz)
        return (
            f"Current time in {timezone_name}:\n"
            f"  {now.strftime('%Y-%m-%d %H:%M:%S %Z')}\n"
            f"  Day: {now.strftime('%A')}\n"
            f"  Week: {now.strftime('%W')} | ISO: {now.isoformat()}"
        )
    except Exception:
        # fallback to UTC
        now = datetime.now(timezone.utc)
        return (
            f"Current time (UTC):\n"
            f"  {now.strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
            f"  Day: {now.strftime('%A')}"
        )


# ═══════════════════════════════════════════════
# 网页内容抓取
# ═══════════════════════════════════════════════

@tool
def fetch_webpage(url: str) -> str:
    """Fetch and extract text content from a webpage. Use this to read articles,
    documentation, or any web content when you have a specific URL.

    Args:
        url: Full URL of the webpage to fetch
    """
    if not url.startswith(("http://", "https://")):
        return "Error: URL must start with http:// or https://"

    try:
        resp = httpx.get(url, timeout=15.0, follow_redirects=True)
        resp.raise_for_status()

        content_type = resp.headers.get("content-type", "")
        if "text/html" not in content_type:
            return f"Cannot extract text from content-type: {content_type}"

        html = resp.text

        # 简单的 HTML 文本提取（不依赖 BeautifulSoup）
        # 移除 script/style 标签内容
        html = re.sub(r'<script[^>]*>.*?</script>', '', html, flags=re.DOTALL | re.IGNORECASE)
        html = re.sub(r'<style[^>]*>.*?</style>', '', html, flags=re.DOTALL | re.IGNORECASE)
        # 移除 HTML 标签
        text = re.sub(r'<[^>]+>', ' ', html)
        # 清理空白
        text = re.sub(r'\s+', ' ', text).strip()
        # 截断
        if len(text) > 3000:
            text = text[:3000] + "\n... (content truncated)"

        return f"Content from {url}:\n\n{text}"
    except httpx.HTTPError as e:
        return f"Failed to fetch webpage: {str(e)}"
    except Exception as e:
        return f"Webpage fetch error: {str(e)}"


# ═══════════════════════════════════════════════
# 工具注册表（反射自动发现）
# ═══════════════════════════════════════════════

class AgentTools:
    """工具注册表 — 将所有 @tool 函数集中管理。

    使用 @tool 装饰器的函数会自动注册为类属性（BaseTool 实例）。
    get_tools() 通过 isinstance(attr, BaseTool) 反射发现所有工具。
    """

    search = web_search
    get_weather = get_weather
    wikipedia_search = wikipedia_search
    calculator = calculator
    get_current_time = get_current_time
    fetch_webpage = fetch_webpage

    @classmethod
    def list_tool_names(cls) -> list[str]:
        """返回所有工具名称。"""
        return [name for name in dir(cls)
                if not name.startswith('_')
                and isinstance(getattr(cls, name), BaseTool)]

    @classmethod
    def get_tools(cls) -> list:
        """返回所有工具对象（供 create_agent 使用）。"""
        return [getattr(cls, name) for name in cls.list_tool_names()]

    @classmethod
    def describe_tools(cls) -> str:
        """返回工具列表的描述文本。"""
        lines = ["Available tools:"]
        for name in cls.list_tool_names():
            tool_obj = getattr(cls, name)
            desc = getattr(tool_obj, "description", "(no description)")
            # 只取第一行作为简短描述
            short_desc = desc.split("\n")[0].strip()
            lines.append(f"  - {name}: {short_desc}")
        return "\n".join(lines)
