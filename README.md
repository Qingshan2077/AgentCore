# AgentCore

基于 **LangChain v1.0+ / LangGraph** 的全功能 AI Agent 框架，覆盖 ReAct 推理、工具调用、长短期记忆、中间件、结构化输出、多智能体协作等全部核心能力。

## 特性

- **ReAct 推理** — 基于 `create_agent` 的思考-行动-观察循环
- **工具调用** — `@tool` 装饰器 + `BaseTool` 反射自动发现，集成 6 个真实工具
- **长短期记忆** — `MemorySaver` checkpoint + LLM 对话摘要 + 用户画像提取
- **结构化输出** — `with_structured_output` + Pydantic，意图分类、情感分析、实体提取
- **中间件系统** — LangChain-native `AgentMiddleware`，日志 / 限流 / 重试 / 敏感过滤
- **多智能体** — Supervisor + 4 个专业 Worker（FAQ / Complaint / Chitchat / General）
- **角色系统** — 可配置角色人设，预设客服、电子宠物、技术支持三种角色
- **LangSmith 调试** — 一键启用追踪，可视化 Agent 执行链路

## 工具集

| 工具 | 说明 |
|------|------|
| `get_weather` | 真实天气查询 |
| `web_search` | DuckDuckGo 网络检索 |
| `wikipedia_search` | Wikipedia 百科查询 |
| `calculator` | 白名单安全数学计算 |
| `get_current_time` | 多时区时间 / 日期查询 |
| `fetch_webpage` | 网页内容抓取与文本提取 |

## 环境要求

- Python 3.13+
- 包管理器 [uv](https://docs.astral.sh/uv/)

## 快速开始

```bash
# 1. 克隆项目
git clone <repo-url> && cd AgentCore

# 2. 安装依赖
uv sync

# 3. 配置 API 密钥
# 在项目根目录创建并编辑 .env，填入 DEEPSEEK_API_KEY

# 4. 运行演示
uv run python main.py --mode tools    # 工具系统演示（默认）
uv run python main.py --mode pet     # AI 电子宠物
uv run python main.py --mode cs      # AI 客服
uv run python main.py --mode stream  # 流式输出
uv run python main.py --mode analyze # 结构化分析
uv run python main.py --mode mw      # 中间件对比
```

## 项目结构

```
AgentCore/
├── main.py                          # 入口，支持 6 种演示模式
├── .env                             # 环境变量（API 密钥、LangSmith 等）
├── pyproject.toml                   # 项目配置与依赖
├── agent_hub/                       # 核心包
│   ├── __init__.py                  # 公共 API 导出
│   ├── config.py                    # Pydantic Settings 全局配置
│   ├── schema.py                    # AgentRequest / AgentResponse 标准化模型
│   ├── agent.py                     # Agent 核心类（同步/流式/分析/路由）
│   ├── Tools.py                     # 工具集（6 个真实工具 + 反射发现）
│   ├── memory/                      # 记忆系统
│   │   ├── manager.py               # MemoryManager 统一协调器
│   │   ├── short_term.py            # ShortTermMemory 滑动窗口
│   │   └── long_term.py             # LongTermMemory LLM 摘要 + 用户画像
│   ├── streaming/                   
│   │   └── handler.py               # StreamHandler astream_events → StreamEvent
│   ├── structured/                  # 结构化输出
│   │   ├── output_types.py          # Pydantic 模型（意图/情感/实体/客服响应）
│   │   ├── parser.py                # StructuredModel with_structured_output + 重试
│   │   └── intent_router.py         # IntentRouter 意图分类 → 策略路由
│   ├── middleware/                   # 中间件
│   │   └── custom_middleware.py      # 日志 / 限流 / 敏感过滤 / 计时
│   ├── multi_agent/                 # 多智能体
│   │   ├── workers.py               # WorkerPool FAQ/Complaint/General/Chitchat
│   │   └── orchestrator.py          # MultiAgentOrchestrator Worker-as-Tool
│   └── apps/                        # 应用层
│       ├── persona.py               # Persona 角色系统（3 种预设）
│       ├── customer_service.py      # CustomerServiceApp
│       └── pet.py                   # AIPetApp
```

## 架构

### Agent 调用链

```
Agent.__init__
  ├── init_chat_model()            → LLM 实例
  ├── MemoryManager(model)         → 记忆系统
  │     ├── MemorySaver            → LangGraph checkpoint
  │     ├── ShortTermMemory        → 滑动窗口
  │     └── LongTermMemory         → LLM 摘要 + 用户画像
  ├── IntentRouter (可选)          → 结构化意图路由
  ├── AgentMiddleware[]            → 中间件链
  └── create_agent(...)            → CompiledStateGraph

Agent.run(user_input, session_id)
  → before_invoke() 注入记忆上下文
  → agent.invoke() 执行推理循环
  → after_invoke() 更新记忆

Agent.stream(user_input, session_id)
  → astream_events() 流式执行
  → StreamHandler 事件转换
  → collect → list[StreamEvent]
```

### 多智能体编排

```
User Input
  → Supervisor Agent (create_agent)
      ├── faq_agent tool       → FAQ Worker
      ├── complaint_agent tool → Complaint Worker
      ├── general_agent tool   → General Worker
      └── chitchat_agent tool  → Chitchat Worker
```

## 配置

所有配置通过 `.env` 文件管理，由 Pydantic Settings 自动加载：

```bash
# 模型
DEEPSEEK_API_KEY = sk-xxx

# LangSmith 调试追踪（可选）
langsmith_tracing_enabled = true
langsmith_api_key = lsv2_xxx
langsmith_project = AgentCore
```

## 使用示例

### Agent 基础用法

```python
from agent_hub import Agent

agent = Agent()

# 同步调用
response = agent.run("What is the weather in Tokyo?")
print(response.content)          # 回复文本
print(response.tool_calls)       # 工具调用记录
print(response.token_usage)      # Token 用量

# 流式调用
for event in agent.stream("Hello!"):
    if event.event_type == StreamEventType.TOKEN:
        print(event.content, end="", flush=True)
```

### AI 客服

```python
from agent_hub.apps import CustomerServiceApp

cs = CustomerServiceApp()
response = cs.chat("我想退货", session_id="user-001")
```

### AI 电子宠物

```python
from agent_hub.apps import AIPetApp

pet = AIPetApp()
response = pet.chat("今天好累啊...", session_id="user-001")
```

### 自定义工具

```python
from langchain.tools import tool

@tool
def my_tool(param: str) -> str:
    """Description for the LLM."""
    return f"Result: {param}"

# 在 AgentTools 类中添加引用即可自动发现
AgentTools.my_tool = my_tool
```

### 自定义角色

```python
from agent_hub.apps import Persona, SpeakingStyle

persona = Persona(
    name="财务助手",
    role="专业的财务咨询师",
    description="你是一位经验丰富的财务顾问...",
    speaking_style=SpeakingStyle(tone="professional", formality_level=4),
)
```

## 技术栈

| 组件 | 版本 | 用途 |
|------|------|------|
| LangChain | 1.3.1+ | `create_agent`, `init_chat_model`, `@tool`, `with_structured_output` |
| LangGraph | - | `StateGraph`, `MemorySaver`, `astream_events`, `AgentMiddleware` |
| DeepSeek | `langchain-deepseek` | LLM 模型（DeepSeek-Chat） |
| Pydantic | 2.x | 配置管理 + 结构化输出类型 |
| Pydantic Settings | 2.x | `.env` 自动加载 |
| LangChain Community | 0.4+ | DuckDuckGo / Wikipedia 工具 |
| LangSmith | 0.8+ | 调试追踪（可选） |

## TODO


- [ ] **引入RAG，部署本地知识库**：为了适配在线客服等角色，可在系统中引入RAG，将本地存储的原始文档切分成小块（chunk），通过 Embedding 模型转换为向量，存入向量数据库。将用户问题同样转换为向量，从数据库中找到最相近的文档块，拼接成上下文交给 LLM 生成答案。

- [ ] **引入本地小模型进行上下文总结操作，评估 token 节省效果**：当前 `LongTermMemory` 的摘要和画像提取依赖云端 LLM（DeepSeek），每次调用都会消耗 token。计划引入本地小模型（如 Qwen2.5-1.5B、Phi-3-mini 等），通过 `Ollama` 或 `llama-cpp-python` 部署，替代云端模型执行摘要任务。验证指标包括：token 成本变化、摘要延迟、摘要质量对比（人工评估 + ROUGE 评分）。

- [ ] **开发将 memory 加载到内存的代码**：当前 `LongTermMemory` 的摘要和画像存储于内存 dict 中，会话结束后丢失。需要实现：会话开始时从持久化存储（JSON 文件 / SQLite）自动加载历史记忆到内存；会话结束时自动持久化；支持不同 `session_id` 的记忆隔离与恢复，确保 AI 客服/宠物在服务重启后仍能记住用户历史。

- [ ] **多模型/多智能体协作工作流**：计划引入多个大语言模型进行协作、构建多智能体协作工作流，以增强工作效率同时降低token成本。
