# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（包概览）：
本包是 ms-agent 的 Agent 子系统，负责定义"Agent"的核心抽象与实现。

为什么独立成包：
- Agent 是框架的最上层执行抽象，需要一个独立命名空间承载多个 Agent 实现；
- 把抽象基类（base.Agent）、运行时状态（runtime.Runtime）、具体实现（LLMAgent/CodeAgent）放在一起，便于"模板方法"演化；
- 通过 __init__ 统一暴露公共 API，简化导入路径。

架构组件：
- Agent（base.py）：所有 Agent 的抽象基类，定义 run() 契约；
- LLMAgent（llm_agent.py）：基于 LLM 的主 Agent 实现，集成 Tools/Memory/Skill/Callback；
- CodeAgent（code_agent.py）：专门用于代码生成/执行的 Agent；
- Runtime（runtime.py）：Agent 运行时状态（round/should_stop/tag/llm 引用）。

调用链概览：
LLMAgent.run → run_loop → step (while not should_stop)
    step: condense_memory → LLM.generate → parallel_tool_call → after_tool_call
"""
from .base import Agent
from .code_agent import CodeAgent
from .llm_agent import LLMAgent
from .runtime import Runtime
