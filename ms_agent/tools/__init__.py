# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块是 tools 子包入口，集中导出 LLM 可调用的所有工具类。

为什么独立成 tools 子包：
- ms-agent 的核心能力之一就是"工具调用"，需要一个统一的工具表；
- 把 agent_tool / 代码执行 / LSP / 文件系统 / MCP / todo list / 任务拆分等聚合在此；
- ToolManager 是工具调用的总入口，负责注册、调度、并发控制。

架构意义：
- 在 ms-agent 中是"LLM 与外部世界"的桥梁；
- 与 capabilities 层互补：tools 是底层实现，capabilities 是带 schema 的 LLM 暴露层；
- MCPClient 集成：让 ms-agent 也能消费遵循 MCP 协议的外部工具服务。
"""
from .agent_tool import AgentTool
from .code import CodeExecutionTool, SandboxManagerFactory
from .code_server import LSPCodeServer
from .filesystem_tool import FileSystemTool
from .mcp_client import MCPClient
from .split_task import SplitTask
from .todolist_tool import TodoListTool
from .tool_manager import ToolManager
