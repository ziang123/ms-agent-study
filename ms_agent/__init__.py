# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（包概览）：
本文件是 ms-agent 顶层包的入口，负责把最常用的对外 API 暴露到 `ms_agent` 命名空间下。

为什么仅暴露 LLMAgent：
- LLMAgent 是 ms-agent 的"主 Agent"，覆盖了 90%+ 用户场景；
- 让用户可以用最简形式开始：`from ms_agent import LLMAgent`；
- 其它对象（Workflow/Memory/RAG/Tools/Skill）按需通过子模块路径导入，避免顶层命名空间膨胀。

架构意义：
- Python 包的入口约定：用最少的 import 让"快速上手"成为可能；
- 与 README 示例代码保持一致：用户照搬示例即可运行。
"""
from .agent.llm_agent import LLMAgent
