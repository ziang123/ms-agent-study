# Copyright (c) ModelScope Contributors. All rights reserved.
"""Knowledge search module based on sirchmunk.

This module provides integration between sirchmunk's AgenticSearch
and the ms_agent framework, enabling intelligent codebase search
capabilities similar to RAG.

中文学习注释（模块概览）：
本模块是 knowledge_search 子包入口，专门提供"代码库智能搜索"能力。

为什么独立成子包：
- 代码搜索与文档 RAG 的需求不同：要理解符号、跟踪引用、按调用关系召回；
- sirchmunk 是 ms 团队开发的代码 agentic 搜索引擎，本模块是其在 ms-agent 中的适配；
- 与 rag 包并列：rag 处理文档检索，knowledge_search 处理代码检索。

架构意义：
- 在 ms-agent 中是"代码理解"的入口；
- 不通过 rag_mapping 注册，而是直接在 LLMAgent 中按 config 启用；
- 让 agent 可以在大型代码库中精准定位"我要找的是哪个函数"。
"""

from .sirchmunk_search import SirchmunkSearch

__all__ = ['SirchmunkSearch']
