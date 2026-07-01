# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块是 RAG 子系统的"实现注册表"，把抽象 RAG 名称映射到具体实现类。

为什么独立成模块：
- ms-agent 通过 config 的 rag.type 字段选择 RAG 实现，不能硬编码；
- rag_mapping 提供"字符串 → 类"的映射，让 config 驱动的实例化成为可能；
- 当前只有 LlamaIndexRAG 一种实现，未来可扩展更多（如自研 RAG）。

架构意义：
- 工厂模式的辅助：业务代码用 rag_mapping[config.rag.type](config) 创建实例；
- 与 SirchmunkSearch 区别：后者直接在 LLMAgent 中集成，不经过 rag_mapping。
"""
from .llama_index_rag import LlamaIndexRAG

# RAG 实现注册表：字符串名称 → 实现类的映射
# 中文学习注释：通过 config 的 rag.type 字段选择实现，避免硬编码 if/else
rag_mapping = {
    'LlamaIndexRAG': LlamaIndexRAG,
}

# Note: SirchmunkSearch is registered in knowledge_search module
# and integrated directly in LLMAgent, not through rag_mapping
# 中文学习注释：SirchmunkSearch 不放 rag_mapping 是因为它是 LLMAgent 的特殊集成
# 不像 RAG 那样作为可插拔策略，而是 agent 启动时就直接挂载
