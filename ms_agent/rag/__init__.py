# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块是 RAG（Retrieval-Augmented Generation）子系统的入口。

为什么独立成 rag 子包：
- 把"文档解析 → 切块 → 向量化 → 召回 → 增强生成"完整链路集中管理；
- 与 retriever（召回层）配合：rag 提供高层抽象，retriever 提供具体策略；
- 通过 extraction_manager 暴露统一的"从 URL/文件抽取关键信息"入口，简化业务调用。

架构意义：
- 在 ms-agent 中是"长上下文知识增强"的核心；
- 深度研究工作流、文档问答都依赖此模块；
- 通过 llama_index_rag 集成 LlamaIndex 框架，复用其成熟的索引与召回能力。
"""
