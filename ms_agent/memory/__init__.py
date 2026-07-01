# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块是 memory 子系统的入口，提供 agent 跨多轮对话的"记忆"能力。

为什么独立成 memory 子包：
- agent 对话越来越长时，原始上下文会超出 LLM token 限制；
- 需要把"历史" 压缩成"记忆"——通过 condenser（凝聚器）把冗余对话变为关键事实；
- 同时支持 diversity（多样性）保证记忆不偏向某一类信息。

架构意义：
- 在 ms-agent 的长会话场景中是核心模块；
- 与 RAG 互补：RAG 召回外部知识，memory 召回会话内的内部知识；
- 通过 memory_mapping 工厂暴露多种实现，业务可按 config 切换。
"""
from .base import Memory
from .utils import DefaultMemory, get_memory_meta_safe, memory_mapping
