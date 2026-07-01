# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块是 condenser（凝聚器）子包入口，提供把"长上下文"压缩为"短记忆"的策略。

为什么独立成子包：
- 长会话中原始历史会撑爆 LLM context，需要"压缩 + 提炼"；
- 不同业务有不同压缩偏好：CodeCondenser 保留代码相关、RefineCondenser 提取关键事实、ContextCompressor 通用压缩；
- 抽象成 condenser 策略后，memory 模块按 config 选择合适方案。

架构意义：
- 在 memory 子系统中是"压缩层"，与"召回层"协同工作；
- 把 LLM 自身能力用作压缩工具：让模型自己提炼自己说过的话。
"""
from .code_condenser import CodeCondenser
from .context_compressor import ContextCompressor
from .refine_condenser import RefineCondenser

__all__ = ['CodeCondenser', 'RefineCondenser', 'ContextCompressor']
