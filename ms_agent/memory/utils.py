# Copyright (c) ModelScope Contributors. All rights reserved.
"""
本文件提供 Memory 子系统的"映射表"与公共工具函数。
1. memory_mapping：把字符串配置（"default_memory" / "diversity" 等）映射到具体 Memory 实现类；
2. get_memory_meta_safe：从配置中安全地提取 user_id / agent_id / run_id / memory_type，避免缺字段时报错。

设计意义：
- 让 LLMAgent.load_memory 可以按配置驱动来组合多个 Memory 实例；
- 配置缺失字段时返回 None 而不是抛异常，与"软降级"风格保持一致。
"""
from omegaconf import DictConfig, OmegaConf

from .condenser.code_condenser import CodeCondenser
from .condenser.context_compressor import ContextCompressor
from .condenser.refine_condenser import RefineCondenser
from .default_memory import DefaultMemory
from .diversity import Diversity

# 字符串 → Memory 子类的注册表，由 LLMAgent 通过 config.memory.<key> 选择具体实现。
# 当前内置 5 种实现：
# - default_memory：基于 mem0 的长期记忆，支持事实抽取、向量检索、注入；
# - diversity：用于在多 Agent 协作中保证回答多样性；
# - code_condenser：针对代码片段的摘要压缩；
# - refine_condenser：通用历史消息精炼器；
# - context_compressor：opencode 风格的短期上下文压缩。
memory_mapping = {
    'default_memory': DefaultMemory,
    'diversity': Diversity,
    'code_condenser': CodeCondenser,
    'refine_condenser': RefineCondenser,
    'context_compressor': ContextCompressor,
}


def get_memory_meta_safe(config: DictConfig,
                         key: str,
                         default_user_id: str | None = None):
    """安全地从 config 的某个字段中提取记忆元信息四元组。

    返回 (user_id, agent_id, run_id, memory_type) 四元组：
    - 字段缺失时返回 None，让上层调用方决定是否使用默认值；
    - 把 default_user_id 作为 user_id 的兜底，便于多用户场景维持隔离；
    - 通过 OmegaConf.create({}) 兜底防止 trigger_config 为 None。

    使用场景：
    DefaultMemory.search 中按 meta_infos 列表执行多次检索时，每个 meta_info 都是这种四元组形态。
    """
    if not hasattr(config, key):
        return None, None, None, None
    trigger_config = getattr(config, key, OmegaConf.create({}))
    user_id = getattr(trigger_config, 'user_id', default_user_id)
    agent_id = getattr(trigger_config, 'agent_id', None)
    run_id = getattr(trigger_config, 'run_id', None)
    memory_type = getattr(trigger_config, 'memory_type', None)
    return user_id, agent_id, run_id, memory_type
