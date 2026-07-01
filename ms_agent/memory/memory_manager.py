# Copyright (c) ModelScope Contributors. All rights reserved.
from typing import Dict

from ms_agent.memory import Memory, memory_mapping
from ms_agent.utils import get_logger
from ms_agent.utils.constants import DEFAULT_OUTPUT_DIR, DEFAULT_USER
from omegaconf import DictConfig

logger = get_logger()


class SharedMemoryManager:
    """Manager for shared memory instances across different agents.

    SharedMemoryManager 是跨 Agent 共享同一个 Memory 实例的"全局单例工厂"。

    为什么需要共享：
    - 多 Agent 协作时（DagWorkflow 内的 collector / analyst / aggregator），如果每个 Agent 都创建一份 mem0 实例，会产生重复连接、写冲突；
    - 长期记忆是"用户级"或"项目级"资源，更适合共享同一份持久化存储；
    - 避免每次 LLMAgent.load_memory 时都重新加载 embedding 模型与向量库。

    缓存键策略：
    使用 (memory_type, user_id, path) 三元组作为缓存键，意味着：
    - 同一类型、同一用户、同一路径的 Agent 共享同一份 Memory；
    - 修改任一字段都会得到独立实例。
    """
    _instances: Dict[str, Memory] = {}  # 类级缓存：进程内全局共享。

    @classmethod
    async def get_shared_memory(cls, config: DictConfig,
                                mem_instance_type: str) -> Memory:
        """Get or create a shared memory instance based on configuration.

        
        获取或创建共享 Memory 实例。
        - 命中缓存：直接复用，避免重复初始化；
        - 未命中：调用 memory_mapping[type] 构造新实例并写入缓存。

        注意：本方法是 async 的，但内部并未真正使用 await；
        签名保留 async 是为了兼容上游调用链（如 LLMAgent.load_memory），让未来扩展异步初始化时无需改签名。
        """
        user_id: str = getattr(config, 'user_id', DEFAULT_USER)
        path: str = getattr(config, 'path', DEFAULT_OUTPUT_DIR)

        # 三元组缓存键：保证不同维度的隔离同时支持复用。
        key = f'{mem_instance_type}_{user_id}_{path}'

        if key not in cls._instances:
            logger.info(f'Creating new shared memory instance for key: {key}')
            # 通过 memory_mapping 实例化对应类型的 Memory 子类。
            cls._instances[key] = memory_mapping[mem_instance_type](config)
        else:
            logger.info(
                f'Reusing existing shared memory instance for key: {key}')

        return cls._instances[key]

    @classmethod
    def clear_shared_memory(cls, config: DictConfig, mem_instance_type: str):
        """Clear shared memory instances. If config is provided, clear specific instance.

        
        提供两种清理粒度：
        - config=None：清空所有共享实例，常用于测试；
        - config 非空：按三元组键清掉特定实例，避免误伤其它 Agent 的记忆。
        """
        if config is None:
            cls._instances.clear()
            logger.info('Cleared all shared memory instances')
        else:
            user_id = getattr(config, 'user_id', DEFAULT_USER)
            path: str = getattr(config, 'path', DEFAULT_OUTPUT_DIR)
            key = f'{mem_instance_type}_{user_id}_{path}'

            if key in cls._instances:
                del cls._instances[key]
                logger.info(f'Cleared shared memory instance for key: {key}')
            else:
                logger.warning(
                    f'No shared memory instance found for key: {key}')
