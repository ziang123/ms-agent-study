# Copyright (c) ModelScope Contributors. All rights reserved.
from abc import ABC, abstractmethod
from typing import List

from ms_agent.llm.utils import Message
from ms_agent.utils.constants import DEFAULT_OUTPUT_DIR
from omegaconf import DictConfig


class Memory(ABC):
    """The memory refine tool


    Memory 是 ms-agent 记忆系统的统一抽象。
    注意这里的"记忆"不是单一功能，而是所有会对 messages 做预处理/压缩/注入的模块总称。

    典型实现包括：
    - DefaultMemory：基于 mem0 的长期记忆检索与注入；
    - ContextCompressor：短期上下文压缩；
    - CodeCondenser / RefineCondenser：针对代码或历史消息的摘要压缩。

    架构意义：
    所有记忆组件都实现 run(messages) → messages，因此 LLMAgent 可以把多个 memory_tool 串成流水线，
    每个组件只负责一次消息变换，不需要知道前后还有哪些组件。
    """

    def __init__(self, config):
        self.config = config  # 全局配置树：具体记忆实现从 config.memory.<memory_type> 读取自己的参数。
        self.output_dir = getattr(self.config, 'output_dir',
                                  DEFAULT_OUTPUT_DIR)  # 记忆缓存、向量库、摘要文件的默认落盘根目录。
        self.base_config = None  # 预留字段：给需要保存底层服务配置的实现使用，例如 mem0/vector_store 配置。

    @abstractmethod
    async def run(self, messages: List[Message]) -> List[Message]:
        """Refine the messages

        Args:
            messages(`List[Message]`): The input messages

        Returns:
            The output messages

    
        run() 是所有记忆组件的唯一执行契约。
        输入和输出都是 Message 列表，说明记忆模块不会直接调用 LLM 主循环，也不会直接返回最终答案，
        它只负责在主模型生成前"改写上下文"。

        常见变换：
        - 在 system message 中注入相关长期记忆；
        - 删除或压缩过长的 tool 输出；
        - 将历史对话总结为一条 summary message；
        - 保留最近用户问题以避免压缩损失当前任务。
        """
        pass
