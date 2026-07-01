# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
CodeAgent 是与 LLMAgent 平级的另一种 Agent 形态：
- LLMAgent：以 LLM 为大脑，按 ReAct 循环驱动；
- CodeAgent：把"一段确定性代码"作为 Agent，便于在 Workflow 中插入预处理/数据清洗等非 LLM 节点。

应用场景：
DagWorkflow 里偶有"非智能"节点——例如把上游 LLM 输出的 JSON 解析、向 DB 写入、调用纯算法。
此时用 CodeAgent + 外部 .py 文件即可，不必让 LLM 处理。
"""
from typing import Any, List, Union

from ms_agent.llm import Message
from omegaconf import DictConfig

from .base import Agent


class CodeAgent(Agent):
    """A code class can be executed in a `CodeAgent` in a workflow

    中文学习注释：
    CodeAgent 是 Agent 抽象的"代码节点"实现：
    - 不调用 LLM，没有 ReAct 循环；
    - 业务方继承本类并覆写 execute_code() 即可写出自定义逻辑；
    - 通过 AgentLoader 的外部代码加载机制接入工作流。
    """

    AGENT_NAME = 'CodeAgent'

    def __init__(self,
                 config: DictConfig,
                 tag: str,
                 trust_remote_code: bool = False,
                 **kwargs):
        super().__init__(config, tag, trust_remote_code, **kwargs)
        self.load_cache = kwargs.get('load_cache', False)

    async def run(self, inputs: Union[str, List[Message]],
                  **kwargs) -> List[Message]:
        """Run the external code. Default implementation here does nothing.

        Args:
            inputs(`Union[str, List[Message]]`): The inputs can be a prompt string,
                or a list of messages from the previous agent

        Returns:
            The messages to output to the next agent

        中文学习注释：
        与 LLMAgent.run 形成对偶接口：
        - 优先尝试 read_history 复用缓存（避免重复执行确定性代码）；
        - 命中缓存：直接返回历史 messages；
        - 未命中：调用 execute_code（默认空实现，子类覆写）→ save_history 落盘。
        """
        _config = None
        _messages = None
        if self.load_cache:
            _config, _messages = self.read_history(inputs)
        if _config is not None and _messages is not None:
            self.config = _config
            return _messages
        messages = await self.execute_code(inputs, **kwargs)
        self.save_history(messages, **kwargs)
        return messages

    async def execute_code(self, inputs: Union[str, List[Message]],
                           **kwargs) -> List[Message]:
        """子类覆写入口：默认实现是 identity（直接返回输入）。

        中文学习注释：
        基类提供"占位实现"是有意为之：
        - 子类未覆写时仍能跑通 workflow（identity 节点常用于桥接）；
        - 业务方实现自定义逻辑时只需关注 execute_code，不必处理缓存/历史。
        """
        return inputs
