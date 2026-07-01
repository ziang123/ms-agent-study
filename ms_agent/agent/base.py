# Copyright (c) ModelScope Contributors. All rights reserved.
import os
from abc import ABC, abstractmethod
from typing import Any, AsyncGenerator, List, Tuple, Union

from ms_agent.llm import Message
from ms_agent.utils import read_history, save_history
from ms_agent.utils.constants import DEFAULT_OUTPUT_DIR, DEFAULT_RETRY_COUNT
from omegaconf import DictConfig


class Agent(ABC):
    """
    Base class for all agents. Make sure your custom agents are derived from this class.
    Args:
        config (DictConfig): Pre-loaded configuration object.

    Agent 是整个 ms-agent 框架最上层的执行抽象。
    它不关心 LLM、工具、记忆、RAG 的具体实现，只规定：
    1. 每个 Agent 必须有统一的配置对象 config；
    2. 每个 Agent 必须实现 run() 作为任务入口；
    3. 每个 Agent 都拥有 output_dir 与历史读写能力。

    架构意义：
    - 这是典型的 Template Interface / 抽象基类设计。
    - LLMAgent、Workflow 中的子 Agent 都可以被统一调度，因为它们共享 run() 契约。
    - 具体能力组合（LLM、ToolManager、Memory、RAG）被下沉到子类，避免基类膨胀。
    """

    retry_count = int(os.environ.get('AGENT_RETRY_COUNT', DEFAULT_RETRY_COUNT))

    def __init__(self,
                 config: DictConfig,
                 tag: str,
                 trust_remote_code: bool = False,
                 **kwargs):
        """
         Base class for all agents. Provides core functionality such as configuration loading,
         lifecycle handling via external code, and defining the interface for agent execution.

         The agent can be initialized either with a config object directly or by loading from a config directory or ID.
         If external code (e.g., custom handlers) is involved, the agent must be explicitly trusted via
         `trust_remote_code=True`.

         Base class for all agents. Make sure your custom agents are derived from this class.
         Args:
             config (DictConfig): Pre-loaded configuration object.
             tag (str): A custom tag for identifying this agent run.
             trust_remote_code (bool): Whether to allow loading of external code (e.g., custom handler modules).

         这个构造函数只初始化 Agent 生命周期中最基础、最稳定的字段。
         它刻意不初始化 LLM、工具、记忆等重型对象，因为这些对象通常需要异步连接、外部 API key、MCP server 或沙箱环境。

         字段含义：
         - config：整棵配置树，后续所有子系统都从这里读取自己的局部配置。
         - tag：当前 Agent 的身份标识，用于日志、历史记录、workflow 节点区分。
         - trust_remote_code：远程/外部 Python 代码执行闸门，是安全边界核心字段。
         - output_dir：所有文件输出、历史缓存、工具产物的默认工作目录。
         """
        self.config = config  # 全局配置树：子类会继续从中读取 llm/tools/memory/rag 等局部配置。
        self.tag = tag  # 当前 Agent 实例的逻辑名称，用于日志前缀、历史文件命名和 workflow 区分节点。
        self.trust_remote_code = trust_remote_code  # 外部代码执行授权位；未开启时禁止加载自定义 handler/callback/tool 插件。
        self.config.tag = tag  # 把运行态 tag 回写到配置，保证下游组件只拿 config 也能知道当前 Agent 身份。
        self.config.trust_remote_code = trust_remote_code  # 将安全授权状态同步给配置驱动的动态加载逻辑。
        self.output_dir = getattr(self.config, 'output_dir',
                                  DEFAULT_OUTPUT_DIR)  # 所有持久化产物的根目录：历史、文件工具输出、memory 缓存等默认落在这里。

    @abstractmethod
    async def run(
            self, inputs: Union[str, List[Message]], **kwargs
    ) -> Union[List[Message], AsyncGenerator[List[Message], Any]]:
        """
        Main method to execute the agent.

        This method should define the logic of how the agent processes input and generates output messages.

        Args:
            inputs (Union[str, List[Message]]): Input data for the agent. Can be a raw string prompt,
                                                or a list of previous interaction messages.
        Returns:
            List[Message]: A list of message objects representing the agent's response or interaction history.

        Raises:
            NotImplementedError: Must be implemented by subclasses.

        run() 是所有 Agent 的唯一统一入口。
        调用方不需要知道 Agent 内部是单轮 LLM、工具循环、DAG 工作流还是多 Agent 协作，只要调用 run() 即可。

        返回类型同时支持：
        - List[Message]：非流式完整返回；
        - AsyncGenerator[List[Message], Any]：流式运行时逐步产出消息状态。

        架构意义：
        该接口把"Agent 可执行性"抽象成同一协议，使 workflow 可以把任意 Agent 当作节点进行组合。
        """
        raise NotImplementedError()

    def read_history(self, messages: Any,
                     **kwargs) -> Tuple[DictConfig, List[Message]]:
        # 读取当前 output_dir + tag 对应的历史记录；tag 是多 Agent 场景下区分不同节点历史的关键。
        return read_history(self.output_dir, self.tag)

    def save_history(self, messages: Any, **kwargs):
        # save_history 是可配置开关：批处理/测试场景可关闭，避免污染 output_dir。
        if not getattr(self.config, 'save_history', True):
            return
        # 持久化时同时保存 config 与 messages，方便后续 load_cache 或调试重放。
        save_history(self.output_dir, self.tag, self.config, messages)

    def next_flow(self, idx: int) -> int:
        """Used in workflow, decide which agent goes next.

        这是 Workflow 编排层的默认流转策略：当前节点执行完后进入下一个节点。
        子类可以重写此方法实现条件跳转、分支路由或循环控制。
        """
        return idx + 1
