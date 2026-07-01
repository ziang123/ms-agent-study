# Copyright (c) ModelScope Contributors. All rights reserved.
"""
Workflow 是 ms-agent 的"多 Agent 编排"抽象基类。
它把"任务如何被多个 Agent 协作完成"作为一等公民对外暴露，子类只需实现：
- build_workflow：根据 config 把 Agent 拼装成执行图（链/DAG）；
- run：按图驱动 Agent 执行，传递消息。

设计意义：
- 与 Agent 解耦：Agent 关心"如何做一件事"，Workflow 关心"何时谁来做"；
- 支持多种拓扑：ChainWorkflow（线性管道）、DagWorkflow（依赖图）、未来可扩展并行/条件分支等；
- 配置驱动：所有 Agent 节点都从 yaml 加载，无需修改代码即可调整流程。
"""
from abc import ABC, abstractmethod
from typing import Dict, Optional

from ms_agent.config import Config
from omegaconf import DictConfig


class Workflow(ABC):
    """Base class for workflows that define a sequence of agent-based processing steps.

    A workflow manages the execution flow of multiple agents, each responsible for
    a specific task in the overall process. Subclasses should implement the `run` method.

    Args:
        config_dir_or_id (str): Path or ID to a directory containing the workflow configuration.
        config (DictConfig): Direct configuration dictionary for the workflow.
        env (Dict[str, str]): Environment variables used when loading the config.
        trust_remote_code (bool): Whether to allow loading of remote code. Defaults to False.
        **kwargs: Additional configuration options, including:
            - load_cache (bool): Whether to use cached results from previous runs. Default is True.
            - mcp_server_file (Optional[str]): Path to an MCP server file if needed. Default is None.


    Workflow 抽象基类的核心字段：
    - workflow_chains：build_workflow 填充的执行图，子类可定义为 list/DAG/dict 等；
    - load_cache：让所有节点共享同一个缓存开关，便于整条链路从中断处续跑；
    - mcp_server_file：MCP 配置全局共享，避免每个 Agent 重复初始化 MCP server。
    """

    def __init__(self,
                 config_dir_or_id: Optional[str] = None,
                 config: Optional[DictConfig] = None,
                 env: Optional[Dict[str, str]] = None,
                 trust_remote_code: bool = False,
                 **kwargs):
        if config_dir_or_id is None:
            self.config = config
        else:
            # 从 yaml 加载 workflow 总配置（含每个 Agent 的子配置）。
            self.config = Config.from_task(config_dir_or_id, env)
        self.config_dir_or_id = config_dir_or_id
        self.trust_remote_code = trust_remote_code
        self.load_cache = kwargs.get('load_cache', False)
        self.mcp_server_file = kwargs.get('mcp_server_file', None)
        self.env = env
        self.workflow_chains = []  # 子类填充：可以是 list（链式）或 dict（DAG）。
        # 构造时立即建图：把 yaml 中声明的 Agent 节点实例化并组织成可执行图。
        self.build_workflow()

    @abstractmethod
    def build_workflow(self):
        """Build the execution chain based on the configuration.

    
        子类必须实现的"建图"方法。
        典型实现：遍历 config.workflow 列表，对每个节点调用 AgentLoader.build，
        把 Agent 实例按依赖关系组织成 self.workflow_chains。
        """
        pass

    @abstractmethod
    async def run(self, inputs, **kwargs):
        """子类必须实现的"驱动"方法。

    
        - inputs：起始 prompt 或 message 列表；
        - 返回：最终 Agent 的输出消息列表。
        实现时通常按 build_workflow 构造的图遍历，把上一节点输出作为下一节点输入。
        """
        pass
