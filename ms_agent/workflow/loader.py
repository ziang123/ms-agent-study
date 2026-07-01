# Copyright (c) ModelScope Contributors. All rights reserved.
"""
WorkflowLoader 是 Workflow 的"工厂"，与 AgentLoader 形成对偶：
- AgentLoader：把配置加工成 Agent 实例；
- WorkflowLoader：把配置加工成 Workflow 实例（含 Agent 子图）。

调用方（CLI / SDK）通常先用 WorkflowLoader.build 拿到 Workflow，再调用 wf.run(inputs)。
"""
from typing import Dict, Optional

from ms_agent.config.config import Config
from omegaconf import DictConfig, OmegaConf


class WorkflowLoader:
    """统一构造 Workflow 的工厂类。

    通过 config.type 字段分发到 ChainWorkflow / DagWorkflow / ResearchWorkflow 等具体实现。
    type 缺省时默认 ChainWorkflow，保证最简配置即可运行。
    """

    @classmethod
    def build(cls,
              config_dir_or_id: Optional[str] = None,
              config: Optional[DictConfig] = None,
              env: Optional[Dict[str, str]] = None,
              trust_remote_code: bool = False,
              **kwargs):
        """构造 Workflow 实例。

        与 AgentLoader.build 一致的多源配置合并流程：
        1. config_dir_or_id：读取 yaml 总配置；
        2. config：DictConfig 形式的内联覆盖；
        3. 二者并存时用 OmegaConf.merge，后者优先。

        分发逻辑：
        - chainworkflow：线性管道；
        - dagworkflow：依赖图；
        - researchworkflow：DeepResearch 风格（占位 TODO，未实现）。
        """
        wf_config: Optional[DictConfig] = None
        if config_dir_or_id is not None:
            wf_config: DictConfig = Config.from_task(config_dir_or_id, env)
        if config is not None:
            if wf_config is not None:
                # 双源合并：内联 DictConfig 优先级更高。
                wf_config = OmegaConf.merge(wf_config, config)
            else:
                wf_config = config

        from ms_agent.workflow.chain_workflow import ChainWorkflow
        from ms_agent.workflow.dag_workflow import DagWorkflow
        # 默认 ChainWorkflow：单 Agent 或线性多 Agent 任务的最简配置。
        wf_type = ChainWorkflow.WORKFLOW_NAME.lower()
        wf_type = getattr(wf_config, 'type', '').lower() or wf_type

        if wf_type == ChainWorkflow.WORKFLOW_NAME.lower():
            wf_instance = ChainWorkflow(
                config_dir_or_id=config_dir_or_id,
                config=wf_config,
                env=env,
                mcp_server_file=kwargs.get('mcp_server_file'),
                load_cache=kwargs.get('load_cache', False),
                trust_remote_code=trust_remote_code)
        elif wf_type == DagWorkflow.WORKFLOW_NAME.lower():
            wf_instance = DagWorkflow(
                config_dir_or_id=config_dir_or_id,
                config=wf_config,
                env=env,
                mcp_server_file=kwargs.get('mcp_server_file'),
                load_cache=kwargs.get('load_cache', False),
                trust_remote_code=trust_remote_code)
        elif wf_type == 'ResearchWorkflow'.lower():
            # TODO
            # 预留 DeepResearch 工作流类型，目前实现位于 workflow/deep_research/，
            # 通过专用入口而非此 loader 加载。
            raise NotImplementedError()
        else:
            raise ValueError(f'Unknown agent type: {wf_type}')

        return wf_instance
