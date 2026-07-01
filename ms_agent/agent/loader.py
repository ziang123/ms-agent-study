# Copyright (c) ModelScope Contributors. All rights reserved.
"""
AgentLoader 是 ms-agent 的"Agent 工厂"——把 yaml 配置 / 远程仓库 ID / 内联 DictConfig
统一加工成可执行的 Agent 实例。

设计意义：
- 解耦"如何构造 Agent"与"Agent 内部逻辑"：调用方只关心 build()，无需关心 Config/类型分发；
- 支持三种来源：本地目录、ModelScope repo、纯 DictConfig；
- 支持外部 .py 自定义 Agent 类（trust_remote_code 闸门）。
"""
import importlib
import inspect
import os
import sys
from typing import Dict, Optional

from ms_agent.config.config import Config
from ms_agent.utils.constants import DEFAULT_AGENT_FILE, DEFAULT_TAG
from omegaconf import DictConfig, OmegaConf

from .base import Agent


class AgentLoader:
    """统一构造 Agent 的工厂类。

    AgentLoader 只暴露一个 classmethod `build`，按以下优先级解析配置：
        config_dir_or_id（本地路径 / ModelScope repo）→ DictConfig（覆盖文件配置）
            → tag/trust_remote_code 等运行参数注入
            → 根据 agent_type / code_file 分发到 LLMAgent / CodeAgent / 外部自定义类。
    """

    @classmethod
    def build(cls,
              config_dir_or_id: Optional[str] = None,
              config: Optional[DictConfig] = None,
              env: Optional[Dict[str, str]] = None,
              tag: Optional[str] = None,
              trust_remote_code: bool = False,
              **kwargs) -> Agent:
        """构造 Agent 实例。

        多源配置合并策略：
        1. 仅传 config_dir_or_id：从目录/repo 读 agent.yaml；
        2. 仅传 config：直接使用 DictConfig；
        3. 都传：先读文件再用 config 覆盖（OmegaConf.merge），便于 SDK 用户局部覆写。
        env 字典在 from_task 中作为 ${env:KEY} 插值变量来源。
        """
        agent_config: Optional[DictConfig] = None
        if config_dir_or_id is not None:
            if not os.path.exists(config_dir_or_id):
                # 路径不存在：当作 ModelScope repo id，自动 snapshot_download。
                from modelscope import snapshot_download
                config_dir_or_id = snapshot_download(config_dir_or_id)
            agent_config: DictConfig = Config.from_task(config_dir_or_id, env)
        if config is not None:
            if agent_config is not None:
                # 文件 + 字典 双源合并：字典优先级更高（OmegaConf.merge 后值覆盖）。
                agent_config = OmegaConf.merge(agent_config, config)
            else:
                agent_config = config

        # tag 优先级：显式参数 > config 字段 > DEFAULT_TAG。
        if tag is None:
            agent_tag = getattr(agent_config, 'tag', None) or DEFAULT_TAG
        else:
            agent_tag = tag
        agent_config.tag = agent_tag
        agent_config.trust_remote_code = trust_remote_code
        # local_dir 用于外部 py 模块解析与 callbacks 加载，统一在此填充。
        if getattr(agent_config, 'local_dir',
                   None) is None and config_dir_or_id is not None:
            agent_config.local_dir = config_dir_or_id

        from .llm_agent import LLMAgent
        from .code_agent import CodeAgent
        agent_type = LLMAgent.AGENT_NAME
        # code_file 三级解析：kwargs > config > local_dir 下的默认 agent.py。
        if 'code_file' in kwargs:
            code_file = kwargs.pop('code_file')
        elif agent_config is not None:
            agent_type = getattr(agent_config, 'type',
                                 '').lower() or agent_type.lower()
            code_file = getattr(agent_config, 'code_file', None)
        else:
            assert getattr(agent_config, 'local_dir', None) is not None
            code_file = os.path.join(
                getattr(agent_config, 'local_dir', ''), DEFAULT_AGENT_FILE)

        if code_file is not None:
            # 走外部代码路径：业务自定义的 Agent 子类。
            agent_instance = cls._load_external_code(agent_config, code_file,
                                                     **kwargs)
        else:
            assert agent_config is not None
            # 内置类型分发：按字符串映射到 LLMAgent / CodeAgent。
            if agent_type == LLMAgent.AGENT_NAME.lower():
                agent_instance = LLMAgent(agent_config, agent_tag,
                                          trust_remote_code, **kwargs)
            elif agent_type == CodeAgent.AGENT_NAME.lower():
                agent_instance = CodeAgent(agent_config, agent_tag,
                                           trust_remote_code, **kwargs)
            else:
                raise ValueError(f'Unknown agent type: {agent_type}')
        return agent_instance

    @classmethod
    def _load_external_code(cls, config, code_file, **kwargs) -> 'Agent':
        """动态加载用户自定义的 Agent 子类。

        外部代码加载需要满足两条件：
        1. trust_remote_code=True（用户显式同意运行不可信代码，安全闸门）；
        2. local_dir 已知（确定 .py 文件搜索路径）。

        加载步骤：
        - 把 local_dir / 子目录追加到 sys.path；
        - 卸载已存在的同名模块（保证 importlib 能拿到最新版本）；
        - importlib 加载模块；
        - 反射找到第一个继承 Agent 的类；
        - 用 (config, tag, trust_remote_code) 实例化。

        清理：仅从 sys.path 弹出本次插入的子目录路径，避免污染全局解析顺序。
        """
        assert code_file is not None, 'Code file cannot be None'
        assert config.trust_remote_code, (
            f'[External Code]A code file is required to run in the LLMAgent: {code_file}'
            f'\nThis is external code, if you trust this code file, '
            f'please specify `--trust_remote_code true`')
        subdir = os.path.dirname(code_file)
        code_file = os.path.basename(code_file)
        local_dir = config.local_dir
        assert local_dir is not None, 'Using external py files, but local_dir cannot be found.'
        if subdir:
            subdir = os.path.join(local_dir, subdir)  # noqa
        if local_dir not in sys.path:
            sys.path.insert(0, local_dir)
        subdir_inserted = False
        if subdir and subdir not in sys.path:
            sys.path.insert(0, subdir)
            subdir_inserted = True
        if code_file.endswith('.py'):
            code_file = code_file[:-3]
        if code_file in sys.modules:
            # 强制重新加载：避免缓存导致用户改动不生效。
            del sys.modules[code_file]
        code_module = importlib.import_module(code_file)
        module_classes = {
            name: agent_cls
            for name, agent_cls in inspect.getmembers(code_module,
                                                      inspect.isclass)
        }
        agent_instance = None
        for name, agent_cls in module_classes.items():
            # 查找模块内继承自 Agent 且定义于本文件的子类（排除间接导入的基类）。
            if Agent in agent_cls.__mro__[
                    1:] and agent_cls.__module__ == code_file:
                agent_instance = agent_cls(
                    config,
                    config.tag,
                    trust_remote_code=config.trust_remote_code,
                    **kwargs)
                break
        assert agent_instance is not None, f'Cannot find a proper agent class in the external code file: {code_file}'
        if subdir_inserted:
            # 仅清理本次插入的 subdir，避免影响后续模块查找路径。
            sys.path.pop(0)
        return agent_instance
