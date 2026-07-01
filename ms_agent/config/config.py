# Copyright (c) Alibaba, Inc. and its affiliates.
"""
中文学习注释（模块概览）：
config 模块是 ms-agent 的"配置中枢"，把多源配置统一加工为 OmegaConf DictConfig：
- yaml 文件（agent.yaml / workflow.yaml）；
- .env 文件 + 系统环境变量；
- 命令行 --key value 参数；
- 用户传入的 env 字典。

合并优先级（高 → 低）：
    命令行 > env 字典 > .env > 系统环境变量 > yaml 默认值

提供两类抽象：
1. ConfigLifecycleHandler：用户自定义钩子，让 config 在 task 边界可被动态改写；
2. Config 工厂：from_task 一站式加载 + 合并 + prompt 文件解析。
"""
import argparse
import os.path
from abc import abstractmethod
from copy import deepcopy
from typing import Any, Dict, Union

from ms_agent.prompting import apply_prompt_files
from ms_agent.utils import get_logger
from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.basecontainer import BaseContainer

from modelscope import snapshot_download
from ..utils.constants import TOOL_PLUGIN_NAME
from .env import Env

logger = get_logger()


class ConfigLifecycleHandler:
    """配置生命周期钩子基类。

    中文学习注释：
    用户继承本类并覆写 task_begin/task_end，可在 Agent 任务边界动态调整 config。
    与 Callback 的区别：
    - Callback 操作 messages（对话内容）；
    - ConfigLifecycleHandler 操作 config（运行配置）。

    典型用法：
    - DagWorkflow 中每个 Agent 共用同一份 config，task_begin 时按 tag 注入差异化参数；
    - task_end 时把当前 Agent 的状态保存到 config，传给下游 Agent 使用。
    """

    def task_begin(self, config: DictConfig, tag: str) -> DictConfig:
        """Modify config when the task begins.

        Args:
            config(`DictConfig`): The config instance
            tag(`str`): The agent tag, you can handle multiple agents' config in one handler

        Returns:
            `DictConfig`: The modified config

        中文学习注释：
        在 LLMAgent.config_context 进入时调用。
        通过 tag 区分同一 handler 中处理多个 Agent 的不同分支。
        """
        return config

    def task_end(self, config: DictConfig, tag: str) -> DictConfig:
        """Modify config when the task ends, and config will be passed to the next agent in the workflow.

        If the next agent has its own config, this function will have no effect.

        Args:
            config(`DictConfig`): The config instance
            tag(`str`): The agent tag, you can handle multiple agents' config in one handler

        Returns:
            `DictConfig`: The modified config

        中文学习注释：
        在 LLMAgent.config_context 退出时调用。
        注意：如果下游 Agent 在 yaml 中显式指定了 agent_config，
        本方法的修改不会传递（下游会用自己的 config 覆盖）。
        """
        return config


class Config:
    """All tasks begin from a config

    中文学习注释：
    Config 是无实例工厂类，仅暴露 classmethod / staticmethod。
    核心 API：
    - from_task：解析 yaml + env + 命令行 → 完整 DictConfig；
    - is_workflow：判断当前 config 是 Agent 还是 Workflow；
    - convert_mcp_servers_to_json：把 yaml 中的 tools 转成 MCP 标准 JSON。
    """

    tag: str = ''
    # 4 种文件名约定：workflow.* 优先匹配 Workflow，agent.* 匹配 Agent。
    supported_config_names = [
        'workflow.yaml', 'workflow.yml', 'agent.yaml', 'agent.yml'
    ]

    @classmethod
    def from_task(cls,
                  config_dir_or_id: str,
                  env: Dict[str, str] = None) -> Union[DictConfig, ListConfig]:
        """Read a task config file and return a config object.

        Args:
            config_dir_or_id: The local task directory or an id in the modelscope repository.
            env: The extra environment variables except ones already been included
                in the environment or in the `.env` file.

        Returns:
            The config object.

        中文学习注释：
        加载流程（按顺序）：
        1. 路径不存在：当作 ModelScope repo id，自动 snapshot_download；
        2. 文件 vs 目录：路径是文件直接 OmegaConf.load，是目录则按 supported_config_names 找；
        3. 加载 .env + 环境变量 + 用户 env 字典 → 一并替换 config 中的占位符；
        4. argparse 解析命令行 --key value → 同样写回 config（优先级最高）；
        5. 填充 local_dir / name 默认字段，便于后续模块（如 AgentLoader）查找资源；
        6. apply_prompt_files：把 prompts/ 目录中的 .md 文件解析为 config.prompt.system 字符串。

        异常容忍：apply_prompt_files 失败仅静默跳过，不阻塞 config 加载。
        """
        if not os.path.exists(config_dir_or_id):
            # 路径不存在：尝试当作 ModelScope repo id 下载。
            config_dir_or_id = snapshot_download(config_dir_or_id)

        config = None
        name = None
        if os.path.isfile(config_dir_or_id):
            # 直接传文件路径：单 yaml 加载。
            config = OmegaConf.load(config_dir_or_id)
            name = os.path.basename(config_dir_or_id)
            config_dir_or_id = os.path.dirname(config_dir_or_id)
        else:
            # 目录路径：按支持名顺序查找首个存在的 yaml。
            for _name in Config.supported_config_names:
                config_file = os.path.join(config_dir_or_id, _name)
                if os.path.exists(config_file):
                    config = OmegaConf.load(config_file)
                    name = _name
                    break

        assert config is not None, (
            f'Cannot find any valid config file in {config_dir_or_id}, '
            f'supported configs are: {Config.supported_config_names}')
        envs = Env.load_env(env)
        # 第一轮替换：用 env 字典中的值替换 config 中的占位符。
        cls._update_config(config, envs)
        # 第二轮替换：命令行参数（优先级最高）。
        _dict_config = cls.parse_args()
        cls._update_config(config, _dict_config)
        # local_dir / name 是后续 AgentLoader 等模块定位资源的关键字段。
        config.local_dir = config_dir_or_id
        config.name = name
        config = cls.fill_missing_fields(config)
        # Prompt files: resolve config.prompt.system from prompts/ directory
        # if user didn't specify inline prompt.system.
        try:
            if isinstance(config, DictConfig):
                # 把 prompts/ 目录下的 markdown 文件解析为 config.prompt.system，
                # 实现 prompt 与 yaml 配置的解耦——便于版本管理和复用。
                config = apply_prompt_files(config)
        except Exception:
            # Never block config loading due to prompt resolving.
            pass
        return config

    @staticmethod
    def fill_missing_fields(config: DictConfig) -> DictConfig:
        """填充常见缺失字段为空容器，避免下游 hasattr 判空繁琐。

        中文学习注释：
        - tools 缺失 → DictConfig({})：避免 LLMAgent 读取 config.tools 时报 None；
        - callbacks 缺失 → ListConfig([])：让 register_callback_from_config 直接迭代空列表。
        """
        if not hasattr(config, 'tools') or config.tools is None:
            config.tools = DictConfig({})
        if not hasattr(config, 'callbacks') or config.callbacks is None:
            config.callbacks = ListConfig([])
        return config

    @staticmethod
    def is_workflow(config: DictConfig) -> bool:
        """判断 config 是 Workflow 还是 Agent。

        中文学习注释：
        通过文件名判断而不是字段判断：约定优于配置。
        """
        assert config.name is not None, 'Cannot find a valid name in this config'
        return config.name in [
            'workflow.yaml', 'workflow.yml', 'simple_workflow.yaml',
            'simple_workflow.yml'
        ]

    @staticmethod
    def parse_args() -> Dict[str, Any]:
        """从 sys.argv 解析未识别的 --key value 参数。

        中文学习注释：
        使用 parse_known_args 而非 parse_args：把 ms-agent CLI 已知参数过滤掉，
        把剩余 --key value 视为 config 覆盖项。
        例如 `python run.py --llm.temperature 0.7` 会写到 config.llm.temperature。
        """
        arg_parser = argparse.ArgumentParser()
        args, unknown = arg_parser.parse_known_args()
        _dict_config = {}
        if unknown:
            # 按位置成对解析：[--key1, val1, --key2, val2, ...]。
            for idx in range(1, len(unknown) - 1, 2):
                key = unknown[idx]
                value = unknown[idx + 1]
                assert key.startswith(
                    '--'), f'Parameter not correct: {unknown}'
                _dict_config[key[2:]] = value
        return _dict_config

    @staticmethod
    def _update_config(config: Union[DictConfig, ListConfig],
                       extra: Dict[str, str] = None):
        """递归遍历 config，用 extra 字典中的值替换匹配项。

        中文学习注释：
        三种替换策略：
        1. 完整路径匹配：current_path（如 'llm.temperature'）在 extra 中 → 替换；
        2. 同名字段匹配：last segment 与 extra key 大小写不敏感匹配 → 替换；
        3. 占位符替换：值形如 '<api_key>' 且 'api_key' 在 extra 中 → 替换为 extra['api_key']。

        类型转换：
        - temperature 自动转 float；
        - max_tokens 自动转 int；
        避免命令行字符串导致 LLM API 报参数类型错误。

        额外路径创建：
        若 extra 中含 'a.b.c' 但 config 中不存在该路径，会按需创建嵌套 DictConfig，
        让用户能通过命令行新增配置项（不仅是覆盖）。
        """
        if not extra:
            return config

        def traverse_config(_config: Union[DictConfig, ListConfig, Any],
                            path: str = ''):
            if isinstance(_config, DictConfig):
                for name, value in _config.items():
                    current_path = f'{path}.{name}' if path else name

                    if isinstance(value, BaseContainer):
                        traverse_config(value, current_path)
                    else:
                        if current_path in extra:
                            logger.info(
                                f'Replacing {current_path} with extra value.')
                            # Convert temperature to float and max_tokens to int if they're numeric strings
                            value_to_set = extra[current_path]
                            if name == 'temperature' and isinstance(
                                    value_to_set, str):
                                try:
                                    value_to_set = float(value_to_set)
                                except (ValueError, TypeError):
                                    pass
                            elif name == 'max_tokens' and isinstance(
                                    value_to_set, str):
                                try:
                                    value_to_set = int(value_to_set)
                                except (ValueError, TypeError):
                                    pass
                            setattr(_config, name, value_to_set)
                        # Find the key in extra that matches name (case-insensitive)
                        # 兼容大小写差异：例如 yaml 里写 ApiKey，env 里写 API_KEY。
                        elif (key_match := next(
                            (key
                             for key in extra if key.lower() == name.lower()),
                                None)) is not None:
                            logger.info(f'Replacing {name} with extra value.')
                            # Convert temperature to float and max_tokens to int if they're numeric strings
                            value_to_set = extra[key_match]
                            if name == 'temperature' and isinstance(
                                    value_to_set, str):
                                try:
                                    value_to_set = float(value_to_set)
                                except (ValueError, TypeError):
                                    pass
                            elif name == 'max_tokens' and isinstance(
                                    value_to_set, str):
                                try:
                                    value_to_set = int(value_to_set)
                                except (ValueError, TypeError):
                                    pass
                            setattr(_config, name, value_to_set)
                        # Handle placeholder replacement like <api_key>
                        # 占位符替换：让 yaml 里写 api_key: <api_key>，运行时由 env 注入。
                        elif (isinstance(value, str) and value.startswith('<')
                              and value.endswith('>')
                              and value[1:-1] in extra):
                            logger.info(f'Replacing {value} with extra value.')
                            setattr(_config, name, extra[value[1:-1]])

            elif isinstance(_config, ListConfig):
                for idx in range(len(_config)):
                    value = _config[idx]
                    if isinstance(value, BaseContainer):
                        traverse_config(value, path)
                    else:
                        if (isinstance(value, str) and value.startswith('<')
                                and value.endswith('>')
                                and value[1:-1] in extra):
                            logger.info(f'Replacing {value} with extra value.')
                            _config[idx] = extra[value[1:-1]]

        traverse_config(config)

        # 第二阶段：处理 extra 中存在但 config 中无对应字段的情况，按需创建嵌套结构。
        for key, value in extra.items():
            if '.' in key and not key.startswith('tools.'):
                parts = key.split('.')
                current = config
                # Navigate/create nested structure
                # 沿路径逐级创建空 DictConfig，最后一级写入值。
                for i, part in enumerate(parts[:-1]):
                    if not hasattr(current,
                                   part) or getattr(current, part) is None:
                        setattr(current, part, DictConfig({}))
                    current = getattr(current, part)
                final_key = parts[-1]
                if not hasattr(current, final_key) or getattr(
                        current, final_key) is None:
                    logger.info(f'Adding new config key: {key}')
                    # Convert temperature to float and max_tokens to int if they're numeric strings
                    value_to_set = value
                    if final_key == 'temperature' and isinstance(
                            value_to_set, str):
                        try:
                            value_to_set = float(value_to_set)
                        except (ValueError, TypeError):
                            pass
                    elif final_key == 'max_tokens' and isinstance(
                            value_to_set, str):
                        try:
                            value_to_set = int(value_to_set)
                        except (ValueError, TypeError):
                            pass
                    setattr(current, final_key, value_to_set)

        return None

    @staticmethod
    def convert_mcp_servers_to_json(
            config: Union[DictConfig,
                          ListConfig]) -> Dict[str, Dict[str, Any]]:
        """Convert the mcp servers to json mcp config.

        中文学习注释：
        把 ms-agent yaml 风格的 tools 配置转换为 MCP 标准 JSON 配置（mcpServers 字段）。
        - TOOL_PLUGIN_NAME 是约定保留名（如 file_system / code_executor），跳过；
        - server_config.mcp 默认 True，标记此 tool 通过 MCP 协议接入；
        - 输出可直接用于 ms_agent 的 mcp_config kwarg 或写入 mcp_server.json。
        """
        servers = {'mcpServers': {}}
        if getattr(config, 'tools', None):
            for server, server_config in config.tools.items():
                if server == TOOL_PLUGIN_NAME:
                    continue
                if getattr(server_config, 'mcp', True):
                    # deepcopy 避免共享引用：后续修改不会污染原始 config。
                    servers['mcpServers'][server] = deepcopy(server_config)
        return servers
