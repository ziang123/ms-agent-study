# Copyright (c) ModelScope Contributors. All rights reserved.
"""
LLM 是 ms-agent 的"大模型抽象基类"。
所有具体后端（OpenAI / Anthropic / DashScope / ModelScope / DeepSeek）都通过它统一接口暴露。

设计意义：
- LLMAgent 不依赖具体厂商 SDK，只面向 LLM 抽象编程；
- 切换后端只需改 yaml 中的 llm.service 字段；
- from_config 工厂分发：根据 service 字段反查 model_mapping 找到具体实现类。

retry_count 从环境变量读取：让运维侧能不改代码就调整 LLM 重试次数。
"""
import os
from abc import abstractmethod
from typing import Any, Dict, List, Optional

from ms_agent.config import Config
from omegaconf import DictConfig

from ..utils.constants import DEFAULT_RETRY_COUNT
from .utils import Message, Tool


class LLM:
    """LLM 后端抽象基类。

    具体子类只需实现 generate(messages, model, tools, **kwargs) 即可，
    其它生命周期、重试、配置加载都由基类与 from_config 工厂统一处理。
    """

    # 类级 retry_count：所有 LLM 子类共享；环境变量优先级最高，便于运维调参。
    retry_count = int(os.environ.get('LLM_RETRY_COUNT', DEFAULT_RETRY_COUNT))

    def __init__(self, config: DictConfig):
        """Initialize the model.

        Args:
            config: A omegaconf.DictConfig object.
        """
        self.config = config

    @abstractmethod
    def generate(self,
                 messages: List[Message],
                 model: Optional[str] = None,
                 tools: Optional[List[Tool]] = None,
                 **kwargs) -> Any:
        """Generate response by the given messages.

        Args:
            messages(`List[Message]`): The previous messages.
            model(`Optional[str]`): The model to use, use model in config if not specified
            tools(`List[Tool]`): The tools to use.
            **kwargs: Extra generation arguments.

        Returns:
            The response.

    
        子类必须实现的核心方法。返回类型为 Any 是有意为之：
        - 非流式：返回单个 Message；
        - 流式：返回 Iterator[Message]（每个 chunk 内容累加）；
        - 上层 LLMAgent.step 通过 self.stream 分支区分两种形态。
        """
        pass

    @classmethod
    def from_task(cls,
                  config_dir_or_id: str,
                  *,
                  env: Optional[Dict[str, str]] = None) -> Any:
        """Instantiate an LLM instance.

        Args:
            config_dir_or_id(`str`): The local task directory or id in the modelscope repository.
            env(`Optional[Dict[str, str]]`): The extra environment variables except ones already been included
                in the environment or in the `.env` file.

        Returns:
            The LLM instance.

    
        便捷入口：直接从 yaml 路径构造 LLM 实例。
        典型用法：脚本/单元测试中只需要 LLM，不想构造完整 Agent 时使用。
        """
        config = Config.from_task(config_dir_or_id, env)
        return cls.from_config(config)

    @classmethod
    def from_config(cls, config: DictConfig) -> Any:
        """Instantiate an LLM instance.

        Args:
            config(`DictConfig`): The omegaconf.DictConfig object.

        Returns:
            The LLM instance.

    
        工厂方法：按 config.llm.service 字段从 all_services_mapping 反查具体子类。
        - 命中映射：构造对应子类（OpenAI / Anthropic / DashScope 等）；
        - 未命中：默认走 OpenAI 兼容协议（适配自定义 OpenAI compatible endpoint）。

        这种"映射 + 默认 OpenAI 兼容"策略让 ms-agent 几乎能接入任何 LLM API，
        只要后端实现 OpenAI Chat Completion 接口规范。
        """
        from .model_mapping import all_services_mapping, OpenAI
        if config.llm.get('service') in all_services_mapping:
            return all_services_mapping[config.llm.service](config)
        else:
            # 兜底：未知 service 一律走 OpenAI 兼容协议，最大化兼容性。
            return OpenAI(config)
