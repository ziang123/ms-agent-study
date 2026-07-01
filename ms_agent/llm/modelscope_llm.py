# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块为 ModelScope（魔搭社区）推理服务的 LLM 适配器。

为什么独立成模块：
- ModelScope 平台对外暴露的是"OpenAI 兼容"接口（chat/completions），可直接复用 OpenAI 适配器；
- 但 base_url、api_key 来源、默认配额等差异需要通过子类化封装；
- 把"差异点"集中在一个文件，便于维护。

架构意义：
- 继承自 OpenAI 类，是典型的"Adapter Pattern"：把 ModelScope 适配成 OpenAI 协议；
- 通过 model_mapping.all_services_mapping['modelscope'] 注册到工厂，被 LLM.from_config 创建。
"""
from ms_agent.llm.openai_llm import OpenAI
from ms_agent.utils.constants import get_service_config
from omegaconf import DictConfig


class ModelScope(OpenAI):
    """ModelScope 推理服务客户端。

    中文学习注释：
    继承策略：
    - 不重写任何 chat/stream 方法，完全复用 OpenAI 父类的 OpenAI 协议实现；
    - 仅在 __init__ 中替换 base_url 和 api_key，让请求发往 ModelScope 服务端点；
    - 这种"轻量子类化"是新增 OpenAI 协议兼容服务（vLLM/Together/Groq 等）的推荐范式。
    """

    def __init__(self, config: DictConfig):
        # 强校验：modelscope_api_key 必须显式提供，否则直接报错；
        # 因为 ModelScope 服务端会因鉴权失败返回 401，提前 assert 给出清晰提示。
        assert hasattr(
            config.llm, 'modelscope_api_key'
        ) and config.llm.modelscope_api_key is not None, 'Please provide `modelscope_api_key` in env or cmd.'
        super().__init__(
            config,
            # base_url 优先取用户配置，未配置时回落到 constants 中的默认值；
            # 允许用户指向私有部署的 ModelScope 实例。
            base_url=config.llm.modelscope_base_url
            or get_service_config('modelscope').base_url,
            api_key=config.llm.modelscope_api_key)
