# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块为阿里云 DashScope（灵积平台）的 LLM 适配器，主要用于通义千问（Qwen）系列模型。

为什么独立成模块：
- DashScope 平台对外提供 OpenAI 兼容接口，可直接复用 OpenAI 适配器的核心逻辑；
- 但 DashScope 在"长输出截断续写"的处理上有特殊协议（partial 字段），需要独立实现；
- 把"差异点"集中在一个文件，便于维护。

架构意义：
- 继承自 OpenAI 类，是典型的"Adapter Pattern"；
- 同时也是"Override Specific Method"模式：仅重写差异方法 _call_llm_for_continue_gen；
- 通过 model_mapping.all_services_mapping['dashscope'] 注册到工厂，被 LLM.from_config 创建。
"""
from typing import List

from ms_agent.llm.openai_llm import OpenAI
from ms_agent.llm.utils import Message, Tool
from ms_agent.utils.constants import get_service_config
from omegaconf import DictConfig


class DashScope(OpenAI):
    """阿里云 DashScope（灵积）平台客户端。

    中文学习注释：
    继承策略：
    - 复用 OpenAI 父类的协议实现（chat/stream/tool calling 等）；
    - 仅在 __init__ 中切换 base_url 为 DashScope 端点；
    - 重写 _call_llm_for_continue_gen 以支持 DashScope 特有的"长文本续写"协议。

    特殊能力：
    - DashScope 支持"partial response"模式：当模型输出被 max_tokens 截断时，
      可以传回 partial=True 的最后一条 assistant 消息让模型继续生成；
    - 这种续写在 OpenAI 协议中没有标准做法，是 DashScope 独有的扩展。
    """

    def __init__(self, config: DictConfig):
        super().__init__(
            config,
            # base_url 优先取用户配置的 dashscope_base_url，否则用 constants 中的默认端点；
            # 默认端点指向阿里云公网 API。
            base_url=config.llm.dashscope_base_url
            or get_service_config('dashscope').base_url,
            api_key=config.llm.dashscope_api_key)

    def _call_llm_for_continue_gen(self,
                                   messages: List[Message],
                                   new_message,
                                   tools: List[Tool] = None,
                                   **kwargs):
        """续写被截断的长输出（DashScope 专属能力）。

        中文学习注释：
        当上一次响应因 max_tokens 截断时，DashScope 允许把"半完成"的 assistant 消息
        作为输入继续生成，前提是设置 partial=True 标记。

        关键逻辑：
        1. 如果末条消息已是 partial（说明本轮还在续写中）：
           - reasoning_content / content 用追加方式合并（而非替换）；
           - tool_calls 也累积合并，因为可能跨越多次续写才完成完整 JSON；
        2. 如果末条不是 partial（首次续写）：把新消息追加到末尾并打上 partial=True 标记；
        3. 调用父类 _call_llm 重新发起请求，模型会从 partial assistant 消息继续输出。

        参考文档：阿里云灵积「Partial Mode」官方文档。
        """
        # ref: https://bailian.console.aliyun.com/?tab=doc#/doc/?type=model&url=https%3A%2F%2Fhelp.aliyun.com%2Fdocument_detail%2F2862210.html&renderType=iframe # noqa
        if messages and messages[-1].to_dict().get('partial', False):
            # 续写场景：把新生成内容拼接到 partial 消息上。
            messages[-1].reasoning_content += new_message.reasoning_content
            messages[-1].content += new_message.content
            if new_message.tool_calls:
                if messages[-1].tool_calls:
                    # tool_calls 也是流式增量，可能跨越多个 partial 段才能拼完整 JSON。
                    messages[-1].tool_calls += new_message.tool_calls
                else:
                    messages[-1].tool_calls = new_message.tool_calls
        else:
            # 首次续写：把新消息追加并打上 partial 标记，告诉服务端"这不是完整消息"。
            messages.append(new_message)
            messages[-1].partial = True

        # format_input_message 会把内部 Message 对象序列化成 DashScope 期望的 JSON 形态。
        messages = self.format_input_message(messages)
        return self._call_llm(messages=messages, tools=tools, **kwargs)
