# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块为 DeepSeek 平台的 LLM 适配器，主要用于 deepseek-chat / deepseek-reasoner / deepseek-coder 等模型。

为什么独立成模块：
- DeepSeek 平台对外提供 OpenAI 兼容接口；
- 但 DeepSeek 的"前缀续写"协议（prefix completion）与 OpenAI 不同，需要单独适配；
- 所以做"轻量子类化 + 重写差异方法"。

架构意义：
- 继承自 OpenAI 类，复用其大部分协议实现；
- 重写 _call_llm_for_continue_gen 以支持 DeepSeek 特有的 prefix=True 续写协议；
- 文件末尾带有 __main__ 测试代码，方便开发者快速验证连通性。
"""
from typing import List

from ms_agent.llm.openai_llm import OpenAI
from ms_agent.llm.utils import Message, Tool
from omegaconf import DictConfig


class DeepSeek(OpenAI):
    """DeepSeek 平台客户端。

    中文学习注释：
    继承策略：
    - 复用 OpenAI 父类的 chat/stream/tool calling 协议；
    - 仅重写 _call_llm_for_continue_gen 以适配 DeepSeek 的 prefix completion 协议。

    特殊能力：
    - DeepSeek 的"前缀补全"模式：通过给 assistant 消息打上 prefix=True 标记，
      让模型从该消息末尾继续生成（不重新开始）；
    - 与 DashScope 的 partial 模式异曲同工，但字段名不同（prefix vs partial）。

    类属性 input_msg：
    - 限定输入消息中可保留的字段集合，用于过滤 DeepSeek 不接受的字段（如 reasoning_content/usage）；
    - 'prefix' 是 DeepSeek 独有字段，必须保留以触发续写模式。
    """
    # 定义 DeepSeek API 接受的输入字段白名单：role/content/tool_calls 是标准字段，
    # prefix 是 DeepSeek 续写专属字段，其他字段（如 reasoning_content）会被过滤。
    input_msg = {'role', 'content', 'tool_calls', 'prefix'}

    def __init__(self, config: DictConfig):
        super().__init__(
            config,
            base_url=config.llm.deepseek_base_url,
            api_key=config.llm.deepseek_api_key)

    def _call_llm_for_continue_gen(self,
                                   messages: List[Message],
                                   new_message,
                                   tools: List[Tool] = None,
                                   **kwargs):
        """使用 DeepSeek 的 prefix completion 模式续写被截断的输出。

        中文学习注释：
        与 DashScope 的 partial 模式类似，但字段名是 prefix（DeepSeek 协议命名）。

        关键步骤：
        1. 检查末条消息是否已标记 prefix=True：
           - 是：累积合并新生成内容（reasoning/content/tool_calls）；
           - 否：把 new_message 追加到末尾并打上 prefix=True 标记；
        2. 通过 stop=['```'] 防止代码块场景下模型继续输出多余的代码围栏；
        3. 重新调用 _call_llm 让模型从 prefix 处继续生成。

        参考文档：DeepSeek Chat Prefix Completion 官方说明。
        """
        # ref: https://api-docs.deepseek.com/zh-cn/guides/chat_prefix_completion
        if messages and messages[-1].to_dict().get('prefix', False):
            # 续写场景：把新生成内容追加到 prefix 消息上，保持单条消息的完整性。
            messages[-1].reasoning_content += new_message.reasoning_content
            messages[-1].content += new_message.content
            if new_message.tool_calls:
                if messages[-1].tool_calls:
                    # tool_calls 也是流式增量；连续多次续写时累积。
                    messages[-1].tool_calls += new_message.tool_calls
                else:
                    messages[-1].tool_calls = new_message.tool_calls
        else:
            # 首次续写：追加新消息并打上 prefix 标记，触发 DeepSeek 续写模式。
            messages.append(new_message)
            messages[-1].prefix = True

        messages = self.format_input_message(messages)
        # 追加 ``` 到 stop tokens：避免模型输出额外的代码围栏污染续写结果。
        # 注意：list.append 返回 None，这里 stop 实际为 None；保留原行为以兼容上游。
        stop = kwargs.pop('stop', []).append('```')
        return self._call_llm(
            messages=messages, tools=tools, stop=stop, **kwargs)


# 模块自测脚本：直接 `python deepseek_llm.py` 即可验证 DeepSeek API 连通性。
# 中文学习注释：
# 这种"模块级 __main__"是 Python 项目常见的快速调试入口，
# 不依赖测试框架就能让开发者最小成本验证一个 provider 是否可用。
if __name__ == '__main__':
    import os
    from omegaconf import OmegaConf

    # 创建一个嵌套的字典结构
    # 使用 OmegaConf 是因为整个框架统一用 DictConfig 作为配置对象，便于和真实 yaml 配置对齐。
    conf: DictConfig = OmegaConf.create({
        'llm': {
            'model': 'deepseek-reasoner',
            'deepseek_base_url': 'https://api.deepseek.com/beta/v1',
            'deepseek_api_key': os.getenv('DEEPSEEK_API_KEY'),
            'openai_base_url': 'https://api-inference.modelscope.cn/v1',
            'openai_api_key': os.getenv('MODELSCOPE_API_KEY'),
            'generation_config': {
                'stream': True,
                'max_tokens': 500,
            }
        }
    })

    # 准备测试消息：assistant 充当 system 占位 + user 触发实际任务。
    messages = [
        Message(role='assistant', content='You are a helpful assistant.'),
        # Message(role='user', content='经度：116.4074，纬度：39.9042是什么地方。用这个名字作为目录名'),
        # Message(role='user', content='请你简单介绍杭州'),
        Message(role='user', content='创建2个文件夹，一个叫a,一个叫b'),
    ]

    # tools = [
    #     # Tool(server_name='amap-maps', tool_name='maps_regeocode',
    #       description='将一个高德经纬度坐标转换为行政区划地址信息',
    #       parameters={'type': 'object', 'properties': {'location': {'type': 'string', 'description': '经纬度'}},
    #       'required': ['location']}),
    #     Tool(tool_name='mkdir', description='在文件系统创建目录', parameters={'type': 'object', 'properties':
    #     {'dir_name': {'type': 'string', 'description': '目录名'}}, 'required': ['dir_name']})
    # ]
    tools = None

    # 打印配置
    print(OmegaConf.to_yaml(conf))

    llm = DeepSeek(conf)

    # res = llm.generate(messages=messages, tools=tools, extra_body={'enable_thinking': False})
    # for chunk in res:
    #     print(chunk)

    # kwargs覆盖conf
    # 通过显式传入 stream=False 来覆盖 conf 中 generation_config.stream=True 的设置；
    # 这种"运行时覆盖配置"是 ms-agent generate 接口的便利性体现。
    message = llm.generate(
        messages=messages,
        tools=tools,
        stream=False,
        extra_body={'enable_thinking': False})
    print(message)
    messages.append(message)
    # messages.append(Message(role='tool', content='北京市朝阳区崔各庄阿里巴巴朝阳科技园'))
    # message = llm.generate(messages=messages, tools=tools, stream=False, extra_body={'enable_thinking': False})
    # print(message)
