# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块是 ms-agent 框架 LLM 子系统的"对外门面"，把内部实现细节聚合成两个对外可见的 API：
    - LLM：所有大模型 provider 的统一抽象基类（OpenAI/Anthropic/DashScope/ModelScope 等都继承它）；
    - Message：统一的消息数据结构，承载 role/content/tool_calls/usage 等多 provider 共用字段。

为什么独立成模块：
- 把"协议/抽象"与"具体实现"解耦：上层 Agent 只依赖 LLM 抽象，不关心底层是哪家 provider；
- 通过单一 import 路径暴露最常用的两个对象，使用方写 `from ms_agent.llm import LLM, Message` 即可；
- 同目录下还有 anthropic_llm/dashscope_llm/openai_llm 等具体实现，它们都通过 model_mapping 注册到工厂里。

架构意义：
- 在框架中处于"基础设施层"：被 agent/llm_agent.py、capabilities、workflow 等多处依赖；
- 通过 LLM.from_config 工厂方法创建实例，使配置驱动的 provider 切换成为可能。
"""
from .llm import LLM
from .utils import Message
