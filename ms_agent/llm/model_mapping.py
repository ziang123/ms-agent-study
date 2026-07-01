# Copyright (c) ModelScope Contributors. All rights reserved.
"""
本模块定义"服务名 → LLM 实现类"的映射表，是 LLM 工厂方法的核心查找表。

为什么独立成模块：
- 工厂模式（Factory Pattern）的注册中心：通过字符串 key 即可创建对应的 provider 实例；
- 与具体实现类解耦：新增 provider 只需在此添加一行映射，不需要改动 LLM 基类；
- 集中管理：所有支持的 provider 在一个文件可见，便于运维清点和文档生成。

架构意义：
- LLM.from_config(config) 会读取 config.llm.service 字段，然后通过本表查找对应类来实例化；
- 这是"配置驱动"的关键：用户通过 yaml 切换 service 名即可换 provider，无需改代码；
- 当前支持四家：modelscope（魔搭社区）、openai、anthropic、dashscope（阿里云灵积）。
"""
from ms_agent.llm.anthropic_llm import Anthropic
from ms_agent.llm.dashscope_llm import DashScope
from ms_agent.llm.modelscope_llm import ModelScope
from ms_agent.llm.openai_llm import OpenAI

# service 名 → LLM 子类的映射；新增 provider 时在此追加一行。
# key 必须与 yaml 配置中的 service 字段对齐，否则 from_config 会抛异常。
all_services_mapping = {
    'modelscope': ModelScope,  # ModelScope 推理服务（默认免费配额，国内访问首选）
    'openai': OpenAI,          # OpenAI 官方 API 或兼容 OpenAI 协议的网关（如 Together/Groq/vLLM）
    'anthropic': Anthropic,    # Anthropic Claude 系列（独立协议，需要单独适配）
    'dashscope': DashScope,    # 阿里云灵积平台（通义千问系列）
}
