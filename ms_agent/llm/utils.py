# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块定义 LLM 子系统的"数据契约"——三个核心数据结构：
1. ToolCall：LLM 输出的工具调用请求；
2. Tool：可被 LLM 调用的工具元信息；
3. Message：对话消息（system/user/assistant/tool 四种 role）；
4. ToolResult：工具执行返回值的标准化封装。

设计意义：
- 这些结构是 LLMAgent ↔ LLM ↔ ToolManager 三方共享的"接口语言"；
- 所有具体 LLM 后端（OpenAI/Anthropic/...）必须把厂商响应转成 Message 类型；
- 所有工具实现必须返回可被 ToolResult.from_raw 识别的格式（str / dict）。
"""
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Union

import json
from typing_extensions import Literal, Required, TypedDict


class ToolCall(TypedDict, total=False):
    """LLM 决定调用工具时输出的请求结构。

    中文学习注释：
    ToolCall 是"模型输出 → 工具网关"的桥梁：
    - id：唯一标识，tool 角色消息通过 tool_call_id 回链；
    - tool_name：工具名（含 server_name 前缀，如 'file_system_TOOL_SPLITER_read_file'）；
    - arguments：JSON 字符串形式的参数（OpenAI/Anthropic 协议都使用字符串）。
    """
    id: str = 'default_id'
    index: int = 0
    type: str = 'function'
    tool_name: str = ''
    arguments: str = '{}'


class Tool(TypedDict, total=False):
    """工具元信息：注册到 LLM 的"可用动作"声明。

    中文学习注释：
    Tool 描述了一个工具的能力，由 ToolBase._get_tools_inner 生成，最终拼到 LLM 请求的 tools 字段。
    - server_name：所属 server（mcp / file_system / code 等），便于后续路由；
    - tool_name + description：LLM 识别工具用途的关键文本；
    - parameters：JSON Schema，规约 LLM 必须按此结构生成 arguments。
    """
    server_name: str = None

    tool_name: Required[str]

    description: Required[str]

    parameters: Dict[str, Any] = dict()


@dataclass
class Message:
    """对话消息：所有 Agent 通信的最小单元。

    中文学习注释：
    Message 是 ms-agent 全栈通用的"消息"模型，远比 OpenAI 原生消息丰富：
    - 基础字段：role / content / tool_calls / tool_call_id / name；
    - 流式增强：reasoning_content（思维链）、partial/prefix（断点续传）；
    - 多模态：resources（mcp 工具返回的图片/表格资源）；
    - 计费追踪：completion_tokens/prompt_tokens/cached_tokens/cache_creation_input_tokens；
    - 知识检索：searching_detail / search_result（sirchmunk 搜索过程暴露给前端）。

    扩展字段对接 LLMAgent.step 中的 token 累加、流式渲染、UI 展示等多种功能。
    """
    role: Literal['system', 'user', 'assistant', 'tool']

    content: Union[str, List[Dict[str, str]]] = ''  # str 或多模态结构（list of {type, text/image_url}）。

    tool_calls: List[ToolCall] = field(default_factory=list)

    tool_call_id: Optional[str] = None  # role='tool' 时必填，引用 ToolCall.id 形成请求-响应配对。

    # Also defined in OpenAI message
    name: Optional[str] = None  # OpenAI 协议中 tool 消息的 name 字段，对应 tool_name。

    # needed for output
    reasoning_content: str = ''  # 思维链文本（Anthropic thinking / DeepSeek reasoning_content 等）。

    # request id
    id: str = ''  # 请求级唯一 id，便于日志关联。

    # continue generation mode
    # 断点续传相关：partial 标识"未完整生成"，prefix 用于 prompt 续写场景。
    partial: bool = False
    prefix: bool = False

    # UI resources from mcp result
    # mcp 工具可返回多模态资源（图片/表格 URL），前端按 resources 渲染。
    resources: List[Dict[str, str]] = field(default_factory=list)

    # usage
    # token 计费字段：被 LLMAgent.step 累加到全局 TOTAL_* 指标。
    completion_tokens: int = 0
    prompt_tokens: int = 0

    # tokens that hit existing cache (billed at reduced rate like 0.1x)
    cached_tokens: int = 0
    # tokens used to create new cache (explicit cache only, billed at higher rate like 1.25x)
    # Anthropic prompt caching 的两个独立指标：
    # - cached_tokens：命中已有缓存（约 0.1x 价格）；
    # - cache_creation_input_tokens：创建新缓存（约 1.25x 价格）。
    cache_creation_input_tokens: int = 0

    api_calls: int = 1

    # Knowledge search (sirchmunk) related fields
    # searching_detail: Search process logs and metadata for frontend display
    # 知识检索过程：do_rag 写入，前端用于展示"检索了哪些代码片段"，提升透明度。
    searching_detail: Dict[str, Any] = field(default_factory=dict)
    # search_result: Raw search results to be used as context for next LLM turn
    search_result: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self):
        """完整序列化（含所有字段），用于 history 持久化。"""
        return asdict(self)

    def to_dict_clean(self):
        """生成"OpenAI 协议兼容"的 dict，去除内部追踪字段。

        中文学习注释：
        发送给 LLM API 时，Message 中的 ms-agent 内部字段（如 prompt_tokens / api_calls）
        必须剔除，否则部分 provider 会报"unknown field"错误。

        转换要点：
        1. tool_calls 结构改造：从 {id, tool_name, arguments} 转成 OpenAI 标准的
           {id, type, function:{name, arguments}}；
        2. arguments 校验：JSON 解析失败的设为 '{}'，避免传给 API 时报错；
        3. 仅保留非空字段 + 必填字段（content/role）；
        4. 删除 ms-agent 内部字段：completion_tokens / prompt_tokens / api_calls。
        """
        raw_dict = asdict(self)
        if raw_dict.get('tool_calls'):
            for idx, tool_call in enumerate(raw_dict['tool_calls']):
                try:
                    if tool_call['arguments']:
                        json.loads(tool_call['arguments'])
                except Exception:
                    # arguments 不是合法 JSON 时归零，避免 API 拒绝整条消息。
                    tool_call['arguments'] = '{}'
                raw_dict['tool_calls'][idx] = {
                    'id': tool_call['id'],
                    'type': tool_call['type'],
                    'function': {
                        'name': tool_call['tool_name'],
                        'arguments': tool_call['arguments'],
                    }
                }
        # required：必填字段即使为空也要保留；rm：必须剔除的内部字段。
        required = ['content', 'role']
        rm = ['completion_tokens', 'prompt_tokens', 'api_calls']
        return {
            key: value
            for key, value in raw_dict.items()
            if (value or key in required) and key not in rm
        }


@dataclass
class ToolResult:
    """工具执行结果的标准化封装。

    中文学习注释：
    ToolResult 是"工具实现 → LLMAgent"的统一回包：
    - text：必填的文本输出，最终成为 role='tool' 消息的 content；
    - resources：可选的多模态资源（图片 URL / 表格元数据），UI 单独渲染；
    - extra：开放字段，便于工具携带额外信息（如 cost、latency 等）。

    from_raw 工厂方法：
    把工具返回的 str / dict 自动归一为 ToolResult 实例，简化工具实现层。
    """
    text: str
    resources: List[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    @staticmethod
    def from_raw(raw):
        """规范化工厂：接受 str 或 dict，输出 ToolResult。

        中文学习注释：
        分支规则：
        - str：直接当 text，资源/extra 留空；
        - dict：取 text/resources，剩余字段全部塞进 extra；
        - 其它类型：显式抛错，强制工具实现层规范返回值。
        """
        if isinstance(raw, str):
            return ToolResult(text=raw)
        if isinstance(raw, dict):
            return ToolResult(
                text=str(raw.get('text', '')),
                resources=raw.get('resources', []),
                extra={
                    k: v
                    for k, v in raw.items() if k not in ['text', 'resources']
                })
        raise TypeError('tool_call_result must be str or dict')
