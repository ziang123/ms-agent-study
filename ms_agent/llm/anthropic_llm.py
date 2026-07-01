"""
中文学习注释（模块概览）：
本模块为 Anthropic Claude 平台的 LLM 适配器，实现 Anthropic 原生 messages API 协议。

为什么独立成模块：
- Anthropic 协议与 OpenAI 协议差异较大（system 是顶层字段而非消息、tool_use/tool_result 是 content block 而非顶层字段、有独立的 thinking 模式等）；
- 不能简单继承 OpenAI 类来复用，必须独立实现 _format_input_message / _call_llm 等核心方法；
- 把 Anthropic 协议细节集中在一个文件，避免污染 OpenAI 适配器。

架构意义：
- 直接继承 LLM 基类（而非 OpenAI），是协议级独立实现；
- 通过 model_mapping.all_services_mapping['anthropic'] 注册到工厂；
- 支持 thinking（Extended Thinking）模式与流式输出，是 Claude 系列的高级能力入口；
- 文件末尾带 __main__ 测试代码，便于开发者快速验证连通性。
"""
import inspect
from typing import Any, Dict, Generator, Iterator, List, Optional, Union

from ms_agent.llm import LLM
from ms_agent.llm.utils import Message, Tool, ToolCall
from ms_agent.utils import assert_package_exist, retry
from ms_agent.utils.constants import get_service_config
from omegaconf import DictConfig, OmegaConf


class Anthropic(LLM):
    """Anthropic Claude 平台客户端。

    中文学习注释：
    Anthropic 协议要点：
    1. system prompt 是顶层 system 字段，而不是 messages[0]；
    2. tool 调用通过 content block（type=tool_use / tool_result）表达；
    3. tool result 必须以 user role 返回，且 content 是 list；
    4. thinking 模式：通过 thinking={'type': 'enabled', 'budget_tokens': N} 开启 Extended Thinking；
    5. 流式 API 通过 stream() 上下文管理器返回事件，事件类型有 message_start/content_block_delta/message_stop 等。

    与 OpenAI 适配器的不同：
    - 不复用 OpenAI 父类的协议方法，因为格式差异太大；
    - 但仍遵守 LLM 基类的统一接口（generate 等），保证上层调用方无感切换。
    """

    def __init__(
        self,
        config: DictConfig,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        super().__init__(config)
        # 延迟导入：anthropic 是可选依赖，未安装时仅在运行时报错而非 import 时失败。
        assert_package_exist('anthropic', 'anthropic')
        import anthropic

        self.model: str = config.llm.model

        # base_url 三级回退：构造参数 > 配置文件 > 默认 constants 中的官方端点。
        # 允许用户通过自部署 Anthropic 兼容网关切换端点。
        base_url = base_url or config.llm.get(
            'anthropic_base_url') or get_service_config('anthropic').base_url
        api_key = api_key or config.llm.get('anthropic_api_key')

        if not api_key:
            raise ValueError('Anthropic API key is required.')

        self.client = anthropic.Anthropic(
            api_key=api_key,
            base_url=base_url,
        )

        # 把 generation_config（temperature/max_tokens 等）转成 dict 缓存；
        # 后续 generate 时与 kwargs 合并，配置/运行时双重控制。
        self.args: Dict = OmegaConf.to_container(
            getattr(config, 'generation_config', DictConfig({})))

    def format_tools(self,
                     tools: Optional[List[Tool]]) -> Optional[List[Dict]]:
        """把统一 Tool 对象转成 Anthropic API 期望的 input_schema 格式。

        中文学习注释：
        Anthropic 工具协议字段：name / description / input_schema（含 type/properties/required）。
        与 OpenAI 的 function 字段相比少了一层嵌套，结构更扁平。
        """
        if not tools:
            return None

        formatted_tools = []
        for tool in tools:
            formatted_tools.append({
                'name': tool['tool_name'],
                'description': tool.get('description', ''),
                # Anthropic 期望的 input_schema 结构与 OpenAI 一致（JSON Schema），但放在 input_schema 字段下。
                'input_schema': {
                    'type': 'object',
                    'properties': tool.get('parameters',
                                           {}).get('properties', {}),
                    'required': tool.get('parameters', {}).get('required', []),
                }
            })
        return formatted_tools

    def _format_input_message(self,
                              messages: List[Message]) -> List[Dict[str, Any]]:
        """Converts a list of Message objects into the format expected by the Anthropic API.

        Args:
            messages (`List[Message]`): List of Message objects.

        Returns:
            List[Dict[str, Any]]: List of dictionaries compatible with Anthropic's input format.

        中文学习注释：
        Anthropic 消息格式与 OpenAI 差异最大的几点：
        1. content 是 list 而非 str：每条消息可包含多个 content block（text/tool_use/tool_result/image 等）；
        2. tool_calls 不是顶层字段：assistant 的 tool 调用要表达为 type=tool_use 的 content block；
        3. tool 角色不存在：tool 结果要伪装成 user 消息，content 用 type=tool_result block；
        4. tool_use_id 是关联 tool_use 与 tool_result 的关键字段，必须保持一致。
        """
        formatted_messages = []
        for msg in messages:
            content = []

            # 文本内容封装为 type=text block。
            if msg.content:
                content.append({'type': 'text', 'text': msg.content})

            # assistant 的 tool 调用要表达为 type=tool_use block，与 text block 共存。
            if msg.tool_calls:
                for tool_call in msg.tool_calls:
                    content.append({
                        'type': 'tool_use',
                        'id': tool_call['id'],
                        'name': tool_call['tool_name'],
                        'input': tool_call.get('arguments', {})
                    })

            # tool 角色特殊处理：Anthropic 没有 tool role，要伪装成 user + tool_result block。
            if msg.role == 'tool':
                formatted_messages.append({
                    'role':
                    'user',
                    'content': [{
                        'type': 'tool_result',
                        # tool_use_id 必须与之前 tool_use block 的 id 完全一致，否则 Anthropic 会拒绝。
                        'tool_use_id': msg.tool_call_id,
                        'content': msg.content
                    }]
                })
                continue

            formatted_messages.append({'role': msg.role, 'content': content})
        return formatted_messages

    def _call_llm(self,
                  messages: List[Message],
                  tools: Optional[List[Dict]] = None,
                  stream: bool = False,
                  **kwargs) -> Any:
        """实际调用 Anthropic SDK 的核心方法。

        中文学习注释：
        关键步骤：
        1. _format_input_message 把内部消息转为 Anthropic 协议格式；
        2. 过滤掉 content 为空的消息（Anthropic 不接受空 content）；
        3. 抽离 system 消息：Anthropic 把 system 作为顶层参数而非首条消息；
        4. 构造 thinking 参数：根据 enable_thinking 与 thinking_budget 决定是否开启 Extended Thinking；
        5. 流式与非流式调用走不同 API（stream 上下文管理器 vs create 直接返回）。
        """

        formatted_messages = self._format_input_message(messages)
        # 过滤空 content：Anthropic 严格不接受 content 为空数组的消息。
        formatted_messages = [m for m in formatted_messages if m['content']]

        system = None
        # Anthropic 把 system 当顶层字段；这里把首条 system 消息抽出来单独传。
        if formatted_messages[0]['role'] == 'system':
            system = formatted_messages[0]['content']
            formatted_messages = formatted_messages[1:]

        # max_tokens 默认 16000：覆盖 Claude 大多数模型的合理上限。
        max_tokens = kwargs.pop('max_tokens', 16000)
        extra_body = kwargs.get('extra_body', {})
        # Extended Thinking 控制：通过 extra_body 透传，避免与 generation_config 标准字段冲突。
        enable_thinking = extra_body.get('enable_thinking', False)
        thinking_budget = extra_body.get('thinking_budget', max_tokens)

        params = {
            'model': self.model,
            'messages': formatted_messages,
            'max_tokens': max_tokens,
            'thinking': {
                'type': 'enabled' if enable_thinking else 'disabled',
                'budget_tokens': thinking_budget
            }
        }

        if system:
            params['system'] = system
        if tools:
            params['tools'] = tools
        params.update(kwargs)

        if stream:
            # 流式：返回 stream context manager，调用方需 with 进入消费 events。
            return self.client.messages.stream(**params)
        else:
            # 非流式：直接返回完整 message 对象。
            return self.client.messages.create(**params)

    @retry(max_attempts=LLM.retry_count, delay=1.0)
    def generate(self,
                 messages: List[Message],
                 tools: Optional[List[Tool]] = None,
                 max_continue_runs: Optional[int] = None,
                 **kwargs) -> Union[Message, Generator[Message, None, None]]:
        """对外统一生成入口（实现 LLM 基类抽象方法）。

        中文学习注释：
        @retry 装饰：在网络抖动/限流时重试，max_attempts/delay 由基类配置决定。

        关键步骤：
        1. format_tools：把 ms_agent.Tool 转成 Anthropic input_schema 格式；
        2. 合并 self.args（来自配置）和 kwargs（来自调用方），运行时优先；
        3. 通过 inspect.signature 过滤掉 Anthropic SDK 不接受的额外字段，避免 TypeError；
        4. 根据 stream 标志走不同的格式化输出方法。
        """

        formatted_tools = self.format_tools(tools)
        args = self.args.copy()
        args.update(kwargs)
        stream = args.pop('stream', False)

        # 反射拿到 SDK 接受的参数集合，过滤掉无关字段；
        # 这样上层可以传入任意 kwargs，本类负责安全过滤后再转发给 SDK。
        sig_params = inspect.signature(self.client.messages.create).parameters
        filtered_args = {k: v for k, v in args.items() if k in sig_params}

        completion = self._call_llm(messages, formatted_tools, stream,
                                    **filtered_args)

        if stream:
            return self._stream_format_output_message(completion)
        else:
            return self._format_output_message(completion)

    def _stream_format_output_message(self,
                                      stream_manager) -> Iterator[Message]:
        """处理流式响应，把 Anthropic 事件流转换为统一 Message 增量。

        中文学习注释：
        Anthropic 流式协议事件类型：
        - message_start：流开始，建立消息 id；
        - content_block_delta：内容块增量；可能是 text_delta 或 thinking_delta；
        - message_stop：流结束，包含完整 content blocks 和最终 usage；

        关键设计：
        1. 用 current_message 复用同一对象，每个事件 yield 同一引用，让上层做"原地"渲染；
        2. partial=True 在流过程中保持，message_stop 后置 False，便于上层判断是否最终；
        3. 在 message_stop 事件汇总最终 tool_calls 与 token 统计；
        4. tool_call_id_map 记录 index → id 映射，用于多 tool 调用场景的去重 yield。
        """
        # 复用单一 Message 对象：流式过程中通过修改字段+yield 推送增量。
        current_message = Message(
            role='assistant',
            content='',
            tool_calls=[],
            id='',
            completion_tokens=0,
            prompt_tokens=0,
            api_calls=1,
            partial=True,
        )
        tool_call_id_map = {}  # index -> tool_call_id (用于去重 yield)
        with stream_manager as stream:
            full_content = ''
            full_thinking = ''
            for event in stream:
                event_type = getattr(event, 'type')
                if event_type == 'message_start':
                    msg = event.message
                    current_message.id = msg.id
                    tool_call_id_map = {}
                    yield current_message
                elif event_type == 'content_block_delta':
                    # delta 类型分两种：thinking_delta（思考链）和 text_delta（普通文本）。
                    if event.delta.type == 'thinking_delta':
                        # 累积思考链内容，写入 reasoning_content 字段供前端展示。
                        full_thinking += event.delta.thinking
                        current_message.reasoning_content = full_thinking
                    elif event.delta.type == 'text_delta':
                        full_content += event.delta.text
                        current_message.content = full_content
                    yield current_message
                elif event_type == 'message_stop':
                    # 流结束：汇总最终 content/tool_calls/usage。
                    final_msg = getattr(event, 'message')
                    full_content = ''
                    used_tool_call_ids = set()
                    for idx, block in enumerate(event.message.content):
                        if block is None:
                            continue
                        if block.type == 'text':
                            full_content += block.text
                        elif block.type == 'tool_use':
                            tool_call_id = tool_call_id_map.get(idx)
                            tool_call = ToolCall(
                                id=tool_call_id,
                                index=len(current_message.tool_calls),
                                type='function',
                                tool_name=block.name,
                                arguments=block.input,
                            )
                            current_message.tool_calls.append(tool_call)
                            used_tool_call_ids.add(tool_call_id)
                    current_message.content = full_content
                    # partial=False：通知上层这是最终消息，可以入历史。
                    current_message.partial = False
                    current_message.completion_tokens = getattr(
                        final_msg.usage, 'output_tokens',
                        current_message.completion_tokens)
                    current_message.prompt_tokens = getattr(
                        final_msg.usage, 'input_tokens',
                        current_message.prompt_tokens)

                    yield current_message

    @staticmethod
    def _format_output_message(completion) -> Message:
        """
        Formats the full non-streaming response from Anthropic into a Message object.

        Args:
            completion: The raw response from the Anthropic API (e.g., a Message object from anthropic SDK).

        Returns:
            Message: A Message object containing the final response.

        中文学习注释：
        非流式输出处理：
        - 遍历 content blocks 把 text 拼接成 content，把 tool_use 转为 ToolCall 列表；
        - Anthropic 没有 reasoning_content 字段（流式中才有 thinking_delta），非流式输出留空；
        - usage 中 input_tokens/output_tokens 映射到内部的 prompt_tokens/completion_tokens。
        """
        # Extract text content
        content = ''
        tool_calls = []

        # Anthropic responses have a list of content blocks
        for block in completion.content:
            if block.type == 'text':
                content += block.text
            elif block.type == 'tool_use':
                tool_calls.append(
                    ToolCall(
                        id=block.id,
                        index=len(tool_calls),  # index based on appearance
                        type=
                        'function',  # or "tool_use" depending on your schema
                        arguments=block.input,
                        tool_name=block.name,
                    ))

        # Anthropic does not have a native "reasoning_content" field
        # 非流式响应中没有思考链字段；如需 reasoning 必须走流式接口。
        reasoning_content = ''

        return Message(
            role='assistant',
            content=content,
            reasoning_content=reasoning_content,
            tool_calls=tool_calls if tool_calls else None,
            id=completion.id,
            prompt_tokens=completion.usage.input_tokens,
            completion_tokens=completion.usage.output_tokens,
        )


# 模块自测脚本：通过 ModelScope 提供的 Anthropic 兼容网关测试 Anthropic 适配器；
# 中文学习注释：
# - 这里特意使用 ModelScope 的 Anthropic 网关而非官方 Anthropic API，
#   是为了让国内用户也能本地验证（无需 VPN）；
# - 真实生产环境应使用 anthropic.com 官方端点。
if __name__ == '__main__':
    import os
    config = {
        'llm': {
            'model': 'Qwen/Qwen2.5-VL-72B-Instruct',
            'anthropic_api_key': os.getenv('MODELSCOPE_API_KEY'),
            'anthropic_base_url': 'https://api-inference.modelscope.cn'
        },
        'generation_config': {
            'stream': True,
        }
    }
    tools = [{
        'tool_name': 'get_weather',
        'description': 'Get the current weather in a given location',
        'parameters': {
            'type': 'object',
            'properties': {
                'location': {
                    'type': 'string',
                    'description': 'City and state'
                },
                'unit': {
                    'type': 'string',
                    'enum': ['celsius', 'fahrenheit']
                }
            },
            'required': ['location']
        }
    }]

    messages = [Message(role='user', content='描述杭州，300字')]
    # messages = [Message(role='user', content='去伦敦现在该带什么样的衣服？')]

    llm = Anthropic(config=OmegaConf.create(config))
    result = llm.generate(messages, tools=tools)
    for chunk in result:
        print(chunk)
