# flake8: noqa
"""
中文学习注释（模块概览）：
本模块是一个独立的 OpenAI 聊天客户端封装（OpenAIChat 类），与同目录的 openai_llm.py 不同：

- openai_llm.py：实现 LLM 抽象接口、被 Agent 主流程使用、支持自动续写/cache/MCP 等高级特性；
- openai.py：单独的轻量客户端，用于"独立调用 OpenAI 服务"（如脚本/notebook/测试），
  不依赖 ms-agent 框架的 LLM 抽象，直接返回 OpenAI 原生协议字典。

为什么独立成模块：
- 提供"独立可用"的 OpenAI 客户端，让用户在不引入 Agent/Workflow 等重型概念时也能调 OpenAI；
- 演示如何处理流式 chunks 聚合、多轮工具调用、消息格式转换等基础能力；
- 适合做演示/学习/原型验证。

架构意义：
- 不被 ms-agent 主流程调用，是辅助/示例性质模块；
- 与 openai_llm.py 形成"高低层"对比：openai.py 提供基础能力，openai_llm.py 在其上做框架级抽象。
"""
import uuid
from typing import TYPE_CHECKING, Any, Dict, List, Literal

import json
from ms_agent.utils.logger import get_logger
from openai import OpenAI, Stream
from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall

logger = get_logger()

if TYPE_CHECKING:
    # TYPE_CHECKING 守卫：仅在类型检查时导入，运行时不导入；避免无谓的导入开销
    from openai.types.chat import ChatCompletion


class OpenAIChat:
    """轻量 OpenAI 聊天客户端封装。

    中文学习注释：
    OpenAIChat 是一个独立的 OpenAI 客户端，提供三类能力：
    1. chat：非流式对话（chat 方法）；
    2. chat_stream：流式对话（chat_stream 方法）；
    3. chat_stream_mt：流式多轮工具调用（chat_stream_mt 方法）。

    设计特点：
    - 所有方法返回 OpenAI 原生 dict 结构，不做框架封装，便于学习与调试；
    - 提供 aggregate_stream_chunks 静态方法把流式 chunks 聚合为完整响应；
    - 通过 convert_message 静态方法把响应转回 OpenAI 标准消息格式（用于多轮迭代）；
    - 不被 ms-agent 主流程使用，主要服务于学习/原型/独立场景。
    """

    def __init__(self,
                 api_key: str = None,
                 base_url: str = None,
                 model: str = None,
                 **kwargs):
        """
        Initialize the OpenAIChat client.

        中文学习注释：
        构造函数：仅保存配置，不做实际网络请求。
        - kwargs 用于透传额外配置（如 organization/project 等 OpenAI SDK 参数）；
        - _client 内部复用，所有 chat/stream 调用共享同一连接池。
        """
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )

        self._model = model
        self._kwargs = kwargs

    def chat(self,
             messages: List[Dict[str, Any]],
             tools: List[Dict[str, Any]] = None,
             **kwargs) -> Dict[str, Any]:
        """非流式聊天调用。

        中文学习注释：
        最简单的非流式调用：发送 messages → 拿完整 completion → 转成 dict 返回。

        返回的 dict 结构对齐 OpenAI 原生格式，便于上层直接消费或转发。
        """

        completion: ChatCompletion = self._client.chat.completions.create(
            messages=messages, model=self._model, tools=tools, **kwargs)

        res_d: Dict[str, Any] = dict(
            role='assistant',
            reasoning_content='',
            content=completion.choices[0].message.content,
            tool_calls=completion.choices[0].message.tool_calls if hasattr(
                completion.choices[0].message, 'tool_calls') else [],
            finish_reason=completion.choices[0].
            finish_reason,  # 'stop', 'tool_calls', 'length', None
            usage=completion.usage.to_dict(),
        )

        return res_d

    def chat_stream(self,
                    messages: List[Dict[str, Any]],
                    tools: List[Dict[str, Any]] = None,
                    **kwargs):
        """
        Get chat response from OpenAI API using streaming.

        messages:
            A list of dictionaries representing the chat messages.
            Each dictionary should have 'role' (e.g., 'user', 'assistant') and 'content'.
            Fully compatible with OpenAI's chat completion API.
            [
                {
                "role": str,                # Required, one of 'user', 'assistant', 'system', 'tool'
                "content": Optional[str],   # Optional, required if role is 'user' or 'assistant'
                "name": Optional[str],      # Optional, required if role is 'tool'
                "tool_calls": Optional[List[Dict]],     # Optional, required if role is 'tool'
                "tool_call_id": Optional[str],          # Optional, required if role is 'tool'
                "function_call": Optional[Dict],        # Deprecated, use 'tool_calls' instead
                }
            ]

        tools:
            A list of dictionaries representing the tools available for the chat.
            Each dictionary should have 'type' (e.g., 'function') and 'function' (with 'name', 'description', and 'parameters').
            Fully compatible with OpenAI's chat completion API.
            [
                {
                    "type": "function",
                    "function": {
                        "name": str,
                        "description": str,
                        "parameters": {
                            "type": "object",
                            "properties": {...},
                            "required": [...]
                        }
                    }
                }
            ]

        中文学习注释：
        流式聊天：返回生成器，每个 yield 一个 chunk dict。

        关键设计：
        1. 自动设置 stream=True：调用方不传也强制开启流式；
        2. assert 校验：防止调用方误传 stream=False 导致行为不符合预期；
        3. 复用同一 res_d 对象：每个 chunk 更新字段后 yield，节省内存；
        4. usage 统计：仅在最后一个 chunk 出现，每次都覆盖性更新；
        5. 增量字段：reasoning_content / content / tool_calls 都是 chunk 内增量，调用方需要自己累积（或用 aggregate_stream_chunks）。
        """

        if 'stream' not in kwargs:
            kwargs['stream'] = True

        # 强一致性检查：流式接口绝不能 stream=False，否则上层逻辑会出错
        assert kwargs.get(
            'stream', True
        ), "Streaming must be enabled by setting 'stream=True' in kwargs."

        logger.info(f"Temperature: {kwargs.get('temperature', -1)}")

        completion: Stream = self._client.chat.completions.create(
            messages=messages,
            model=self._model,
            tools=tools,
            # Note: Gemini2.5-Pro does not support parallel_tool_calls
            # parallel_tool_calls=True,
            # 注意：Gemini-2.5-Pro 不支持并行工具调用，所以默认不开启
            **kwargs)

        # 复用 dict 对象：每 chunk 仅更新字段后 yield，避免频繁分配内存
        res_d: Dict[str, Any] = dict(
            role='assistant',
            reasoning_content='',
            content='',
            tool_calls=[],
            finish_reason=None,  # 'stop', 'tool_calls', 'length', None
            usage={
                'completion_tokens': 0,
                'prompt_tokens': 0,
                'total_tokens': 0
            },
        )

        for chunk in completion:
            if chunk is None:
                continue
            if not hasattr(chunk, 'choices') or not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            res_d['role'] = delta.role
            # reasoning_content 是部分模型（如 R 系列）的扩展字段：思考链
            res_d['reasoning_content'] = delta.reasoning_content if hasattr(
                delta, 'reasoning_content') else ''
            res_d['content'] = delta.content
            res_d['tool_calls'] = delta.tool_calls if hasattr(
                delta, 'tool_calls') else []
            res_d['finish_reason'] = chunk.choices[0].finish_reason
            if hasattr(chunk, 'usage') and chunk.usage:
                # usage 通常仅在最后一个 chunk 出现；这里覆盖性更新
                res_d['usage'] = {
                    'completion_tokens': chunk.usage.completion_tokens,
                    'prompt_tokens': chunk.usage.prompt_tokens,
                    'total_tokens': chunk.usage.total_tokens
                }

            yield res_d

    @staticmethod
    def aggregate_stream_chunks(
            stream_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Aggregate the streaming chunks into a single response dictionary within current round of chat.

        stream_chunks:
            A list of dictionaries representing the streaming chunks.

        returns:
            A dictionary containing the aggregated response with keys:
            - 'role': The role of the assistant.
            - 'reasoning_content': Aggregated reasoning content.
            - 'content': Aggregated content.
            - 'tool_calls': List of tool calls made during the chat.
                Example: [ChoiceDeltaToolCall(index=None, id='', function=ChoiceDeltaToolCallFunction(arguments='{"location":"Hangzhou, China"}', name='get_current_weather'), type='function')]
            - 'finish_reason': The reason for finishing the chat (e.g., 'stop', 'tool_calls', 'length').
            - 'usage': A dictionary with token usage statistics.

        中文学习注释：
        把流式 chunks 聚合为完整响应 dict。

        合并规则：
        - reasoning_content / content：拼接累加（每个 chunk 是新增片段）；
        - tool_calls：extend 追加（不去重，调用方负责合并相同 index）；
        - finish_reason：取最后一个非 None 的值；
        - usage：取最后一个 chunk 的值（最完整）。

        注意：本方法不做 tool_calls 的智能合并（相同 index 累加 arguments），
        如需精细合并请用 openai_llm.OpenAI._merge_stream_message。
        """
        res_d: Dict[str, Any] = dict(
            role='assistant',
            reasoning_content='',
            content='',
            tool_calls=[],
            finish_reason=None,  # 'stop', 'tool_calls', 'length', None
            usage={
                'completion_tokens': 0,
                'prompt_tokens': 0,
                'total_tokens': 0
            },
        )
        for chunk_d in stream_chunks:
            res_d['role'] = chunk_d.get('role')
            # 防御性 None 检查：reasoning_content 可能为 None，需要兜底为 ''
            res_d['reasoning_content'] += chunk_d.get(
                'reasoning_content',
                '') if chunk_d.get('reasoning_content') is not None else ''
            res_d['content'] += chunk_d.get(
                'content', '') if chunk_d.get('content') is not None else ''

            if chunk_d.get('tool_calls') is not None:
                res_d['tool_calls'].extend(chunk_d.get('tool_calls', []))
            res_d['finish_reason'] = chunk_d.get('finish_reason',
                                                 res_d['finish_reason'])

            # Get the last usage information as final usage for current round (consider cache tokens)
            # usage 取最后一个 chunk 的值：因为只有最后一个 chunk 含完整 usage（含 cache 信息）
            if chunk_d.get('usage') is not None:
                res_d['usage']['completion_tokens'] = chunk_d['usage'].get(
                    'completion_tokens', 0)
                res_d['usage']['prompt_tokens'] = chunk_d['usage'].get(
                    'prompt_tokens', 0)
                res_d['usage']['total_tokens'] = chunk_d['usage'].get(
                    'total_tokens', 0)

        return res_d

    @staticmethod
    def convert_message(role: Literal['assistant', 'tool'],
                        round_message: Dict[str, Any]) -> Dict[str, Any]:
        """把聚合后的响应 dict 转为 OpenAI 标准消息格式（用于追加到 messages 历史）。

        中文学习注释：
        多轮对话场景下，需要把上一轮的 assistant 响应作为新一轮 messages 的输入；
        本方法做这种"响应 → 消息"的转换。

        关键步骤：
        1. assistant 角色：构造 role/content/tool_calls 三件套；
        2. tool_calls 处理：把 ChoiceDeltaToolCall 对象转为 dict；
           - 缺少 id 时自动生成 tc_<uuid>，保证 tool_call_id 引用关系正确；
           - 仅保留 OpenAI API 接受的字段（id/index/type/function）；
        3. tool 角色：当前未实现（TODO）。
        """

        if role == 'assistant':
            res_msg: Dict[str, Any] = {
                'role': 'assistant',
                'content': round_message.get('content', ''),
                'tool_calls': [],
            }

            tmp_tool_calls = []
            for tool_call in round_message['tool_calls']:
                if isinstance(tool_call, ChoiceDeltaToolCall):
                    if not tool_call.id:
                        # OpenAI 协议要求 tool_call.id 存在以便 tool_message 通过 tool_call_id 引用
                        # 部分模型不返回 id，这里自动生成 'tc_<uuid>' 兜底
                        tool_call.id = f'tc_{uuid.uuid4().hex}'
                    # 仅保留 OpenAI API 接受的字段，过滤额外属性
                    tool_call = tool_call.model_dump(
                        include=['id', 'index', 'type', 'function'])
                else:
                    raise ValueError(
                        f'Unsupported tool call type: {type(tool_call)}. Expected ChoiceDeltaToolCall.'
                    )
                tmp_tool_calls.append(tool_call)

            res_msg['tool_calls'] = tmp_tool_calls

        elif role == 'tool':
            # TODO: tbd ...
            # tool 角色转换待实现
            raise ValueError(
                '`tool message` is to be implemented in the future.')

        else:
            raise ValueError(
                f"Unsupported role: {role}. Supported roles are 'assistant' and 'tool' for now."
            )

        return res_msg

    def chat_stream_mt(self,
                       messages: List[Dict[str, Any]],
                       available_functions: Dict[str, Any],
                       tools: List[Dict[str, Any]] = None,
                       history: List[Dict[str, Any]] = None,
                       **kwargs):
        """
        Get chat response from OpenAI API using streaming for multi-turn chat.

        中文学习注释：
        流式 + 多轮 + 工具调用一体化方法（"mt"=multi-turn）。

        关键流程：
        1. 自动注入 system 消息（若用户没提供）；
        2. 把当前 messages 追加到 history；
        3. while True 循环：
           a. 取 history 最后 5 条作为 sliding window（避免上下文过长）；
           b. 调 chat_stream 并把所有 chunks 聚合；
           c. yield round_d 让上层看到当前轮结果；
           d. 如果是 assistant 响应：把其 tool_calls 真正执行（available_functions[name](**args)），
              结果作为 tool 消息追加；
           e. finish_reason 为 stop/tool_calls/length 时退出循环；
        4. 收尾：如果末条是 tool 消息，再触发一次"请简要总结工具结果"的额外调用。

        TODO 标注：
        - 滑窗策略简陋（hard-coded 5 条），实际生产应根据 token 数动态裁剪；
        - tool 调用是同步的，未来可改为 async 并行执行。
        """

        if history is None:
            history = []

        # Add a system message if not present
        # 如果没有 system 消息，自动插入默认 system 提示
        roles: List[str] = [msg['role'] for msg in messages]
        if 'system' not in roles:
            system_message: Dict[str, Any] = {
                'role': 'system',
                'content': 'You are a helpful assistant.'
            }
            messages.insert(0, system_message)

        assert len(
            messages
        ) >= 2, 'At least two messages are required: user and system'

        ## User Message
        history.extend(messages)

        while True:
            try:
                # Sliding Window for history messages
                # TODO: Deal with the history messages length limit
                # 简陋滑窗策略：仅取最后 5 条，避免上下文超长；生产应按 token 动态裁剪
                messages = history[-5:]

                # Get the streaming results and aggregate them
                streaming_chunks: List[Dict[str, Any]] = []
                for chunk_d in self.chat_stream(messages, tools, **kwargs):
                    streaming_chunks.append(chunk_d)

                round_d: Dict[str, Any] = self.aggregate_stream_chunks(
                    streaming_chunks)
                yield round_d

                # Convert `round_d` to OpenAI's chat messages format
                ## Assistant Message
                if round_d['role'] == 'assistant':

                    assistant_message = self.convert_message(
                        role='assistant', round_message=round_d)
                    history.append(assistant_message)

                    # Execute tool calls and append the tool messages
                    # TODO: Execute tool calls async
                    # 同步执行所有 tool_calls；未来可改为 asyncio.gather 并行
                    for tool_call in assistant_message.get('tool_calls', []):
                        if tool_call['type'] == 'function':
                            function_name = tool_call['function']['name']
                            function_args = json.loads(
                                tool_call['function']['arguments'])
                            # Call the function and get the result
                            # 通过 available_functions 字典查找并调用本地函数
                            tool_call_result = available_functions[
                                function_name](**function_args)

                            # Construct a tool message with the result
                            # TODO: Check the `tool_call_id` is empty ?
                            # 构造 tool 消息：tool_call_id 必须与 assistant 的 tool_call.id 一致
                            tool_message = {
                                'role': 'tool',
                                'name': function_name,
                                'tool_call_id': tool_call['id'],
                                'content': tool_call_result,
                            }
                            history.append(tool_message)

                # If the response is complete, break the loop
                # 三种正常终止条件：stop（自然结束）/ tool_calls（工具调用完成）/ length（达上限）
                if round_d['finish_reason'] in [
                        'stop', 'tool_calls', 'length'
                ]:
                    break

            except Exception as e:
                logger.error(f'Error occurred: {e}')
                break

        # Note: must contain role=assistant(with tool_calls) and role=tool
        # 收尾：如果最后是 tool 消息（说明工具刚返回），再追加一次 user 消息让模型总结
        if history[-1]['role'] == 'tool':
            messages = history + [{
                'role':
                'user',
                'content':
                'Please output the tool calling results very briefly.'
            }]
            round_item: dict = self.aggregate_stream_chunks([
                chunk_item for chunk_item in self.chat_stream(
                    messages=messages, tools=tools, **kwargs)
            ])

            yield round_item
