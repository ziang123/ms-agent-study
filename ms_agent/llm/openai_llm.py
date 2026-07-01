# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块为 OpenAI 协议的 LLM 适配器基类，是 ms-agent LLM 系统中最重要的实现之一。

为什么独立成模块且作为多个 provider 的基类：
- 多家 LLM 服务商（OpenAI/Together/vLLM/ModelScope/DashScope/DeepSeek 等）均提供 OpenAI 兼容协议；
- 把"OpenAI 协议处理"集中实现一次，让 ModelScope/DashScope/DeepSeek 等只需子类化并覆盖差异点；
- 这是典型的"模板方法 + 适配器"组合模式，极大降低了新增 provider 的成本。

核心能力：
1. chat completion 与 streaming 双模式；
2. 工具调用（function calling）的格式化与解析；
3. 长输出的"continue generate"机制（finish_reason='length' 时自动续写）；
4. 流式 chunk 的增量合并（reasoning_content / content / tool_calls）；
5. 显式 prefix cache 控制（针对 DashScope/Anthropic 等支持 cache_control 的网关）。

架构意义：
- 在 LLM 层位于"协议级抽象"，被 LLM 抽象层调用，并被多个 provider 子类继承；
- 通过 model_mapping.all_services_mapping['openai'] 注册到工厂；
- 是整个框架最高频被调用的代码之一，性能/正确性敏感。
"""
import inspect
from copy import deepcopy
from typing import Any, Dict, Generator, Iterable, List, Optional

from ms_agent.llm import LLM
from ms_agent.llm.utils import Message, Tool, ToolCall
from ms_agent.utils import (MAX_CONTINUE_RUNS, assert_package_exist,
                            get_logger, retry)
from ms_agent.utils.constants import get_service_config
from omegaconf import DictConfig, OmegaConf
from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall, Function)

logger = get_logger()


class OpenAI(LLM):
    """Base Class for OpenAI SDK LLMs.

    This class provides the base implementation for interacting with OpenAI-compatible models,
    including support for chat completions, streaming responses, and continue generates.

    Args:
        config (`DictConfig`): The configuration object containing model and generation settings.
        base_url (`Optional[str]`): Custom base URL for the API endpoint. Defaults to None.
        api_key (`Optional[str]`): Authentication key for the API. Defaults to None.

    中文学习注释：
    OpenAI 类是所有"OpenAI 协议兼容"provider 的基类。

    类属性说明：
    - input_msg：白名单字段集合，过滤掉模型不接受的字段（如 reasoning_content/usage 等）；
      partial 是阿里云 DashScope 续写专属，prefix 是 DeepSeek 续写专属；
    - CACHE_CONTROL_PROVIDERS：支持 cache_control 显式提示的 provider 列表；
      OpenAI 官方走自动 prefix caching，无需 cache_control 字段；
      DashScope 与 Anthropic 需要显式标记 cache_control={'type': 'ephemeral'}。

    设计理念：
    - 把"协议处理"与"provider 差异"分层：本类管协议，子类只覆盖差异；
    - 通过装饰器 @retry 在网络抖动/限流时自动重试；
    - 流式与非流式都支持长输出 continue generate，避免被 max_tokens 截断。
    """
    # 输入消息字段白名单：会被透传给 API 的字段名
    # partial 与 prefix 是 DashScope/DeepSeek 续写协议专属字段，需要保留
    input_msg = {
        'role', 'content', 'tool_calls', 'partial', 'prefix', 'tool_call_id'
    }

    # Providers that support cache_control in structured content blocks
    # 支持显式 cache_control 字段的 provider 列表（区别于 OpenAI 官方的自动 prefix caching）
    CACHE_CONTROL_PROVIDERS = ['dashscope', 'anthropic']

    def __init__(
        self,
        config: DictConfig,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        super().__init__(config)
        # 延迟导入 openai：保持轻量启动，未安装时仅在运行时报错
        assert_package_exist('openai')
        import openai
        self.model: str = config.llm.model
        # max_continue_runs：控制 finish_reason='length' 时最多续写几次，防止无限循环
        self.max_continue_runs = getattr(config.llm, 'max_continue_runs',
                                         None) or MAX_CONTINUE_RUNS
        # base_url 三级回退：构造参数 > 配置文件 > 默认 constants 中的官方端点
        base_url = base_url or getattr(
            config.llm, 'openai_base_url',
            None) or get_service_config('openai').base_url
        api_key = api_key or getattr(config.llm, 'openai_api_key', None)

        self.client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
        )
        # 保存 base_url 字符串：用于 _detect_cache_provider 自动识别 provider 家族
        self.base_url = base_url or ''
        # 把 generation_config 字段（temperature/max_tokens/stream 等）转成 dict 缓存
        self.args: Dict = OmegaConf.to_container(
            getattr(config, 'generation_config', DictConfig({})))

        # Prefix cache configuration
        # - force_prefix_cache: enable structured content with cache_control for explicit caching
        # - prefix_cache_roles: which messages to cache (only these are converted to structured format)
        #   Supports:
        #     - Role names: 'system', 'user', 'assistant', 'tool'
        #     - Special values: 'last_message' (only cache the last message in the list)
        #   Default: ['system'] - system prompt is usually the longest stable prefix
        # 中文学习注释：
        # 显式 prefix cache 配置：
        # - force_prefix_cache=True 时，符合 prefix_cache_roles 的消息会被转为 structured content
        #   并打上 cache_control={'type':'ephemeral'} 标记，让支持的 provider 缓存该 prefix；
        # - 默认只缓存 system 消息，因为它通常是最长且最稳定的 prompt 前缀；
        # - 'last_message' 特殊值：只缓存最后一条消息（适合 RAG 场景，每轮 user 不同但 system 相同）。
        self._prefix_cache_enabled = self.args.get('force_prefix_cache', False)
        self._prefix_cache_roles = set(
            self.args.get('prefix_cache_roles', ['system']))
        self._prefix_cache_provider = self._detect_cache_provider()

    def _detect_cache_provider(self) -> Optional[str]:
        """
        Detect which provider-specific cache_control format to use based on base_url.

        Returns:
            Provider name (e.g. 'dashscope', 'anthropic') or None for native OpenAI
            (which uses automatic prefix caching without explicit cache_control).

        中文学习注释：
        通过 base_url 字符串匹配自动识别 provider 家族。

        关键设计：
        - OpenAI 官方端点不需要 cache_control（走自动缓存），返回 None；
        - DashScope/Anthropic 端点需要 cache_control，返回对应 provider 名；
        - 检测逻辑放在 __init__ 调用一次，避免每次请求都重新解析。
        """
        if not self._prefix_cache_enabled:
            return None
        base_url_lower = self.base_url.lower()
        for provider in self.CACHE_CONTROL_PROVIDERS:
            if provider in base_url_lower:
                return provider
        # Native OpenAI: automatic prefix caching, no need for cache_control
        # OpenAI 官方提供自动 prefix caching（无需用户标记），返回 None 表示不打 cache_control
        return None

    @staticmethod
    def _to_structured_content(
        content: Any,
        add_cache_control: bool = False,
        provider: Optional[str] = None,
    ) -> Any:
        """
        Convert message content to structured content blocks for prefix caching.

        This method is idempotent: already-structured content is returned as-is
        (with optional cache_control addition for dashscope/anthropic).

        Args:
            content: Original content (str or list)
            add_cache_control: Whether to add cache_control to text blocks

        Returns:
            Structured content list or original content if not applicable

        中文学习注释：
        把消息 content 转换为"结构化 content blocks"以便 prefix caching。

        三种 case：
        1. 纯字符串 → 包装成 [{'type':'text','text':content,'cache_control':...}]；
        2. 已是 list（多模态/已结构化） → 遍历 text block 添加 cache_control；
        3. 其他类型（如 dict） → 不处理直接返回。

        idempotent（幂等）设计：多次调用结果一致，便于在 prepare 流水线中安全使用。
        """
        if not add_cache_control:
            return content

        # Case 1: plain string -> wrap in structured block
        # 字符串场景：包装成单元素 list，并按需附加 cache_control
        if isinstance(content, str):
            block: Dict[str, Any] = {'type': 'text', 'text': content}
            if provider in {'dashscope', 'anthropic'}:
                # ephemeral 表示 5 分钟短期缓存（Anthropic 协议规定）
                block['cache_control'] = {'type': 'ephemeral'}
            return [block]

        # Case 2: already a list (multimodal or pre-structured)
        # 列表场景：可能是图文混合内容；只对 text block 加 cache_control
        if isinstance(content, list):
            # Add cache_control to text blocks that don't have it
            new_list = []
            for item in content:
                if (isinstance(item, dict) and item.get('type') == 'text'
                        and 'cache_control' not in item):
                    new_item = dict(item)
                    new_item['cache_control'] = {'type': 'ephemeral'}
                    new_list.append(new_item)
                else:
                    new_list.append(item)
            return new_list

        # Other types: return as-is
        return content

    def format_tools(self,
                     tools: Optional[List[Tool]] = None
                     ) -> List[Dict[str, Any]]:
        """Formats a list of tools into the structure expected by the OpenAI API.

        If server_name is present in a tool, it will be used as a prefix for the function name.

        Args:
            tools (`Optional[List[Tool]]`): A list of Tool objects to format.

        Returns:
            List[Dict[str, Any]]: A list of formatted tool definitions suitable for OpenAI API.

        中文学习注释：
        把统一 Tool 对象转成 OpenAI 协议要求的"function tool"嵌套结构：
        {'type': 'function', 'function': {'name', 'description', 'parameters'}}

        与 Anthropic 的扁平结构不同（input_schema 直接顶层），OpenAI 多套了一层 function。
        """
        if tools:
            tools = [{
                'type': 'function',
                'function': {
                    'name': tool['tool_name'],
                    'description': tool['description'],
                    'parameters': tool['parameters']
                }
            } for tool in tools]
        else:
            tools = None
        return tools

    @retry(max_attempts=LLM.retry_count, delay=1.0)
    def generate(self,
                 messages: List[Message],
                 tools: Optional[List[Tool]] = None,
                 max_continue_runs: Optional[int] = None,
                 **kwargs) -> Message | Generator[Message, None, None]:
        """Generates a response based on the given conversation history and optional tools.

        Args:
            messages (`List[Message]`): The conversation history.
            tools (`Optional[List[Tool]]`): Optional list of available functions/tools.
            **kwargs: Additional parameters passed to the model.

        Returns:
            Union[Message, Generator[Message, None, None]]: Either a single Message object (non-streaming)
                or a generator yielding Message chunks (streaming).

        中文学习注释：
        对外统一生成入口，实现 LLM 基类的 generate 抽象方法。

        @retry 装饰：网络抖动/限流时自动重试，max_attempts/delay 由基类配置。

        关键步骤：
        1. 通过 inspect.signature 拿到 SDK 接受的参数集合，过滤无关字段避免 TypeError；
        2. 合并 self.args（来自配置）与 kwargs（运行时覆盖）；
        3. 流式与非流式都进入 continue_generate 流水线，支持自动续写；
        4. 复杂任务可能因 max_tokens 被截断（finish_reason='length'），continue_generate 自动调用 _call_llm_for_continue_gen 续写。
        """
        # 反射拿到 OpenAI SDK 接受的参数集合，过滤上层传入的 kwargs，避免 TypeError
        parameters = inspect.signature(
            self.client.chat.completions.create).parameters
        args = self.args.copy()
        args.update(kwargs)
        stream = args.get('stream', False)

        args = {key: value for key, value in args.items() if key in parameters}
        completion = self._call_llm(messages, self.format_tools(tools), **args)

        # Complex task may produce long response
        # Call continue_generate to keep generating if the finish_reason is `length`
        # 复杂任务可能输出超过 max_tokens 被截断，continue_generate 自动续写直至 stop / tool_calls
        max_continue_runs = max_continue_runs or self.max_continue_runs
        if stream:
            return self._stream_continue_generate(messages, completion, tools,
                                                  max_continue_runs - 1,
                                                  **args)
        else:
            return self._continue_generate(messages, completion, tools,
                                           max_continue_runs - 1, **args)

    def _call_llm(self,
                  messages: List[Message],
                  tools: Optional[List[Tool]] = None,
                  **kwargs) -> Any:
        """Calls the OpenAI chat completion API with the provided messages and tools.

        Args:
            messages (`List[Message]`): Formatted message history.
            tools (`Optional[List[Tool]]`): Optional list of tools to use.
            **kwargs: Additional parameters for the API call.

        Returns:
            Any: Raw output from the OpenAI chat completion API.

        中文学习注释：
        实际调用 OpenAI SDK 的最薄包装层。

        关键设计：
        - 流式场景默认请求 usage 统计（include_usage=True），便于上层做 token 计费；
        - usage 在流式响应中通过额外的 chunk 返回（不与内容 chunk 混合）；
        - stream_options 字段是 OpenAI 协议中专门控制流式行为的参数。
        """
        messages = self._format_input_message(messages)

        is_streaming = kwargs.get('stream', False)
        stream_options_config = self.args.get('stream_options', {})
        # For streaming responses, we should request usage statistics by default,
        # unless it's explicitly disabled in the configuration.
        # 流式默认开启 usage 统计：上层 LLMAgent 累计 token 成本依赖此字段
        if is_streaming and stream_options_config.get('include_usage', True):
            kwargs.setdefault('stream_options', {})['include_usage'] = True

        return self.client.chat.completions.create(
            model=self.model, messages=messages, tools=tools, **kwargs)

    @staticmethod
    def _extract_cache_info(usage_obj: Any) -> tuple:
        """
        Extract cache info from an OpenAI-compatible usage object.

        Returns:
            tuple: (cached_tokens, cache_creation_input_tokens)
            - cached_tokens: tokens that hit existing cache
            - cache_creation_input_tokens: tokens used to create new cache (explicit cache only)

        OpenAI/DashScope format: usage.prompt_tokens_details.{cached_tokens, cache_creation_input_tokens}

        中文学习注释：
        从 usage 对象解析缓存命中信息，兼容 SDK 对象与 dict 两种形态。

        两个核心指标：
        - cached_tokens：命中现有缓存的 token 数；
        - cache_creation_input_tokens：用于创建新缓存的 token 数（仅显式缓存场景）。

        防御式编程：每一层都做 None 校验，因为 provider 实现差异较大，
        部分 provider 可能不返回 prompt_tokens_details 或返回 None。
        """
        if not usage_obj:
            return 0, 0
        details = getattr(usage_obj, 'prompt_tokens_details', None)
        if details is None and isinstance(usage_obj, dict):
            details = usage_obj.get('prompt_tokens_details')
        if details is None:
            return 0, 0
        # 同时兼容 dict 与 SDK 对象两种形态：dict 用 .get，对象用 getattr
        if isinstance(details, dict):
            cached = int(details.get('cached_tokens', 0) or 0)
            created = int(details.get('cache_creation_input_tokens', 0) or 0)
        else:
            cached = int(getattr(details, 'cached_tokens', 0) or 0)
            created = int(
                getattr(details, 'cache_creation_input_tokens', 0) or 0)
        return cached, created

    def _merge_stream_message(self, pre_message_chunk: Optional[Message],
                              message_chunk: Message) -> Optional[Message]:
        """Merges a new chunk of message into the previous chunks during streaming.

        Used to accumulate partial results into a complete Message object.

        Args:
            pre_message_chunk (`Optional[Message]`): Previously accumulated message chunk.
            message_chunk (`Message`): New message chunk to merge.

        Returns:
            Optional[Message]: Merged message with updated content and tool calls.

        Note:
            - **Content Merging**: Textual content (`content`, `reasoning_content`) is appended cumulatively.
            - **Tool Call Merging**: If the same tool call index appears in consecutive chunks,
              its `arguments` and `tool_name` will be updated incrementally.
            - If a new tool call index is found, it will be added as a new entry in `tool_calls`.

        中文学习注释：
        OpenAI 流式响应的核心：把零散 chunk 合并成完整 Message。

        合并规则：
        1. content/reasoning_content：直接字符串拼接（每个 chunk 是新增片段，不是累积）；
        2. tool_calls 增量合并：
           - 相同 index：更新 id（首 chunk 才有）/ 累加 arguments / 更新 tool_name；
           - 不同 index：新建 tool_call 条目（多 tool 调用场景）；
        3. deepcopy 防止外部副作用：被合并的对象会被修改。

        与 Anthropic 流式不同：OpenAI 流式 chunk 携带"增量"，需要累加；
        Anthropic 流式 delta 也是增量，但通过事件类型区分内容/工具/思考。
        """
        if not pre_message_chunk:
            return message_chunk
        # deepcopy 避免修改原 pre_message_chunk，保证函数无副作用
        message = deepcopy(pre_message_chunk)
        message.reasoning_content += message_chunk.reasoning_content
        message.content += message_chunk.content
        if message_chunk.tool_calls:
            if message.tool_calls:
                # 相同 index 表示是同一个 tool 调用的后续 chunk，需要增量合并 arguments
                if message.tool_calls[-1]['index'] == message_chunk.tool_calls[
                        0]['index']:
                    if message_chunk.tool_calls[0]['id']:
                        # id 通常只在首个 chunk 出现，后续 chunk 不重复
                        message.tool_calls[-1][
                            'id'] = message_chunk.tool_calls[0]['id']
                    if message_chunk.tool_calls[0]['arguments']:
                        if message.tool_calls[-1]['arguments']:
                            # arguments 流式分块输出（JSON 字符串），需要拼接才能反序列化
                            message.tool_calls[-1][
                                'arguments'] += message_chunk.tool_calls[0][
                                    'arguments']
                        else:
                            # message.tool_calls[-1]['arguments'] may be None
                            # arguments 可能初始为 None，第二个 chunk 开始才有内容
                            message.tool_calls[-1][
                                'arguments'] = message_chunk.tool_calls[0][
                                    'arguments']
                    if message_chunk.tool_calls[0]['tool_name']:
                        message.tool_calls[-1][
                            'tool_name'] = message_chunk.tool_calls[0][
                                'tool_name']
                else:
                    # index 不同 → 新的并行 tool 调用，作为新条目追加
                    message.tool_calls.append(
                        ToolCall(
                            id=message_chunk.tool_calls[0]['id'],
                            arguments=message_chunk.tool_calls[0]['arguments'],
                            type='function',
                            tool_name=message_chunk.tool_calls[0]['tool_name'],
                            index=message_chunk.tool_calls[0]['index']))
            else:
                message.tool_calls = message_chunk.tool_calls
        return message

    def _stream_continue_generate(self,
                                  messages: List[Message],
                                  completion: Iterable,
                                  tools: Optional[List[Tool]] = None,
                                  max_runs: Optional[int] = None,
                                  **kwargs) -> Generator[Message, None, None]:
        """Recursively continues generating until the model finishes naturally in streaming mode.

        Args:
            messages(`List[Message]`): The previous messages.
            completion(`Iterable`): Iterable of streaming output messages, usually comes from the output of `call_llm`
            tools(`Optional[List[Tool]]`): List of tools to use.
            **kwargs: Extra generation kwargs.

        Yields:
            Message: Incremental chunks of the generated message.

        中文学习注释：
        流式场景的"自动续写"主循环。当 finish_reason='length' 时递归调用 _call_llm_for_continue_gen 续写。

        关键步骤：
        1. 遍历 completion 中的每个 chunk，逐步合并到 message；
        2. 检测到 finish_reason 时（length 或 null），尝试取下一个 chunk 拿 usage（OpenAI 协议把 usage 单独成 chunk）；
        3. 如果是 length 且未达到 max_runs：调用 _call_llm_for_continue_gen 让模型续写；
        4. 递归调用 _stream_continue_generate 处理续写流；
        5. 通过 first_run 判断是否首次续写：首次 yield 已合并到 messages[-1] 的版本；后续直接 yield chunk。

        max_runs 防止无限续写：一般设为 5-10 次足够。
        """
        message = None
        for chunk in completion:
            message_chunk = self._stream_format_output_message(chunk)
            message = self._merge_stream_message(message, message_chunk)
            # chunk[-2]: chunk with finish_reason and last contents
            # chunk[-1]: chunk with usage only
            # OpenAI 流式协议：倒数第二个 chunk 含 finish_reason；最后一个 chunk 单独含 usage
            if chunk.choices and chunk.choices[0].finish_reason:
                try:
                    next_chunk = next(completion)
                    # 单独抽 usage chunk：累加 token 统计，包括 cache 信息
                    message.prompt_tokens += next_chunk.usage.prompt_tokens
                    cached, created = self._extract_cache_info(
                        getattr(next_chunk, 'usage', None))
                    message.cached_tokens += cached
                    message.cache_creation_input_tokens += created
                    message.completion_tokens += next_chunk.usage.completion_tokens
                except (StopIteration, AttributeError):
                    # The stream may end without a final usage chunk, which is acceptable.
                    # 部分 provider 不返回 usage chunk，需要兼容（如 vLLM 默认配置）
                    pass
                # 判断是不是续写流的"第一次"：通过 messages[-1].partial 状态识别
                first_run = not messages[-1].to_dict().get('partial', False)
                if chunk.choices[0].finish_reason in [
                        'length', 'null'
                ] and (max_runs is None or max_runs != 0):
                    logger.info(
                        f'finish_reason: {chunk.choices[0].finish_reason}, continue generate.'
                    )
                    # 触发续写：把 message 作为 partial 注入 messages，重新调用 LLM
                    completion = self._call_llm_for_continue_gen(
                        messages, message, tools, **kwargs)
                    for chunk in self._stream_continue_generate(
                            messages, completion, tools,
                            max_runs - 1 if max_runs is not None else None,
                            **kwargs):
                        if first_run:
                            # 首次续写：把后续 chunk 合并到 messages[-1] 上
                            yield self._merge_stream_message(
                                messages[-1], chunk)
                        else:
                            yield chunk
                elif not first_run:
                    # 续写完成：把累积内容合并回 messages[-1] 并清除 partial 标志
                    self._merge_partial_message(messages, message)
                    messages[-1].partial = False
                    message = messages[-1]

            yield message

    @staticmethod
    def _stream_format_output_message(completion_chunk) -> Message:
        """Formats a single chunk from the streaming response into a Message object.

        Args:
            completion_chunk: A single item from the streamed response.

        Returns:
            Message: A Message object representing the current chunk.

        中文学习注释：
        把 OpenAI 流式 chunk 转为统一 Message。

        关键：
        - delta.tool_calls 是增量字段：只有在该 chunk 涉及 tool 调用时才有；
        - reasoning_content 是 OpenAI 兼容协议扩展字段（部分模型如 DeepSeek-R1 输出思考链）；
        - usage 通常只在最后一个 chunk 出现；本方法用 getattr 默认为 0 容错。
        """
        tool_calls = None
        reasoning_content = ''
        content = ''
        if completion_chunk.choices and completion_chunk.choices[0].delta:
            content = completion_chunk.choices[0].delta.content
            # reasoning_content 是 ms-agent 扩展支持的"思考链"字段（DeepSeek-R1/Qwen-R 系列）
            reasoning_content = getattr(completion_chunk.choices[0].delta,
                                        'reasoning_content', '')
            if completion_chunk.choices[0].delta.tool_calls:
                func = completion_chunk.choices[0].delta.tool_calls
                tool_calls = [
                    ToolCall(
                        id=tool_call.id,
                        index=tool_call.index,
                        type=tool_call.type,
                        arguments=tool_call.function.arguments,
                        tool_name=tool_call.function.name)
                    for tool_call in func
                ]
        # 防御式默认值：避免 None 在后续 += 拼接时报错
        content = content or ''
        reasoning_content = reasoning_content or ''
        return Message(
            role='assistant',
            content=content,
            reasoning_content=reasoning_content,
            tool_calls=tool_calls,
            id=completion_chunk.id,
            prompt_tokens=getattr(completion_chunk.usage, 'prompt_tokens', 0),
            completion_tokens=getattr(completion_chunk.usage,
                                      'completion_tokens', 0))

    @staticmethod
    def _format_output_message(completion) -> Message:
        """Formats the full non-streaming response into a Message object.

       Args:
           completion: The raw response from the OpenAI API.

       Returns:
           Message: A Message object containing the final response.

       中文学习注释：
       非流式响应处理：从 completion 对象提取 content/tool_calls/usage 拼成 Message。

       与流式版本的区别：
       - 拿到的是完整 message 对象，无需增量合并；
       - tool_call.index 部分 provider 不返回，用 enumerate 兜底；
       - cache 信息通过 _extract_cache_info 解析（兼容多 provider 格式）。
       """
        content = completion.choices[0].message.content or ''
        if hasattr(completion.choices[0].message, 'reasoning_content'):
            reasoning_content = completion.choices[
                0].message.reasoning_content or ''
        else:
            reasoning_content = ''
        tool_calls = None
        if completion.choices[0].message.tool_calls:
            tool_calls = [
                ToolCall(
                    id=tool_call.id,
                    # 部分 provider 不返回 index 字段，用 enumerate 兜底保证有序
                    index=getattr(tool_call, 'index', idx),
                    type=tool_call.type,
                    arguments=tool_call.function.arguments,
                    tool_name=tool_call.function.name) for idx, tool_call in
                enumerate(completion.choices[0].message.tool_calls)
            ]
        cached, created = OpenAI._extract_cache_info(
            getattr(completion, 'usage', None))
        return Message(
            role='assistant',
            content=content,
            reasoning_content=reasoning_content,
            tool_calls=tool_calls,
            id=completion.id,
            prompt_tokens=completion.usage.prompt_tokens,
            cached_tokens=cached,
            cache_creation_input_tokens=created,
            completion_tokens=completion.usage.completion_tokens)

    @staticmethod
    def _merge_partial_message(messages: List[Message], new_message: Message):
        """Merges a partial message into the last message in the message list.

        Args:
            messages (`List[Message]`): Current list of messages.
            new_message (`Message`): Partial message to merge.

        中文学习注释：
        把续写得到的 new_message 合并回 messages[-1]（partial=True 的占位消息）。

        合并字段：content/reasoning_content（拼接）、各 token 指标（累加）、tool_calls（追加）。
        合并完成后由调用方清除 partial 标志。
        """
        messages[-1].reasoning_content += new_message.reasoning_content
        messages[-1].content += new_message.content
        # token 累加：续写场景下需要把多次 API 调用的 token 累加到同一条消息上
        messages[-1].prompt_tokens += new_message.prompt_tokens
        messages[-1].cached_tokens += new_message.cached_tokens
        messages[
            -1].cache_creation_input_tokens += new_message.cache_creation_input_tokens
        messages[-1].completion_tokens += new_message.completion_tokens
        if new_message.tool_calls:
            if messages[-1].tool_calls:
                messages[-1].tool_calls += new_message.tool_calls
            else:
                messages[-1].tool_calls = new_message.tool_calls

    def _call_llm_for_continue_gen(self,
                                   messages: List[Message],
                                   new_message: Message,
                                   tools: List[Tool] = None,
                                   **kwargs) -> Any:
        """Prepares and calls the LLM for continuation when the response is unfinished.

        If the previous message marked as unfinished, it will be updated with the new content.
        Otherwise, a new message marked as unfinished will be added to the message list.

        Args:
            messages (`List[Message]`): Current list of conversation messages.
            new_message (`Message`): The newly generated partial message.
            tools (`List[Tool]`, optional): Available functions or tools.
            **kwargs: Additional generation parameters passed to the LLM.

        Returns:
            Any: The raw output from the LLM API call (e.g., chat completion object).

        中文学习注释：
        OpenAI 协议的"长输出续写"通用兜底实现。

        注意：DashScope 与 DeepSeek 各自有更精确的 partial/prefix 协议，
        在子类中重写本方法。本基类的实现仅作为通用兜底（让 OpenAI 也能续写）。

        TODO 标注：理想方案是把本方法的 DashScope 特化逻辑搬到 dashscope_llm，
        当前为了"先能跑"暂时混合在基类中。
        """
        # ref: https://bailian.console.aliyun.com/?tab=doc#/doc/?type=model&url=https%3A%2F%2Fhelp.aliyun.com%2Fdocument_detail%2F2862210.html&renderType=iframe # noqa
        # TODO: Move to dashscope_llm and find a proper continue way for openai_llm generating
        if messages[-1].to_dict().get('partial', False):
            self._merge_partial_message(messages, new_message)
        else:
            # In platforms Bailian, setting `message.partial = True` indicates that the message
            #         is not yet complete and may be continued in the next generation step.
            # 阿里云百炼平台：partial=True 标记告诉服务端"这是未完成消息"，触发续写模式
            if messages[-1].content != new_message.content:
                messages.append(new_message)
            messages[-1].partial = True
        # api_calls 累计：用于追踪续写次数，便于诊断超长输出
        messages[-1].api_calls += 1

        return self._call_llm(messages, tools, **kwargs)

    def _continue_generate(self,
                           messages: List[Message],
                           completion,
                           tools: List[Tool] = None,
                           max_runs: Optional[int] = None,
                           **kwargs) -> Message:
        """Recursively continues generating until the model finishes naturally.

        This method checks whether the generation was stopped due to length limitations,
        and if so, triggers another call to the LLM using the accumulated context.

        Args:
            messages (`List[Message]`): The current conversation history.
            completion (`Any`): Initial or intermediate response from the LLM.
            tools (`List[Tool]`, optional): Optional list of available tools.
            **kwargs: Additional parameters used in generation.

        Returns:
            Message: A fully formed Message object containing the complete response.

        中文学习注释：
        非流式场景的"自动续写"递归方法（与 _stream_continue_generate 对应）。

        终止条件：
        - finish_reason 为 stop / tool_calls 等正常结束 → 返回 new_message；
        - 达到 max_runs 上限 → 强制返回当前结果；
        - finish_reason='length' 且未达上限 → 调用 _call_llm_for_continue_gen 续写并递归。

        最后通过 partial 标志判断是续写还是首次：
        - 续写完成：把累积内容 pop 出 messages 返回；
        - 首次完成：直接返回 new_message。
        """
        new_message = self._format_output_message(completion)
        if completion.choices[0].finish_reason in [
                'length', 'null'
        ] and (max_runs is None or max_runs != 0):
            logger.info(
                f'finish_reason: {completion.choices[0].finish_reason}， continue generate.'
            )
            completion = self._call_llm_for_continue_gen(
                messages, new_message, tools, **kwargs)
            return self._continue_generate(
                messages, completion, tools,
                max_runs - 1 if max_runs is not None else None, **kwargs)
        elif messages[-1].to_dict().get('partial', False):
            # 续写场景终止：把 partial 内容合并并返回（同时从 messages 中 pop 出）
            self._merge_partial_message(messages, new_message)
            messages[-1].partial = False
            return messages.pop(-1)
        else:
            return new_message

    def _format_input_message(self,
                              messages: List[Message]) -> List[Dict[str, Any]]:
        """Converts a list of Message objects into the format expected by the OpenAI API.

        Args:
            messages (`List[Message]`): List of Message objects.

        Returns:
            List[Dict[str, Any]]: List of dictionaries compatible with OpenAI's input format.

        中文学习注释：
        把内部 Message 序列转为 OpenAI API 期望的 dict 列表。

        关键步骤：
        1. 计算 cache_indice：找出哪一条消息需要打 cache_control（默认是 system）；
        2. 遍历每条消息：
           - 调用 to_dict_clean 清理内部字段（如 reasoning_content）；
           - 字符串 content 做 strip 去除前后空格；
           - 多模态 list content 保持原样；
           - 命中 cache_indice 时调用 _to_structured_content 加 cache_control；
        3. 通过 input_msg 白名单过滤字段，保证不向 API 发送不接受的字段。

        cache_indice 单点策略：
        只在 cache_indices 中取最大索引，对应"最长 prefix"那条消息打缓存标记，
        后续消息每次都不同（如 user query），不需要 cache。
        """
        # Determine if we need to add cache_control (for dashscope/anthropic)
        # 仅 DashScope/Anthropic 需要显式 cache_control；OpenAI 走自动缓存不打标记
        add_cache_control = self._prefix_cache_provider is not None

        # Determine which message index should have cache_control (the last matching one)
        # 计算需要打 cache_control 的消息 index：取最大（即最长 prefix 的最后一条）
        cache_indice = None
        if self._prefix_cache_enabled and add_cache_control:
            cache_indices = set()
            # Check for 'last_message' special value
            # 'last_message' 特殊值：缓存最后一条消息（适合 RAG 场景每轮 user 不同的情况）
            if 'last_message' in self._prefix_cache_roles and messages:
                cache_indices.add(len(messages) - 1)
            # Check for role-based caching
            role_cache = self._prefix_cache_roles - {'last_message'}
            for idx, msg in enumerate(messages):
                msg_role = msg.role if isinstance(msg, Message) else msg.get(
                    'role', '')
                if msg_role in role_cache:
                    cache_indices.add(idx)
            # 取最大 index：因为 OpenAI/Anthropic 协议要求 cache_control 标在 prefix 末尾
            cache_indice = max(cache_indices) if cache_indices else None

        openai_messages = []
        for idx, message in enumerate(messages):
            if isinstance(message, Message):
                # Only strip string content, keep list content as-is for multimodal
                # 多模态 list content 不能 strip（list 没有 strip 方法），仅字符串才处理
                if isinstance(message.content, str):
                    message.content = message.content.strip()
                message = message.to_dict_clean()
            else:
                message = dict(message)

            content = message.get('content', '')
            # Only strip string content, multimodal content (list) should be kept as-is
            if isinstance(content, str):
                content = content.strip()

            # Apply prefix cache structured content transformation
            # Only for string content, multimodal content is already structured
            # 命中 cache_indice 的消息：转为 structured content 并打 cache_control
            if cache_indice is not None and idx == cache_indice:
                content = self._to_structured_content(
                    content,
                    add_cache_control=True,
                    provider=self._prefix_cache_provider)

            # Build the message dict, handling both string and multimodal content
            formatted_message = {}
            for key, value in message.items():
                # 通过 input_msg 白名单过滤：避免把内部字段（如 reasoning_content）发给 API
                if key in self.input_msg:
                    # Only strip string values, keep other types as-is
                    if isinstance(value, str):
                        formatted_message[key] = value.strip() if value else ''
                    else:
                        formatted_message[key] = value

            # Always use the transformed content to support features like prefix caching
            # The content variable has been processed by _to_structured_content() if needed
            # 显式覆盖 content：因为 _to_structured_content 可能改变了 content 的形态
            formatted_message['content'] = content

            openai_messages.append(formatted_message)

        return openai_messages
