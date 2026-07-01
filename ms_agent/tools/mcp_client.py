# Copyright (c) ModelScope Contributors. All rights reserved.
"""
本文件实现 MS-Agent 的 MCP（Model Context Protocol）客户端。
它把 mcp 官方 SDK 的多种 transport（stdio / sse / streamable_http / websocket）封装成统一接口，
让 ToolManager 把任意 MCP server 中的工具像本地工具一样调用。

设计哲学：
- ToolBase 协议统一：MCPClient 是 ToolBase 的子类，可与本地工具混用；
- 多 server 同时连接：sessions 字典按 server_name 索引，多个 MCP server 可并行注册；
- 错误降级：远端工具异常不抛 Python 异常，而是返回错误字符串，避免对话中断；
- AsyncExitStack 全局管理资源生命周期，保证 cleanup 时按"后开先关"顺序释放。
"""
import os
from contextlib import AsyncExitStack
from datetime import timedelta
from types import TracebackType
from typing import Any, Dict, Literal, Optional

from mcp import ClientSession, ListToolsResult, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from ms_agent.config import Config
from ms_agent.config.env import Env
from ms_agent.llm.utils import Tool
from ms_agent.tools.base import ToolBase
from ms_agent.utils import enhance_error, get_logger
from omegaconf import DictConfig

logger = get_logger()

EncodingErrorHandler = Literal['strict', 'ignore', 'replace']

DEFAULT_ENCODING = 'utf-8'  # stdio transport 默认编码，与 MCP server 子进程的输出编码保持一致。
DEFAULT_ENCODING_ERROR_HANDLER: EncodingErrorHandler = 'strict'  # 编码错误策略默认 strict，避免静默吞掉无法解析的字节流。

DEFAULT_HTTP_TIMEOUT = 5  # HTTP 连接级超时（秒），覆盖建立握手阶段。
DEFAULT_SSE_READ_TIMEOUT = 60 * 5  # SSE 流式读取超时（秒），允许长任务持续接收事件。
CONNECTION_TIMEOUT = os.getenv('CONNECTION_TIMEOUT', 120)  # 整体连接超时，可由环境变量覆盖，便于在慢网环境调高。

DEFAULT_STREAMABLE_HTTP_TIMEOUT = timedelta(seconds=30)  # streamable HTTP 单请求级别超时。
DEFAULT_STREAMABLE_HTTP_SSE_READ_TIMEOUT = timedelta(seconds=60 * 5)  # streamable HTTP 模式下的 SSE 阶段超时。


class MCPClient(ToolBase):
    """MCP client for all mcp tools

    This class can hold multiple mcp servers.

    Args:
        config(`DictConfig`): The config instance.
        mcp_config(`Optional[Dict[str, Any]]`): Extra mcp servers in json format.

    MCPClient 是 ms-agent 中"消费外部 MCP server 工具"的客户端。
    它把多个 mcp ClientSession 集中托管在 sessions 字典里，并通过 ToolBase 协议暴露给 ToolManager。

    数据流向：
    config / mcp_config (JSON) → 解析后的 mcpServers → connect_to_server → ClientSession → list_tools → 注入 ToolManager 索引
    LLM tool_call → ToolManager → MCPClient.call_tool → ClientSession.call_tool → 远端 MCP server
    """

    def __init__(
        self,
        mcp_config: Optional[Dict[str, Any]] = None,
        config: Optional[DictConfig] = None,
    ):
        super().__init__(config)
        self.sessions: Dict[str, ClientSession] = {}  # 多 server 会话表：server_name → ClientSession。
        self.exit_stack = AsyncExitStack()  # 统一管理所有异步上下文，cleanup 时反向释放，避免资源泄漏。
        self.mcp_config: Dict[str, Dict[str, Any]] = {'mcpServers': {}}  # 标准化后的 MCP 配置，按 mcpServers 字段组织。
        if config is not None:
            # 把 YAML/DictConfig 形态的 mcpServers 转成 JSON 形态，统一后续处理路径。
            config_from_file = Config.convert_mcp_servers_to_json(config)
            self.mcp_config['mcpServers'].update(
                config_from_file.get('mcpServers', {}))
        self.exclude_functions = {}  # 按 server_name 维度记录的工具黑名单，过滤掉不希望暴露给 LLM 的远端工具。
        self.include_functions = {}  # 按 server_name 维度记录的工具白名单。
        if mcp_config is not None:
            # 程序内传入的 mcp_config 与配置文件 mcp 配置合并；后者作为基线，前者用于运行时补充。
            self.mcp_config['mcpServers'].update(
                mcp_config.get('mcpServers', {}))

    async def call_tool(self, server_name: str, tool_name: str,
                        tool_args: dict):
        """调用指定 MCP server 上的某个工具。

        与本地工具不同，MCPClient.call_tool 不直接执行 Python 函数，
        而是通过 mcp SDK 的 ClientSession 把请求经 transport 发送到远端 MCP server。

        返回类型设计：
        - 全为文本：返回字符串，便于直接拼到对话消息中；
        - 含资源（图片/文件等）：返回 dict，包含 text 与 resources 两部分，便于上层把多模态资源挂到 Message 上；
        - 出错：返回错误字符串，避免 raise 把整个对话循环打断。
        """
        response = await self.sessions[server_name].call_tool(
            tool_name, tool_args)

        texts = []
        resources = []
        if response.isError:
            # 远端工具明确报告错误：把所有内容拼成可读字符串返回，让 LLM 自行决策是否重试或换工具。
            sep = '\n\n'
            if all(isinstance(item, str) for item in response.content):
                return f'execute tool call error: [{server_name}]{tool_name}, {sep.join(response.content)}'
            else:
                item_list = []
                for item in response.content:
                    item_list.append(item.text)
                return f'execute tool call error: [{server_name}]{tool_name}, {sep.join(item_list)}'
        for content in response.content:
            if content.type == 'text':
                # 文本内容直接拼接，保留原顺序。
                texts.append(content.text)
            elif content.type == 'resource':
                # 资源内容序列化为 JSON 文本，并保留 dict 形态以便后续 ToolResult 提取 resources 字段。
                import json5
                json_str = content.resource.model_dump_json(by_alias=True)
                texts.append(json_str)
                resources.append(json5.loads(json_str))

        if resources:
            # 含资源时返回结构化结果，让上层 LLMAgent.parallel_tool_call 把 resources 挂到 Message 上。
            return {'text': '\n\n'.join(texts), 'resources': resources}

        return '\n\n'.join(texts)

    async def get_tools(self) -> Dict:
        """枚举每个 MCP server 的工具列表并归一化为 Tool 对象。
=
        本方法的核心要点：
        1. 对每个 server 调用 list_tools，可能因网络/server 故障抛错，需用 enhance_error 包装上下文；
        2. 应用 include/exclude 过滤实现工具白/黑名单；
        3. 转换为 ms-agent 内部统一的 Tool 结构，让 ToolManager 能与本地工具一视同仁地索引。
        """
        tools = {}
        for key, session in self.sessions.items():
            tools[key] = []
            try:
                response = await session.list_tools()
            except Exception as e:
                # 包一层带 server 名的错误消息，让排障时能立即定位到哪个 MCP server 失败。
                new_eg = enhance_error(
                    e, f'MCP `{key}` list tool failed, details: ')
                raise new_eg from e
            _session_tools = response.tools
            exclude = []
            include = []
            if self.include_functions:
                if key in self.include_functions:
                    include = self.include_functions[key]
            elif self.exclude_functions:
                if key in self.exclude_functions:
                    exclude = self.exclude_functions[key]
            # 先按黑名单去除，再按白名单收紧；保证 include 与 exclude 互斥语义在 connect 阶段已校验。
            _session_tools = [
                t for t in _session_tools if t.name not in exclude
            ]
            if include:
                _session_tools = [
                    t for t in _session_tools if t.name in include
                ]
            # 把 mcp SDK 的 Tool 对象转成 ms-agent 内部 Tool 结构，统一接入 ToolManager。
            _session_tools = [
                Tool(
                    tool_name=t.name,
                    server_name=key,
                    description=t.description,
                    parameters=t.inputSchema) for t in _session_tools
            ]
            tools[key].extend(_session_tools)
        return tools

    @staticmethod
    def print_tools(server_name: str, tools: ListToolsResult):
        tools = tools.tools
        sep = ','
        if len(tools) > 10:
            tools = [tool.name for tool in tools][:10]
            logger.info(
                f'\nConnected to server "{server_name}" '
                f'with tools: \n{sep.join(tools)}\nOnly list first 10 of them.'
            )
        else:
            tools = [tool.name for tool in tools]
            logger.info(f'\nConnected to server "{server_name}" '
                        f'with tools: \n{sep.join(tools)}.')

    async def connect_to_server(self,
                                server_name: str,
                                timeout: int = CONNECTION_TIMEOUT,
                                **kwargs):
        """连接单个 MCP server，并把 ClientSession 注册到 self.sessions。

        
        这是 ms-agent 与 MCP 协议交互最关键的方法。
        kwargs 中的 transport/type 字段决定 transport 分支：
        - sse：单向流式 HTTP；
        - websocket：双向流，需要 mcp[ws] 额外依赖；
        - streamable_http：默认值，对应 MCP 1.0+ 推荐的双向 HTTP；
        - command + args：本地子进程的 stdio transport，是 Claude Desktop 等工具的默认形态。

        资源管理：
        所有上下文进入 self.exit_stack，cleanup 时按 LIFO 顺序释放，避免 sessions 泄漏。
        """
        logger.info(f'connect to {server_name}')
        # transport: stdio, sse, streamable_http, websocket
        transport = kwargs.get('transport') or kwargs.get('type')
        command = kwargs.get('command')
        url = kwargs.get('url')
        session_kwargs = kwargs.get('session_kwargs')
        if url:
            if transport and transport.lower() == 'sse':
                logger.info(
                    '`transport` or `type` is configured as "sse", using sse transport.'
                )
                # SSE 模式：HTTP server 推送事件，单向通道。适合远端模型推流场景。
                sse_transport = await self.exit_stack.enter_async_context(
                    sse_client(
                        url, kwargs.get('headers'),
                        kwargs.get('timeout', DEFAULT_HTTP_TIMEOUT),
                        kwargs.get('sse_read_timeout',
                                   DEFAULT_SSE_READ_TIMEOUT)))
                read, write = sse_transport

            elif transport and transport.lower() == 'websocket':
                logger.info(
                    '`transport` or `type` is configured as "websocket", using websocket transport.'
                )
                # WebSocket 模式：真正的双向流，需要可选依赖 mcp[ws]。
                try:
                    from mcp.client.websocket import websocket_client
                except ImportError:
                    raise ImportError(
                        'Could not import websocket_client. '
                        'To use Websocket connections, please install the required dependency with: '
                        "'pip install mcp[ws]' or 'pip install websockets'"
                    ) from None
                websocket_transport = await self.exit_stack.enter_async_context(
                    websocket_client(url))
                read, write = websocket_transport

            else:
                logger.info(
                    'Using streamable_http transport. To configure a different transport such as sse, please'
                    'set the `type` or `transport` variable to "sse".')
                # streamable_http：MCP 1.0+ 默认 transport，结合 HTTP 与 SSE 的优点，支持长会话。
                try:
                    from mcp.client.streamable_http import streamablehttp_client
                except ImportError:
                    raise ImportError(
                        'Could not import streamablehttp_client. '
                        'To use streamable http connections, please upgrade to the latest version of mcp with: '
                        "'pip install -U mcp'") from None
                httpx_client_factory = kwargs.get('httpx_client_factory')
                other_kwargs = {}
                if httpx_client_factory is not None:
                    # 允许调用方注入自定义 httpx 客户端，例如配置代理、客户端证书。
                    other_kwargs['httpx_client_factory'] = httpx_client_factory
                streamable_transport = await self.exit_stack.enter_async_context(
                    streamablehttp_client(
                        url,
                        headers=kwargs.get('headers'),
                        timeout=kwargs.get('timeout',
                                           DEFAULT_STREAMABLE_HTTP_TIMEOUT),
                        sse_read_timeout=kwargs.get(
                            'sse_read_timeout',
                            DEFAULT_STREAMABLE_HTTP_SSE_READ_TIMEOUT),
                        **other_kwargs))
                read, write, _ = streamable_transport

            session_kwargs = session_kwargs or {}
            # session_kwargs 可能携带额外读超时，统一在这里拿出后重新封装。
            timeout = max(
                session_kwargs.pop('read_timeout_seconds', timeout), 1)
            session = await self.exit_stack.enter_async_context(
                ClientSession(
                    read,
                    write,
                    read_timeout_seconds=timedelta(seconds=timeout),
                    **session_kwargs))

        elif command:
            # transport: 'stdio'
            # 本地子进程模式：常见于桌面客户端、开发本地 MCP server。
            args = kwargs.get('args')
            if not args:
                raise ValueError(
                    "'args' parameter is required for stdio connection")
            server_params = StdioServerParameters(
                command=command,
                args=args,
                env=kwargs.get('env'),
                encoding=kwargs.get('encoding', DEFAULT_ENCODING),
                encoding_error_handler=kwargs.get(
                    'encoding_error_handler', DEFAULT_ENCODING_ERROR_HANDLER),
            )

            stdio, write = await self.exit_stack.enter_async_context(
                stdio_client(server_params))
            session = await self.exit_stack.enter_async_context(
                ClientSession(stdio, write))
        else:
            raise ValueError(
                "'url' or 'command' parameter is required for connection")

        # 完成 MCP 协议握手并协商 capabilities，必须等待 initialize 返回。
        await session.initialize()
        # Store session
        self.sessions[server_name] = session
        # 立即列出工具，便于在日志里展示远端能力，方便调试和审计。
        self.print_tools(server_name, await session.list_tools())
        return server_name

    async def connect(self, timeout: int = CONNECTION_TIMEOUT):
        """ToolBase 协议的统一连接入口：批量连接所有 mcpServers 中声明的远端服务。

        - 环境变量从 .env 加载，避免在配置文件中硬编码 API key；
        - 每个 server 独立连接，单个失败会包装成更可读的异常并抛出，避免吞错；
        - exclude/include 参数支持按 server 维度限制工具暴露。
        """
        assert self.mcp_config, 'MCP config is required'
        envs = Env.load_env()
        mcp_config = self.mcp_config['mcpServers']
        for name, server in mcp_config.items():
            try:
                # 环境变量解析：如果配置中给了显式值就用配置；否则回退到当前环境变量。
                env_dict = server.pop('env', {})
                env_dict = {
                    key: value if value else envs.get(key, '')
                    for key, value in env_dict.items()
                }
                if 'exclude' in server:
                    self.exclude_functions[name] = server.pop('exclude')
                if 'include' in server:
                    self.include_functions[name] = server.pop('include')
                # include 与 exclude 互斥：避免歧义。
                assert (not self.include_functions.get(name)) or (
                    not self.exclude_functions.get(name)
                ), 'Set either `include` or `exclude` in tools config.'
                timeout = server.pop('timeout', timeout)
                await self.connect_to_server(
                    server_name=name, env=env_dict, timeout=timeout, **server)
            except Exception as e:
                # 把上下文（哪个 server 失败）补充进异常，便于调试。
                new_eg = enhance_error(e, f'Connect `{name}` failed, details:')
                raise new_eg from e

    async def add_mcp_config(self, mcp_config: Dict[str, Dict[str, Any]]):
        """动态注册更多 MCP server。

        典型场景：LLMAgent.run 中根据 user 输入临时注入额外 MCP 工具。
        本方法会跳过已存在且无差异的 server，避免重复连接。
        """
        if mcp_config is None:
            return
        new_mcp_config = mcp_config.get('mcpServers', {})
        servers = self.mcp_config.setdefault('mcpServers', {})
        envs = Env.load_env()
        for name, server in new_mcp_config.items():
            if name in servers and servers[name] == server:
                # 同名同配置直接跳过：避免重复 connect 浪费资源。
                continue
            else:
                servers[name] = server
                env_dict = server.pop('env', {})
                env_dict = {
                    key: value if value else envs.get(key, '')
                    for key, value in env_dict.items()
                }
                if 'exclude' in server:
                    self.exclude_functions[name] = server.pop('exclude')
                await self.connect_to_server(
                    server_name=name, env=env_dict, **server)
        self.mcp_config['mcpServers'].update(new_mcp_config)

    async def cleanup(self):
        """Clean up resources

        
        AsyncExitStack.aclose 会按 LIFO 顺序释放所有进入过的 transport / ClientSession，
        保证 stdio 子进程被结束、HTTP 连接被关闭，无残留资源。
        """
        await self.exit_stack.aclose()

    async def __aenter__(self) -> 'MCPClient':
        """支持 async with 语法：进入时自动 connect。"""
        try:
            await self.connect()
            return self
        except Exception:
            # 中途出错也保证已建立的连接被释放。
            await self.exit_stack.aclose()
            raise

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """退出 async with 时统一释放资源。"""
        await self.exit_stack.aclose()
