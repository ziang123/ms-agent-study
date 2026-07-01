# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import importlib
import inspect
import os
import sys
import uuid
from copy import copy
from types import TracebackType
from typing import Any, Dict, List, Optional

import json
from ms_agent.llm.utils import Tool, ToolCall
from ms_agent.tools.agent_tool import AgentTool
from ms_agent.tools.base import ToolBase
from ms_agent.tools.code import CodeExecutionTool, LocalCodeExecutionTool
from ms_agent.tools.filesystem_tool import FileSystemTool
from ms_agent.tools.image_generator import ImageGenerator
from ms_agent.tools.mcp_client import MCPClient
from ms_agent.tools.search.websearch_tool import WebSearchTool
from ms_agent.tools.split_task import SplitTask
from ms_agent.tools.todolist_tool import TodoListTool
from ms_agent.tools.video_generator import VideoGenerator
from ms_agent.utils import get_logger
from ms_agent.utils.constants import TOOL_PLUGIN_NAME

logger = get_logger()

MAX_TOOL_NAME_LEN = int(os.getenv('MAX_TOOL_NAME_LEN', 64))  # OpenAI 等模型对工具名长度有上限，超出会被拒绝；这里默认 64。
TOOL_CALL_TIMEOUT = int(os.getenv('TOOL_CALL_TIMEOUT', 30))  # 单次工具调用超时秒数：避免被远端工具拖死整个对话循环。
MAX_CONCURRENT_TOOLS = int(os.getenv('MAX_CONCURRENT_TOOLS', 20))  # 全局工具并发上限：用 Semaphore 实现，保护本地资源与外部 API 限速。


class ToolManager:
    """Interacting with Agent class, hold all tools

    ToolManager 是 LLMAgent 与所有工具之间的"枢纽"。
    它做三件事：
    1. 注册：把 MCPClient、FileSystemTool、SkillToolSet、TodoListTool 等所有 ToolBase 子类注册进来；
    2. 索引：把工具按 "server_name---tool_name" 拼成全局唯一键，写入 _tool_index；
    3. 调度：提供 single_call_tool / parallel_call_tool 入口，统一处理超时、并发限流与错误降级。

    架构意义：
    - LLMAgent 不需要知道具体工具实现，只与 ToolManager 交互；
    - ToolBase 抽象 + ToolManager 调度形成"插件总线"，新工具只要继承 ToolBase 即可加入。
    """

    TOOL_SPLITER = '---'  # server 名与工具名之间的分隔符；选择 --- 是因为不容易与函数名冲突。

    def __init__(self,
                 config,
                 mcp_config: Optional[Dict[str, Any]] = None,
                 mcp_client: Optional[MCPClient] = None,
                 **kwargs):
        """构造函数：根据 config 自动启用对应的扩展工具集合。

        config.tools 中只要存在某个工具子段，就会启用对应工具。
        例如：
            tools:
              file_system: ...
              code_executor:
                implementation: sandbox
              web_search: ...

        会自动启用 FileSystemTool、CodeExecutionTool、WebSearchTool。
        """
        self.config = config
        self.trust_remote_code = kwargs.get('trust_remote_code', False)  # 控制是否允许加载外部 Python 插件，是安全核心字段。

        self.extra_tools: List[ToolBase] = []  # 非 MCP 工具集合：按 config 顺序注册，可与 MCP 工具混用。
        self.has_split_task_tool = False
        # 以下系列条件根据 config.tools 子字段是否存在来决定要不要启用某个工具。
        if hasattr(config, 'tools') and hasattr(config.tools, 'split_task'):
            self.extra_tools.append(SplitTask(config))
        if hasattr(config, 'tools') and hasattr(config.tools,
                                                'image_generator'):
            self.extra_tools.append(ImageGenerator(config))
        if hasattr(config, 'tools') and hasattr(config.tools,
                                                'video_generator'):
            self.extra_tools.append(VideoGenerator(config))
        if hasattr(config, 'tools') and hasattr(config.tools, 'file_system'):
            # FileSystemTool 需要 trust_remote_code 才能开放 allow_read_all_files，避免越权读取。
            self.extra_tools.append(
                FileSystemTool(
                    config, trust_remote_code=self.trust_remote_code))
        if hasattr(config, 'tools') and hasattr(config.tools, 'code_executor'):
            # 代码执行工具支持两种实现：本地 Python 环境与 Docker 沙箱；默认沙箱更安全。
            code_exec_cfg = getattr(config.tools, 'code_executor')
            implementation = getattr(code_exec_cfg, 'implementation',
                                     'sandbox')
            if isinstance(implementation,
                          str) and implementation.lower() == 'python_env':
                self.extra_tools.append(LocalCodeExecutionTool(config))
            elif isinstance(implementation,
                            str) and implementation.lower() == 'sandbox':
                self.extra_tools.append(CodeExecutionTool(config))
            else:
                logger.warning(
                    f'Unknown code execution implementation: {implementation},'
                    f'using sandbox instead.')
                self.extra_tools.append(CodeExecutionTool(config))
        if hasattr(config, 'tools') and hasattr(config.tools,
                                                'financial_data_fetcher'):
            from ms_agent.tools.findata.findata_fetcher import FinancialDataFetcher
            self.extra_tools.append(FinancialDataFetcher(config))
        if hasattr(config, 'tools') and getattr(config.tools, 'agent_tools',
                                                None):
            # Agent-as-tool：让一个子 Agent 被外层主 Agent 当作工具调用，是多 Agent 协作的关键模式。
            agent_tool = AgentTool(
                config, trust_remote_code=self.trust_remote_code)
            if agent_tool.enabled:
                self.extra_tools.append(agent_tool)
        if hasattr(config, 'tools') and hasattr(config.tools, 'todo_list'):
            self.extra_tools.append(TodoListTool(config))
        if hasattr(config, 'tools') and hasattr(config.tools, 'web_search'):
            self.extra_tools.append(WebSearchTool(config))
        self.tool_call_timeout = getattr(config, 'tool_call_timeout',
                                         TOOL_CALL_TIMEOUT)  # 单次工具调用超时；优先使用 config，其次回退到环境变量默认值。
        local_dir = self.config.local_dir if hasattr(self.config,
                                                     'local_dir') else None
        if hasattr(config, 'tools') and hasattr(config.tools,
                                                TOOL_PLUGIN_NAME):
            # 工具插件机制：允许 config.tools.tool_plugins 列出额外 Python 模块作为工具加载。
            plugins = getattr(config.tools, TOOL_PLUGIN_NAME)
            for plugin in plugins:
                subdir = os.path.dirname(plugin)
                _plugin = os.path.basename(plugin)
                assert local_dir is not None, 'Using external py files, but local_dir cannot be found.'
                if subdir:
                    subdir = os.path.join(local_dir, str(subdir))
                if not self.trust_remote_code:
                    # 关键安全闸门：未授权 trust_remote_code 时禁止加载外部 Python 文件。
                    raise AssertionError(
                        '[External Code Found] Your config file contains external code, '
                        'instantiate the code may be UNSAFE, if you trust the code, '
                        'please pass `trust_remote_code=True` or `--trust_remote_code true`'
                    )
                if local_dir not in sys.path:
                    sys.path.insert(0, local_dir)
                if subdir and subdir not in sys.path:
                    sys.path.insert(0, subdir)
                if _plugin.endswith('.py'):
                    _plugin = _plugin[:-3]
                plugin_file = importlib.import_module(_plugin)
                module_classes = {
                    name: cls
                    for name, cls in inspect.getmembers(
                        plugin_file, inspect.isclass)
                }
                for name, cls in module_classes.items():
                    # Find cls which base class is `ToolBase`
                    # 只注册继承自 ToolBase 且属于本插件模块的类，避免误注册 import 进来的其他类。
                    if issubclass(cls, ToolBase) and cls.__module__ == _plugin:
                        self.register_tool(cls(self.config))
        self._tool_index = {}  # 全局工具索引：key 形如 "server---tool"，value 为 (ToolBase 实例, server_name, tool 元数据)。

        # Used temporarily during async initialization; the actual client is managed in self.servers
        # mcp_client 与 mcp_config 是 MCP 工具的两种入参形态；
        # connect 阶段优先使用外部传入的 client，否则自行构造一个 MCPClient。
        self.mcp_client = mcp_client
        self.mcp_config = mcp_config
        self.servers = None
        self._managed_client = mcp_client is None  # 标记是否需要由 ToolManager 负责 cleanup MCP 客户端。

        # Initialize concurrency limiter (will be set in connect)
        self._concurrent_limiter = None  # 全局工具并发限流器；在 connect() 中初始化。
        self._init_lock = None  # 兜底初始化锁，单元测试或异常路径下保证限流器只被创建一次。

    def register_tool(self, tool: ToolBase):
        """运行期向 ToolManager 注入新的 ToolBase 实例。

    
        典型场景：LLMAgent.prepare_skills 中创建 SkillToolSet 后调用本方法，使其与其它工具共享一套调度。
        注意：注册后还需要 reindex_tool 才能让新工具进入 _tool_index。
        """
        self.extra_tools.append(tool)

    async def connect(self):
        """异步初始化所有工具：连接 MCP server、连接扩展工具、构建索引。

    
        三步走：
        1. 选择或新建 MCPClient 并完成 connect；
        2. 对所有 extra_tools 调用 connect；
        3. reindex_tool 把所有工具放入 _tool_index 全局索引。
        """
        if self.mcp_client and isinstance(self.mcp_client, MCPClient):
            # 复用外部传入的 MCPClient：通常用于多 Agent 共享同一组 MCP 工具，避免重复连接。
            self.servers = self.mcp_client
            await self.servers.add_mcp_config(self.mcp_config)
            self.mcp_config = self.servers.mcp_config
        else:
            # 自建 MCPClient：默认形态，由 ToolManager 自行管理生命周期。
            self.servers = MCPClient(self.mcp_config, self.config)
            await self.servers.connect()
        for tool in self.extra_tools:
            # 给每个非 MCP 工具一个 connect 钩子；多数实现是空函数，但代码执行/沙箱工具会在这里准备运行环境。
            await tool.connect()
        await self.reindex_tool()

        # Initialize concurrency limiter
        # 全局并发上限：避免同时打 N 个外部 API 把对方/本地资源打挂。
        self._concurrent_limiter = asyncio.Semaphore(MAX_CONCURRENT_TOOLS)
        logger.info(f'Tool concurrency limit set to {MAX_CONCURRENT_TOOLS}')

    async def cleanup(self):
        """统一释放所有工具资源。
    
        与 connect 对应：先释放 MCPClient（仅在自建时），再依次清理 extra_tools。
        所有错误都被 except 吞掉，因为 cleanup 阶段最重要的是"尽量回收资源"。
        """
        if self._managed_client and self.servers:
            try:
                await self.servers.cleanup()
            except Exception:  # noqa
                pass
        self.servers = None
        for tool in self.extra_tools:
            try:
                await tool.cleanup()
            except Exception:  # noqa
                pass

    async def reindex_tool(self):
        """构建 _tool_index 全局索引。

    
        所有工具最终都会以 "server_name---tool_name" 形式登记到一个 dict，方便：
        1. 通过工具名 O(1) 找到具体 ToolBase 实例；
        2. 防重名：同名工具直接 assert 报错；
        3. 名称截断：工具名长度受限，需要在 server 名过长时主动截断。
        """

        def extend_tool(tool_ins: ToolBase, server_name: str,
                        tool_list: List[Tool]):
            for tool in tool_list:
                # Subtract the length of the tool name splitter
                # 名称由 server + spliter + tool_name 组成；超长时优先截断 server，保证 tool_name 不被截。
                max_server_len = MAX_TOOL_NAME_LEN - len(
                    tool['tool_name']) - len(self.TOOL_SPLITER)
                if len(server_name) > max_server_len:
                    key = f"{server_name[:max(0, max_server_len)]}{self.TOOL_SPLITER}{tool['tool_name']}"
                else:
                    key = f"{server_name}{self.TOOL_SPLITER}{tool['tool_name']}"
                # 防止两个工具集合中出现完全同名的工具，避免索引覆盖。
                assert key not in self._tool_index, f'Tool name duplicated {tool["tool_name"]}'
                tool = copy(tool)
                tool['tool_name'] = key
                # 三元组索引：执行实例 + 原 server 名 + 改名后的 tool 元数据。
                self._tool_index[key] = (tool_ins, server_name, tool)

        mcps = await self.servers.get_tools()
        # 先把 MCP server 的工具批量入索引，再处理本地 extra_tools；
        # 顺序保证统一，但 _tool_index 仅记录引用，所以顺序不影响行为。
        for server_name, tool_list in mcps.items():
            extend_tool(self.servers, server_name, tool_list)
        for extra_tool in self.extra_tools:
            tools = await extra_tool.get_tools()
            for server_name, tool_list in tools.items():
                extend_tool(extra_tool, server_name, tool_list)

    async def get_tools(self):
        """返回当前可用的工具列表，按工具名排序。

    
        排序的目的是让 LLM 看到的工具列表稳定，从而提高 prompt 缓存命中率：
        - 多 MCP server 启动顺序变化不会改变工具顺序；
        - 进程重启后仍能复用前缀缓存。
        """
        # Return tools in deterministic order to improve prompt/prefix cache hit rate
        # across process restarts and across different MCP tool listing orders.
        tools = [value[2] for value in self._tool_index.values()]
        return sorted(tools, key=lambda t: (t.get('tool_name', ''), ))

    async def single_call_tool(self, tool_info: ToolCall):
        """单次工具调用入口：处理参数解析、并发限流、超时与异常降级。

    
        关键点：
        1. 限流：进入 Semaphore，保证同一时间最多 MAX_CONCURRENT_TOOLS 个工具并发；
        2. 参数标准化：LLM 输出常常是 JSON 字符串，需要 loads；解析失败则把错误返回让模型重试；
        3. 超时保护：用 asyncio.wait_for 避免单个工具阻塞主对话循环；
        4. 错误降级：异常被 catch 后返回字符串，不抛出，保证 LLMAgent.step 不会被打断。
        """
        if self._concurrent_limiter is None:
            # 兜底初始化：单元测试或异常路径下可能跳过 connect()，这里二次校验并安全初始化。
            if self._init_lock is None:
                self._init_lock = asyncio.Lock()
            async with self._init_lock:
                if self._concurrent_limiter is None:
                    self._concurrent_limiter = asyncio.Semaphore(
                        MAX_CONCURRENT_TOOLS)

        async with self._concurrent_limiter:
            # 截断日志：工具参数有可能很长（比如完整文件内容），日志中只保留前 1024 字符。
            brief_info = json.dumps(tool_info, ensure_ascii=False)
            if len(brief_info) > 1024:
                brief_info = brief_info[:1024] + '...'
            try:
                tool_name = tool_info['tool_name']
                tool_args = tool_info['arguments']
                # 工具参数有时是字符串（特定模型直接吐 JSON 字符串），需要尝试反序列化。
                while isinstance(tool_args, str):
                    try:
                        tool_args = json.loads(tool_args)
                    except Exception:  # noqa
                        return f'The input {tool_args} is not a valid JSON, fix your arguments and try again'
                assert tool_name in self._tool_index, f'Tool name {tool_name} not found'
                tool_ins, server_name, _ = self._tool_index[tool_name]
                call_args = tool_args
                if isinstance(tool_ins, AgentTool):
                    # AgentTool 调用需要带 __call_id 以便子 Agent 关联回主 Agent 的 tool_call。
                    call_args = dict(tool_args or {})
                    call_id = tool_info.get('id') or str(uuid.uuid4())
                    call_args['__call_id'] = call_id
                # 真实调用：把全局工具名拆出原始 tool_name 后再传给 ToolBase 实例。
                response = await asyncio.wait_for(
                    tool_ins.call_tool(
                        server_name,
                        tool_name=tool_name.split(self.TOOL_SPLITER)[1],
                        tool_args=call_args),
                    timeout=self.tool_call_timeout)
                return response
            except asyncio.TimeoutError:
                import traceback
                logger.warning(traceback.format_exc())
                # 超时降级：返回字符串而不是抛异常，避免对话被打断。
                # TODO: How to get the information printed by the tool before hanging to return to the model?
                return f'Execute tool call timeout: {brief_info}'
            except Exception as e:
                import traceback
                logger.warning(traceback.format_exc())
                # 通用降级：把错误信息回传给模型，让模型自我修正参数后重试。
                return f'Tool calling failed: {brief_info}, details: {str(e)}'

    async def parallel_call_tool(self, tool_list: List[ToolCall]):
        """并发执行多个工具调用，等所有结果回来后返回。

    
        ToolManager 在这里只做"批量发车"，真正的限流在 single_call_tool 内部 Semaphore 中实现，
        因此即使 LLM 一次发出 50 个 tool_call 也不会同时执行超过 MAX_CONCURRENT_TOOLS。
        """
        tasks = [self.single_call_tool(tool) for tool in tool_list]
        result = await asyncio.gather(*tasks)
        return result

    async def __aenter__(self) -> 'ToolManager':
        """async with 入口；目前未做额外初始化，需要显式 await connect()。"""

        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """async with 退出钩子；当前实现为空，由调用方主动 cleanup()。"""
        pass
