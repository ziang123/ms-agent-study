# Copyright (c) ModelScope Contributors. All rights reserved.
"""
本模块定义所有工具的统一基类 ToolBase，是 ms-agent 工具系统的核心抽象。

为什么独立成模块：
- ms-agent 的工具来源多样（本地 Python 实现、MCP server、Skills 子系统、插件），需要统一协议；
- 通过 ToolBase 让 ToolManager 不必关心工具实现细节，只需调标准接口；
- 集中处理 include/exclude 过滤，避免每个工具实现重复逻辑。

架构意义：
- 在 ms-agent 工具栈中是"协议层"：所有工具实现都继承 ToolBase；
- 与 ToolManager 配合：ToolManager 用 ToolBase 协议统一注册、调度、清理；
- include/exclude 是工具安全边界的第一层：在配置层面就能裁剪暴露范围。
"""
from abc import abstractmethod
from typing import Any, Dict

from ms_agent.utils.constants import DEFAULT_OUTPUT_DIR
from omegaconf import DictConfig


class ToolBase:
    """The base class for all tools.
    Note: A subclass of ToolBase can manage multiple tools or servers.

    ToolBase 是 ms-agent 内所有工具的统一协议层。
    这里的"工具"不一定是一只具体函数，也可以是一个工具集合、一个 MCP server 管理器、一个文件系统工具组。

    三个核心契约：
    1. connect()：建立外部资源连接，例如 MCP 会话、沙箱、API 客户端；
    2. get_tools()：返回给 LLM 的 JSON Schema 工具描述；
    3. call_tool()：根据 server_name + tool_name + tool_args 执行真实调用。

    架构意义：
    ToolManager 不关心具体工具来自本地 Python、MCP server 还是插件，只要实现 ToolBase 即可统一索引和并发调度。

    ToolBase 不强制要求"一个 tool = 一个类"，允许一个 ToolBase 子类托管多个 tool；
    这种设计灵活性来自实际需求：MCPClient 一个实例可能管理 N 个 server，每个 server 又有 N 个 tool。
    """

    def __init__(self, config):
        self.config = config  # 全局配置树：工具实现从这里读取自己的 config.tools.<tool_name> 局部配置。
        self.exclude_functions = []  # 黑名单：ToolBase.get_tools() 会过滤这些函数，常用于禁用危险/昂贵工具。
        self.include_functions = []  # 白名单：一旦设置，只暴露列出的函数；与 exclude_functions 互斥。
        self.output_dir = getattr(self.config, 'output_dir',
                                  DEFAULT_OUTPUT_DIR)  # 工具产物默认输出目录，例如文件工具、代码执行工具都会用到。

    def exclude_func(self, tool_config: DictConfig):
        """读取工具级 include/exclude 配置并建立暴露策略。

        这是工具安全边界的第一层：同一个 ToolBase 子类可以实现很多函数，
        但最终暴露给 LLM 的函数集合可以通过配置裁剪。

        include 与 exclude 互斥的原因：
        - include 是最小授权模型，只允许指定函数；
        - exclude 是默认开放再禁用部分函数；
        两者同时存在会产生优先级歧义，因此这里用 assert 强制配置清晰。

        典型用例：
        - 配置 file_system 工具时只允许读不允许写：include=['read_file', 'list_files']；
        - 配置 sandbox 时禁止某些危险命令：exclude=['rm', 'curl']。
        """
        if tool_config is not None:
            self.exclude_functions = getattr(tool_config, 'exclude', [])
            self.include_functions = getattr(tool_config, 'include', [])

        assert (not self.exclude_functions) or (
            not self.include_functions
        ), 'Set either `include` or `exclude` in tools config.'

    @abstractmethod
    async def connect(self) -> None:
        """Connect the tool.

        Returns:
            None
        Raises:
            Exceptions if anything goes wrong.

        connect() 是工具的异步初始化钩子。
        典型用途：
        - MCPClient 在这里连接远程/本地 MCP server；
        - 代码执行工具在这里准备沙箱；
        - WebSearch / 文件工具可以在这里初始化客户端或输出警告。

        设计意义：
        构造函数保持轻量，真正需要 IO 的初始化统一放到 connect()，便于 ToolManager 并入 Agent 生命周期。

        
        把 IO 初始化放 connect 而非 __init__：
        - __init__ 不能 await，无法做异步操作；
        - 测试时构造对象不应触发真实 IO；
        - connect 失败时可以重试，构造失败则抛异常太重。
        """
        pass

    async def cleanup(self) -> None:
        """Disconnect and clean up the tool.

        Returns:
            None
        Raises:
            Exceptions if anything goes wrong.

        cleanup() 是工具释放资源的生命周期钩子。
        ToolManager.cleanup() 会逐个调用它，关闭 MCP 会话、沙箱、文件句柄或网络连接。
        默认实现为空，表示无状态工具不需要清理。

        默认空实现是关键设计：让无状态工具（如 web_search）不必为了 ToolBase 协议而硬写 cleanup。
        """
        pass

    async def get_tools(self) -> Dict[str, Any]:
        """List tools available.

        Returns:
            A Dict of {server_name: tools}

        get_tools() 是暴露给 ToolManager 的标准入口。
        子类只需实现 _get_tools_inner() 返回完整工具列表，ToolBase 在这里统一套用 include/exclude 过滤。

        数据结构约定：
        {
            "server_name": [Tool(...), Tool(...)]
        }
        server_name 是命名空间，ToolManager 会把它与 tool_name 拼成全局唯一工具名。

        
        分层设计：
        - get_tools（公开）：做过滤；
        - _get_tools_inner（子类实现）：返回原始列表。
        这样所有子类共享过滤逻辑，避免重复代码。
        """
        tools = await self._get_tools_inner()
        output = {}
        for server, tool_list in tools.items():
            available_tools = []
            for tool in tool_list:
                if self.include_functions:
                    # 白名单模式：只暴露明确允许的函数，适合高风险工具集。
                    if tool['tool_name'] in self.include_functions:
                        available_tools.append(tool)
                elif self.exclude_functions:
                    # 黑名单模式：暴露除禁用函数外的所有工具，适合常规便利配置。
                    if tool['tool_name'] not in self.exclude_functions:
                        available_tools.append(tool)
                else:
                    # 默认全量暴露，由具体工具自身负责安全校验。
                    available_tools.append(tool)
            output[server] = available_tools
        return output

    @abstractmethod
    async def _get_tools_inner(self) -> Dict[str, Any]:
        """返回工具原始清单，由 get_tools() 统一做 include/exclude 过滤。

        子类实现时应只关心"我有哪些工具"，不要重复实现过滤逻辑。
        这让本地工具、MCPClient、SkillToolSet 都共享相同暴露策略。

        模板方法模式：基类定义骨架（get_tools），子类填具体内容（_get_tools_inner）。
        """
        pass

    @abstractmethod
    async def call_tool(self, server_name: str, *, tool_name: str,
                        tool_args: dict) -> str:
        """Call a tool.

        Args:
            server_name(`str`): The server name of the tool.
            tool_name: The tool name.
            tool_args: The tool args in dict format.

        Returns:
            Calling result in string format.

        call_tool() 是工具执行入口。
        ToolManager 已经通过 _tool_index 找到具体 ToolBase 实例，因此这里接收的是：
        - server_name：工具命名空间，例如 file_system、skills、某个 MCP server 名；
        - tool_name：命名空间内部的原始函数名；
        - tool_args：LLM 生成并经 JSON 解析后的参数 dict。

        设计意义：
        同一个 ToolBase 子类可以托管多个 server 或多个工具函数，call_tool 通过 server_name/tool_name 做二级分发。

        
        返回值约定为 str：
        - LLM 工具调用结果最终要回传给模型作为 user message，必须是字符串；
        - 复杂结果（如 dict）由实现方自己 json.dumps，让 ToolManager 协议简单。
        """
        pass
