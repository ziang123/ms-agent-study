# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import importlib
import inspect
import os.path
import sys
import threading
import uuid
from contextlib import contextmanager
from copy import deepcopy, copy
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple, Union

import json
from ms_agent.agent.runtime import Runtime
from ms_agent.callbacks import Callback, callbacks_mapping
from ms_agent.knowledge_search import SirchmunkSearch
from ms_agent.llm.llm import LLM
from ms_agent.llm.utils import Message, ToolResult
from ms_agent.memory import Memory, get_memory_meta_safe, memory_mapping
from ms_agent.memory.memory_manager import SharedMemoryManager
from ms_agent.rag.base import RAG
from ms_agent.rag.utils import rag_mapping
from ms_agent.tools import ToolManager
from ms_agent.utils import async_retry, read_history, save_history
from ms_agent.utils.constants import DEFAULT_TAG, DEFAULT_USER
from ms_agent.utils.logger import get_logger
from ms_agent.skill.catalog import SkillCatalog
from ms_agent.skill.prompt_injector import SkillPromptInjector
from ms_agent.skill.skill_tools import SkillToolSet
from omegaconf import DictConfig, OmegaConf

from ..config.config import Config, ConfigLifecycleHandler
from .base import Agent

logger = get_logger()


class LLMAgent(Agent):
    """
    An agent designed to run LLM-based tasks with support for tools, memory,
    planning, callbacks, and skill integration.

    This class provides a full lifecycle for running an LLM agent, including:
    - Prompt preparation
    - Chat history management
    - External tool calling
    - Memory retrieval and updating
    - Stream or non-stream response generation
    - Callback hooks at various stages of execution
    - Skill system: skill discovery (skills_list), viewing (skill_view),
      and management (skill_manage) as standard tools

    Args:
        config (DictConfig): Pre-loaded configuration object.
        tag (str): The name of this class defined by the user.
        trust_remote_code (bool): Whether to trust remote code if any.
        **kwargs: Additional keyword arguments passed to the parent Agent constructor.

    Skills Configuration (in config.skills):
        path: Path(s) to skill directories or ModelScope repo IDs.
        sources: Structured source list (type, path, repo_id, url, etc.).
        auto_discover: Auto-scan CWD/skills/ directory.
        enable_manage: Enable skill_manage tool for runtime CRUD.
        whitelist: Skill ID whitelist (null=all, []=none, [ids]=specific).
        disabled: List of disabled skill IDs.

    LLMAgent 是 ms-agent 的"主 Agent"，统一编排了五大子系统：
        1. ToolManager（工具/MCP 网关）：聚合 file_system / code / mcp 等工具；
        2. SkillCatalog + SkillToolSet（技能系统）：把 .skill 包装成 LLM 可调用的工具；
        3. Memory（长短期记忆）：DefaultMemory(mem0) + ContextCompressor 等；
        4. RAG / KnowledgeSearch：query 增强；
        5. Callback：on_task_begin / on_generate_response / after_tool_call 等钩子。

    主调用链：
        run -> run_loop -> [prepare_*] -> step（while loop）
            step: condense_memory -> LLM.generate -> parallel_tool_call -> after_tool_call

    Token 统计是类级累计（TOTAL_*），多个 LLMAgent 实例在同一进程内共享指标，
    便于在 DagWorkflow 中观察整个 pipeline 的总成本。
    """

    AGENT_NAME = 'LLMAgent'

    DEFAULT_SYSTEM = 'You are a helpful assistant.'

    DEFAULT_MAX_CHAT_ROUND = 20

    # 类级 token 统计：跨实例累计；TOKEN_LOCK 保护多 Agent 并发更新。
    TOTAL_PROMPT_TOKENS = 0
    TOTAL_COMPLETION_TOKENS = 0
    TOTAL_CACHED_TOKENS = 0
    TOTAL_CACHE_CREATION_INPUT_TOKENS = 0
    TOKEN_LOCK = asyncio.Lock()

    def __init__(
        self,
        config: DictConfig = DictConfig({}),
        tag: str = DEFAULT_TAG,
        trust_remote_code: bool = False,
        **kwargs,
    ):
        # 缺省 llm 配置时，自动合并默认 agent.yaml；保证最小可运行配置。
        if not hasattr(config, 'llm'):
            default_yaml = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), 'agent.yaml')
            llm_config = Config.from_task(default_yaml)
            config = OmegaConf.merge(llm_config, config)
        super().__init__(config, tag, trust_remote_code)
        self.callbacks: List[Callback] = []  # 生命周期钩子列表，按注册顺序触发。
        self.tool_manager: Optional[ToolManager] = None  # 工具/MCP 网关，prepare_tools 中初始化。
        self.memory_tools: List[Memory] = []  # 多个 Memory 实例（短期 + 长期）按顺序运行。
        self.rag: Optional[RAG] = None  # 传统 RAG 检索器（可选）。
        self.knowledge_search: Optional[SirchmunkSearch] = None  # 代码库知识检索（可选）。
        self.llm: Optional[LLM] = None  # 主 LLM，prepare_llm 中初始化。
        self.runtime: Optional[Runtime] = None  # 运行时状态：round、should_stop 等。
        self.max_chat_round: int = 0  # 最大对话轮次，超出后强制收尾。
        self.load_cache = kwargs.get('load_cache', False)  # 是否从磁盘恢复历史，支持崩溃续跑。
        self.config.load_cache = self.load_cache
        self.mcp_server_file = kwargs.get('mcp_server_file', None)  # MCP server 配置 JSON 文件路径。
        self.mcp_config: Dict[str, Any] = self.parse_mcp_servers(
            kwargs.get('mcp_config', {}))
        self.mcp_client = kwargs.get('mcp_client', None)  # 复用外部 MCP client，便于多 Agent 共享连接池。
        self.config_handler = self.register_config_handler()  # 业务方可自定义 config 生命周期钩子。

        # Skill system (initialized in prepare_skills)
        # 技能系统延迟到 run_loop 阶段初始化，便于先建好 tool_manager 再注册 SkillToolSet。
        self._skill_catalog = None
        self._skill_injector = None

    async def prepare_skills(self):
        """Initialize the skill system from config.skills.

        Sets up SkillCatalog, SkillPromptInjector, and registers
        SkillToolSet into ToolManager.

        Skills 系统的"装配阶段"，分四步：
        1. SkillCatalog：从 config.skills.path / sources / auto_discover 加载所有 .skill 元数据；
        2. SkillPromptInjector：构造一段紧凑的 system prompt 片段，告诉模型"有哪些 skill 可用"；
        3. SkillToolSet：把"列出/查看/管理 skill"封装成 LLM 可调用的工具（skills_list / skill_view / skill_manage）；
        4. 手动索引：把 SkillToolSet 的工具登记到 ToolManager._tool_index，避免全量 reindex 引发重复。

        延迟注册策略保证 ToolManager 已经 connect 完毕，否则 skill 工具无法立刻 dispatch。
        """
        if not hasattr(self.config, 'skills') or not self.config.skills:
            return

        skills_config = self.config.skills
        # 加载技能元数据，构成 (skill_id → SkillSpec) 的中央索引。
        self._skill_catalog = SkillCatalog(config=skills_config)
        self._skill_catalog.load_from_config(skills_config)

        # SkillPromptInjector：把 catalog 转成 prompt 段，create_messages 阶段拼到 system 末尾。
        self._skill_injector = SkillPromptInjector(self._skill_catalog)

        enable_manage = getattr(skills_config, 'enable_manage', False)
        skill_toolset = SkillToolSet(
            self.config, self._skill_catalog,
            enable_manage=enable_manage)
        await skill_toolset.connect()
        self.tool_manager.register_tool(skill_toolset)

        # Index the newly added tool into the live tool registry.
        # We cannot call reindex_tool() because it would duplicate
        # already-indexed tools; instead we index just this one.
        # 增量索引：避免 reindex_tool 重复处理已有工具，节省启动时间。
        tools = await skill_toolset.get_tools()
        spliter = self.tool_manager.TOOL_SPLITER
        for server_name, tool_list in tools.items():
            for tool in tool_list:
                key = f"{server_name}{spliter}{tool['tool_name']}"
                tool = copy(tool)
                tool['tool_name'] = key
                # _tool_index：(toolset, server_name, tool) 三元组，是 ToolManager 调度入口。
                self.tool_manager._tool_index[key] = (
                    skill_toolset, server_name, tool)

        self._check_skill_tool_dependencies()

    def _check_skill_tool_dependencies(self):
        """Warn if skills are enabled but essential tools are missing."""
        if (not self._skill_catalog
                or not self._skill_catalog.get_enabled_skills()):
            return

        has_tools = hasattr(self.config, 'tools') and self.config.tools
        warnings = []

        if not has_tools or not hasattr(self.config.tools, 'file_system'):
            warnings.append(
                "file_system (read_file, write_file) - needed for "
                "reading skill scripts and writing outputs")

        if not has_tools or not hasattr(self.config.tools, 'code_executor'):
            warnings.append(
                "code_executor (python, shell execution) - needed for "
                "running skill scripts")

        if warnings:
            logger.warning(
                "Skills are configured but the following recommended tools "
                "are not enabled. Skills that depend on these tools may not "
                "work correctly:\n"
                + "\n".join(f"  - {w}" for w in warnings)
                + "\nAdd them to your agent config under 'tools:' to enable."
            )

    def register_callback(self, callback: Callback):
        """
        Register a new callback to be triggered during the agent's lifecycle.

        Args:
            callback (Callback): The callback instance to add.
        """
        self.callbacks.append(callback)

    def parse_mcp_servers(self, mcp_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Parse MCP server configurations from a file or dictionary.

        Args:
            mcp_config (Dict[str, Any]): Raw MCP configuration data.

        Returns:
            Dict[str, Any]: Merged configuration including file-based overrides.


        MCP server 配置可来自两处：
        1. 通过 kwargs 传入的 mcp_config 字典（运行时动态指定）；
        2. mcp_server_file 指向的 JSON 文件（持久化配置）。
        合并策略：先读文件，再用 kwargs 字典覆盖文件值；这样 SDK 用户在代码里能临时覆写某 server。
        """
        mcp_config = mcp_config or {}
        if self.mcp_server_file is not None and os.path.isfile(
                self.mcp_server_file):
            with open(self.mcp_server_file, 'r') as f:
                config = json.load(f)
                # 文件 + 字典 合并；字典优先级更高，便于运行时覆写。
                config.update(mcp_config)
                return config
        return mcp_config

    @contextmanager
    def config_context(self):
        if self.config_handler is not None:
            self.config = self.config_handler.task_begin(self.config, self.tag)
        yield
        if self.config_handler is not None:
            self.config = self.config_handler.task_end(self.config, self.tag)

    def register_config_handler(self) -> Optional[ConfigLifecycleHandler]:
        """
        Registers a `ConfigLifecycleHandler` based on the configuration's `handler` field.

        This method dynamically imports and instantiates a subclass of `ConfigLifecycleHandler`
        defined in an external module. Requires `trust_remote_code=True` and a valid `local_dir`.

        Raises:
            AssertionError: If the handler cannot be found or loaded due to security restrictions or invalid paths.
        """
        handler_file = getattr(self.config, 'handler', None)
        if handler_file is not None:
            local_dir = self.config.local_dir
            assert self.config.trust_remote_code, (
                f'[External Code]A Config Lifecycle handler '
                f'registered in the config: {handler_file}. '
                f'\nThis is external code, if you trust this workflow, '
                f'please specify `--trust_remote_code true`')
            assert (
                local_dir is not None
            ), 'Using external py files, but local_dir cannot be found.'
            if local_dir not in sys.path:
                sys.path.insert(0, local_dir)

            handler_module = importlib.import_module(handler_file)
            module_classes = {
                name: cls
                for name, cls in inspect.getmembers(handler_module,
                                                    inspect.isclass)
            }
            handler = None
            for name, handler_cls in module_classes.items():
                if (handler_cls.__bases__[0] is ConfigLifecycleHandler
                        and handler_cls.__module__ == handler_file):
                    handler = handler_cls()
            assert (
                handler is not None
            ), f'Config Lifecycle handler class cannot be found in {handler_file}'
            return handler
        return None

    def register_callback_from_config(self):
        """
        Dynamically load and instantiate callbacks defined in the configuration.

        Raises:
            AssertionError: If untrusted external code is referenced without permission.
        """
        local_dir = self.config.local_dir if hasattr(self.config,
                                                     'local_dir') else None
        if hasattr(self.config, 'callbacks'):
            callbacks = self.config.callbacks or []
            for _callback in callbacks:
                subdir = os.path.dirname(_callback)
                assert (
                    local_dir is not None
                ), 'Using external py files, but local_dir cannot be found.'
                if subdir:
                    subdir = os.path.join(local_dir, str(subdir))
                _callback = os.path.basename(_callback)
                if _callback not in callbacks_mapping:
                    if not self.trust_remote_code:
                        raise AssertionError(
                            '[External Code Found] Your config file contains external code, '
                            'instantiate the code may be UNSAFE, if you trust the code, '
                            'please pass `trust_remote_code=True` or `--trust_remote_code true`'
                        )
                    if local_dir not in sys.path:
                        sys.path.insert(0, local_dir)
                    if subdir and subdir not in sys.path:
                        sys.path.insert(0, subdir)
                    if _callback.endswith('.py'):
                        _callback = _callback[:-3]
                    callback_file = importlib.import_module(_callback)
                    module_classes = {
                        name: cls
                        for name, cls in inspect.getmembers(
                            callback_file, inspect.isclass)
                    }
                    for name, cls in module_classes.items():
                        # Find cls which base class is `Callback`
                        if issubclass(
                                cls, Callback) and cls.__module__ == _callback:
                            self.callbacks.append(cls(self.config))  # noqa
                else:
                    self.callbacks.append(callbacks_mapping[_callback](
                        self.config))

    async def on_task_begin(self, messages: List[Message]):
        self.log_output(f'Agent {self.tag} task beginning.')
        await self.loop_callback('on_task_begin', messages)

    async def on_task_end(self, messages: List[Message]):
        self.log_output(f'Agent {self.tag} task finished.')
        await self.loop_callback('on_task_end', messages)

    async def on_generate_response(self, messages: List[Message]):
        await self.loop_callback('on_generate_response', messages)

    async def on_tool_call(self, messages: List[Message]):
        await self.loop_callback('on_tool_call', messages)

    async def after_tool_call(self, messages: List[Message]):
        if messages[-1].role == 'assistant' and not messages[-1].tool_calls:
            self.runtime.should_stop = True
        await self.loop_callback('after_tool_call', messages)

    async def loop_callback(self, point, messages: List[Message]):
        """
        Trigger a specific callback hook across all registered callbacks.

        Args:
            point (str): Name of the callback method to call.
            messages (List[Message]): Current message history.
        """
        for callback in self.callbacks:
            await getattr(callback, point)(self.runtime, messages)

    async def parallel_tool_call(self,
                                 messages: List[Message]) -> List[Message]:
        """
        Execute multiple tool calls in parallel and append results to the message list.

        Args:
            messages (List[Message]): Current conversation history.

        Returns:
            List[Message]: Updated message list including tool responses.


        当 LLM 一次性产生多个 tool_calls 时（典型如同时读多个文件），通过 ToolManager 并发执行。
        关键步骤：
        1. parallel_call_tool 利用 asyncio.gather 并发派发；
        2. 把每个工具结果包装成 role='tool' 的 Message，与原 tool_call_id 配对；
        3. 缺失 id 时补一个 8 位 uuid，保证 OpenAI/Anthropic 协议要求的 id 一致性。
        """
        # ToolManager 内部使用 asyncio.gather 并发调用所有 tool；返回顺序与输入对齐。
        tool_call_result = await self.tool_manager.parallel_call_tool(
            messages[-1].tool_calls)
        assert len(tool_call_result) == len(messages[-1].tool_calls)
        for tool_call_result, tool_call_query in zip(tool_call_result,
                                                     messages[-1].tool_calls):
            # ToolResult.from_raw 把任意返回值（str/dict/object）规范化为 (text, resources) 双字段。
            tool_call_result_format = ToolResult.from_raw(tool_call_result)
            _new_message = Message(
                role='tool',
                content=tool_call_result_format.text,
                tool_call_id=tool_call_query['id'],
                name=tool_call_query['tool_name'],
                resources=tool_call_result_format.resources,
            )

            if _new_message.tool_call_id is None:
                # If tool call id is None, add a random one
                # 部分本地工具不带 id；补一个 8 位 uuid 以满足"tool 回复必须引用 tool_call.id"的协议要求。
                _new_message.tool_call_id = str(uuid.uuid4())[:8]
                tool_call_query['id'] = _new_message.tool_call_id
            messages.append(_new_message)
            self.log_output(_new_message.content)
        return messages

    async def prepare_tools(self):
        """Initialize and connect the tool manager.


        构造 ToolManager 并 connect。connect 会：
        - 加载 config.tools 中声明的本地工具（file_system / code_executor / search 等）；
        - 启动所有 mcp_config 中的 MCP server（stdio/sse 子进程）；
        - 把所有工具汇总到 _tool_index，供后续 LLM 调用。
        """
        self.tool_manager = ToolManager(
            self.config,
            self.mcp_config,
            self.mcp_client,
            trust_remote_code=self.trust_remote_code,
        )
        await self.tool_manager.connect()

    async def cleanup_tools(self):
        """Cleanup resources used by the tool manager."""
        await self.tool_manager.cleanup()

    @property
    def stream(self):
        generation_config = getattr(self.config, 'generation_config',
                                    DictConfig({}))
        return getattr(generation_config, 'stream', False)

    @property
    def show_reasoning(self) -> bool:
        """Whether to print model reasoning/thinking content in stream mode.

        Notes:
            - This only affects local console output.
            - Reasoning is carried by `Message.reasoning_content` (if the backend provides it).
        """
        generation_config = getattr(self.config, 'generation_config',
                                    DictConfig({}))
        return bool(getattr(generation_config, 'show_reasoning', False))

    @property
    def reasoning_output(self) -> str:
        """Where to print reasoning content when `show_reasoning=True`.

        Supported values:
            - "stderr" (default): keep stdout clean for assistant final text
            - "stdout": interleave reasoning with assistant output on stdout
        """
        generation_config = getattr(self.config, 'generation_config',
                                    DictConfig({}))
        return str(getattr(generation_config, 'reasoning_output', 'stdout'))

    def _write_reasoning(self, text: str):
        if not text:
            return
        if self.reasoning_output.lower() == 'stdout':
            sys.stdout.write(text)
            sys.stdout.flush()
        else:
            # default: stderr
            sys.stderr.write(text)
            sys.stderr.flush()

    @property
    def system(self):
        return getattr(
            getattr(self.config, 'prompt', DictConfig({})), 'system', None)

    @property
    def query(self):
        query = getattr(
            getattr(self.config, 'prompt', DictConfig({})), 'query', None)
        if not query:
            query = input('>>>')
        return query

    async def create_messages(
            self, messages: Union[List[Message], str]) -> List[Message]:
        """
        Convert input into a standardized list of messages.

        Args:
            messages (Union[List[Message], str]): Input prompt or existing message history.

        Returns:
            List[Message]: Standardized message history including system and user prompts.


        把任意输入归一为标准 [system, user, ...] 结构：
        1. list 输入：尊重已有 system，仅在配置 system 与现有不一致时覆盖；
        2. str 输入：构造默认 [system, user] 二元组；
        3. Skill prompt 注入：把 SkillPromptInjector 生成的 skill 索引片段拼到 system 末尾，
           让 LLM 在每轮都能看到可用 skill 列表。
        """
        if isinstance(messages, list):
            system = self.system
            if (system is not None and messages[0].role == 'system'
                    and system != messages[0].content):
                # Replace the existing system
                # 配置中存在 system 且与历史不同：以配置为准，让用户能在 yaml 中统一管理 system prompt。
                messages[0].content = system
        else:
            assert isinstance(
                messages, str
            ), f'inputs can be either a list or a string, but current is {type(messages)}'
            messages = [
                Message(
                    role='system',
                    content=self.system or LLMAgent.DEFAULT_SYSTEM),
                Message(role='user', content=messages or self.query),
            ]

        # Inject skill prompt section into system message
        # 关键集成点：把 skill 列表拼到 system，让模型在每轮规划时都能感知技能。
        if self._skill_injector:
            skill_section = self._skill_injector.build_skill_prompt_section()
            if skill_section:
                messages[0].content += "\n\n" + skill_section

        return messages

    async def do_rag(self, messages: List[Message]):
        """Process RAG or knowledge search to enrich the user query with context.

        This method handles both traditional RAG and sirchmunk-based knowledge search.
        For knowledge search, it also populates searching_detail and search_result
        fields in the message for frontend display and next-turn LLM context.

        Args:
            messages (List[Message]): The message list to process.

        把"用户问题"用 RAG/知识检索增强为"问题 + 相关上下文"。
        两路并行支持：
        1. self.rag（传统 RAG）：直接把 query 送入 RAG，得到加工后的 content 替换原 user.content；
        2. self.knowledge_search（代码库检索）：检索结果与 query 拼接成"context + question"格式，
           同时把 searching_detail / search_result 写入消息字段，便于前端展示检索过程。
        """
        user_message = messages[1] if len(messages) > 1 else None
        if user_message is None or user_message.role != 'user':
            return

        query = user_message.content

        # Handle traditional RAG
        # 传统 RAG 直接替换 user.content：内部已生成"含证据的回答候选"。
        if self.rag is not None:
            user_message.content = await self.rag.query(query)
        # Handle sirchmunk knowledge search
        if self.knowledge_search is not None:
            # Perform search and get results
            search_result = await self.knowledge_search.query(query)
            search_details = self.knowledge_search.get_search_details()

            # Store search details in the message for frontend display
            # 把检索过程暴露到消息字段，供 UI 展示"已检索这些代码片段"，提升透明度。
            user_message.searching_detail = search_details
            user_message.search_result = search_result

            # Build enriched context from search results
            if search_result:
                # Append search context to user query
                # 拼接格式：context 在前，question 在后；让模型先看背景再答题。
                context = search_result
                user_message.content = (
                    f'Relevant context retrieved from codebase search:\n\n{context}\n\n'
                    f'User question: {query}')

    async def load_memory(self):
        """Initialize and append memory tool instances based on the configuration provided in the global config.

        Raises:
            AssertionError: If a specified memory type in the config does not exist in memory_mapping.


        遍历 config.memory 下声明的所有记忆实例（default_memory / context_compressor 等），
        通过 SharedMemoryManager 获取共享单例，按声明顺序追加到 self.memory_tools。

        声明顺序即执行顺序：
        例如先 context_compressor 再 default_memory，
        condense_memory 时会先压缩上下文，再做长期记忆检索注入。
        """
        self.config: DictConfig
        if hasattr(self.config, 'memory'):
            for mem_instance_type, _memory in self.config.memory.items():
                assert mem_instance_type in memory_mapping, (
                    f'{mem_instance_type} not in memory_mapping, '
                    f'which supports: {list(memory_mapping.keys())}')

                # 共享单例：避免每个 Agent 重新加载 mem0 / embedder。
                shared_memory = await SharedMemoryManager.get_shared_memory(
                    self.config, mem_instance_type)
                self.memory_tools.append(shared_memory)

    async def prepare_rag(self):
        """Load and initialize the RAG component from the config."""
        if hasattr(self.config, 'rag'):
            rag = self.config.rag
            if rag is not None:
                assert rag.name in rag_mapping, (
                    f'{rag.name} not in rag_mapping, '
                    f'which supports: {list(rag_mapping.keys())}')
                self.rag: RAG = rag_mapping(rag.name)(self.config)

    async def prepare_knowledge_search(self):
        """Load and initialize the knowledge search component from the config."""
        if self.knowledge_search is not None:
            # Already initialized (e.g. by caller before run_loop), skip to avoid
            # overwriting a configured instance (e.g. one with streaming callbacks set).
            return
        if hasattr(self.config, 'knowledge_search'):
            ks_config = self.config.knowledge_search
            if ks_config is not None:
                self.knowledge_search: SirchmunkSearch = SirchmunkSearch(
                    self.config)

    async def condense_memory(self, messages: List[Message]) -> List[Message]:
        """
        Update memory using the current conversation history.

        Args:
            messages (List[Message]): Current message history.

        Returns:
            List[Message]: Possibly updated message history after memory refinement.

        在每个 step 之前调用：依次让所有 Memory 实例处理消息列表。
        典型链路：
        - ContextCompressor.run：检测 token 溢出 → prune tool 输出 → 必要时 LLM 摘要；
        - DefaultMemory.run：取最后一条 user 作为 query → mem0 检索 → 注入到 system prompt。

        每个 memory_tool 的 run 都返回新的 messages，链式传递，相互不污染。
        """
        for memory_tool in self.memory_tools:
            messages = await memory_tool.run(messages)
        return messages

    def log_output(self, content: Union[str, list]):
        """
        Log formatted output with a tag prefix.

        Args:
            content (Union[str, list]): Content to log. Can be a string or a list (for multimodal content).
        """
        # Handle multimodal content (list type)
        if isinstance(content, list):
            # Extract text from multimodal content
            text_parts = []
            for item in content:
                if isinstance(item, dict):
                    if item.get('type') == 'text':
                        text_parts.append(item.get('text', ''))
                    elif item.get('type') == 'image_url':
                        img_url = item.get('image_url', {}).get('url', '')
                        text_parts.append(f'[Image: {img_url[:50]}...]')
            content = ' '.join(text_parts)

        # Ensure content is a string
        if not isinstance(content, str):
            content = str(content)

        if len(content) > 1024:
            content = content[:512] + '\n...\n' + content[-512:]
        for line in content.split('\n'):
            for _line in line.split('\\n'):
                logger.info(f'[{self.tag}] {_line}')

    def handle_new_response(self, messages: List[Message],
                            response_message: Message):
        """把新生成的 response 归并到 messages，并补全工具调用占位 content。

        三件事：
        1. 打印 tool_call 调试信息：把 arguments 反序列化为 JSON 便于阅读；
        2. 防止重复 append：流式模式下 response_message 已与 messages[-1] 同一对象，跳过；
        3. 兜底 content：assistant 仅 tool_calls 没文本时补 'Let me do a tool calling.'，
           因为某些 LLM SDK / UI 要求 assistant 消息必须有非空 content。
        """
        assert response_message is not None, 'No response message generated from LLM.'
        if response_message.tool_calls:
            self.log_output('[tool_calling]:')
            for tool_call in response_message.tool_calls:
                tool_call = deepcopy(tool_call)
                if isinstance(tool_call['arguments'], str):
                    try:
                        # arguments 经 LLM 输出常为 JSON 字符串，反序列化使日志可读。
                        tool_call['arguments'] = json.loads(
                            tool_call['arguments'])
                    except json.decoder.JSONDecodeError:
                        pass
                self.log_output(
                    json.dumps(tool_call, ensure_ascii=False, indent=4))

        if messages[-1] is not response_message:
            # 非流式或首次：response 未追加，则 append。
            messages.append(response_message)

        if (messages[-1].role == 'assistant' and not messages[-1].content
                and response_message.tool_calls):
            # 占位文本：保证 OpenAI 协议下 assistant 消息有非空 content。
            messages[-1].content = 'Let me do a tool calling.'

    @async_retry(max_attempts=Agent.retry_count, delay=1.0)
    async def step(
        self, messages: List[Message]
    ) -> AsyncGenerator[List[Message], Any]:  # type: ignore
        """
        Execute a single step in the agent's interaction loop.

        This method performs the following operations in sequence:
        1. Deep copies the current message history to avoid mutation issues.
        2. Refines memory based on the current conversation state.
        3. Triggers pre-response callbacks.
        5. Generates a response from the LLM using available tools.
        6. Optionally streams the response output to stdout.
        7. Triggers post-response callbacks.
        8. Handles parallel tool calls if needed.
        9. Triggers post-tool-call callbacks.
        10. Returns the updated message history.

        The step may be retried up to two times on failure due to the `@async_retry` decorator.

        Args:
            messages (List[Message]): Current message history.

        Returns:
            List[Message]: Updated message history after this step.


        step 是 Agent 循环的"单步执行"，包含完整 ReAct 半轮：
            condense_memory  → LLM.generate（含 tools）→ parallel_tool_call → callback hooks

        关键设计：
        1. deepcopy(messages)：避免 step 内部对消息序列的中间修改影响外部视图；
        2. load_cache 短路：从磁盘恢复时若末条已是 assistant，跳过本步生成，直接进入 tool_call；
        3. stream 模式：逐 chunk 输出文本与 reasoning_content，并实时 yield messages 让上层 UI 增量渲染；
           - 累积式 chunk：每个 chunk.content 为完整累积文本，故用 [len(_content):] 增量切片；
           - reasoning chunk 走独立 stderr/stdout 通道，与最终 assistant 文本解耦；
        4. handle_new_response：把生成的消息归并到 messages，必要时补占位 content；
        5. tool 调用：当响应含 tool_calls 时调用 parallel_tool_call 获取结果；
        6. token 累计：在 TOKEN_LOCK 保护下更新 4 个全局指标，便于在 Dag/MultiAgent 场景做总成本统计。

        @async_retry 包装：单步失败可重试两次（默认），覆盖瞬时网络/限流问题。
        """
        messages = deepcopy(messages)
        if (not self.load_cache) or messages[-1].role != 'assistant':
            # 1. 记忆压缩 + 注入：让模型在小上下文中也能看到长期记忆。
            messages = await self.condense_memory(messages)
            # 2. 触发 on_generate_response 回调，业务方可在此修改 messages 或注入额外指令。
            await self.on_generate_response(messages)
            # 3. 拉取最新工具列表：MCP server 可能在运行时增删工具。
            tools = await self.tool_manager.get_tools()

            if self.stream:
                self.log_output('[assistant]:')
                _content = ''
                _reasoning = ''
                is_first = True
                _response_message = None
                _printed_reasoning_header = False
                for _response_message in self.llm.generate(
                        messages, tools=tools):
                    if is_first:
                        # 首个 chunk 时先把占位消息追加进 messages，后续每 chunk 替换最后一条。
                        messages.append(_response_message)
                        is_first = False

                    # Optional: stream model "thinking/reasoning" if available.
                    # 思考链流式输出：与最终 content 分离，便于前端显示"思考中..."折叠区。
                    if self.show_reasoning:
                        reasoning_text = (
                            getattr(_response_message, 'reasoning_content', '')
                            or '')
                        # Some providers may reset / shorten content across chunks.
                        # 部分 provider chunk 间内容会被 reset，通过长度比较防御性回退。
                        if len(reasoning_text) < len(_reasoning):
                            _reasoning = ''
                        new_reasoning = reasoning_text[len(_reasoning):]
                        if new_reasoning:
                            if not _printed_reasoning_header:
                                self._write_reasoning('[thinking]:\n')
                                _printed_reasoning_header = True
                            self._write_reasoning(new_reasoning)
                            _reasoning = reasoning_text

                    # 增量 diff：chunk 携带完整累积文本，输出 [len(_content):] 即新增部分。
                    new_content = _response_message.content[len(_content):]
                    sys.stdout.write(new_content)
                    sys.stdout.flush()
                    _content = _response_message.content
                    messages[-1] = _response_message
                    yield messages
                if self.show_reasoning and _printed_reasoning_header:
                    self._write_reasoning('\n')
                sys.stdout.write('\n')
            else:
                # 非流式：单次完整生成；适合后台任务或对延迟不敏感的场景。
                _response_message = self.llm.generate(messages, tools=tools)
                if self.show_reasoning:
                    reasoning_text = (
                        getattr(_response_message, 'reasoning_content', '')
                        or '')
                    if reasoning_text:
                        self._write_reasoning('[thinking]:\n')
                        self._write_reasoning(reasoning_text)
                        self._write_reasoning('\n')
                if _response_message.content:
                    self.log_output('[assistant]:')
                    self.log_output(_response_message.content)

            # Response generated
            # 把生成结果写回 messages 末尾，并在 tool_calls 存在但 content 为空时补占位。
            self.handle_new_response(messages, _response_message)
            await self.on_tool_call(messages)
        else:
            # Set load_cache to `false` to avoid affect later operations
            # 从历史快照恢复：本步 LLM 调用直接跳过，仅复用末条 assistant。
            self.load_cache = False
            # Meaning the latest message is `assistant`, this prevents a different response if there are sub-tasks.
            _response_message = messages[-1]
        # 立即落盘：每步结束都保存历史，崩溃时可从最近一步恢复。
        self.save_history(messages)

        if _response_message.tool_calls:
            # 并发执行所有 tool_calls，把返回值作为 role='tool' 消息追加。
            messages = await self.parallel_tool_call(messages)

        # after_tool_call 中会判断"无 tool_calls"作为终止条件。
        await self.after_tool_call(messages)

        # usage
        # 4 个 token 指标：prompt / completion / cached / cache_creation；
        # cached_tokens 反映 prompt cache 命中量，是 Anthropic prompt caching 的核心指标。
        prompt_tokens = _response_message.prompt_tokens
        completion_tokens = _response_message.completion_tokens
        cached_tokens = getattr(_response_message, 'cached_tokens', 0) or 0
        cache_creation_input_tokens = (
            getattr(_response_message, 'cache_creation_input_tokens', 0) or 0)

        async with LLMAgent.TOKEN_LOCK:
            # 全局累加：跨 Agent 共享 token 账本，TOKEN_LOCK 保证并发安全。
            LLMAgent.TOTAL_PROMPT_TOKENS += prompt_tokens
            LLMAgent.TOTAL_COMPLETION_TOKENS += completion_tokens
            LLMAgent.TOTAL_CACHED_TOKENS += cached_tokens
            LLMAgent.TOTAL_CACHE_CREATION_INPUT_TOKENS += cache_creation_input_tokens

        # tokens in the current step
        self.log_output(
            f'[usage] prompt_tokens: {prompt_tokens}, completion_tokens: {completion_tokens}'
        )
        if cached_tokens or cache_creation_input_tokens:
            self.log_output(
                f'[usage_cache] cache_hit: {cached_tokens}, cache_created: {cache_creation_input_tokens}'
            )
        # total tokens for the process so far
        self.log_output(
            f'[usage_total] total_prompt_tokens: {LLMAgent.TOTAL_PROMPT_TOKENS}, '
            f'total_completion_tokens: {LLMAgent.TOTAL_COMPLETION_TOKENS}')
        if LLMAgent.TOTAL_CACHED_TOKENS or LLMAgent.TOTAL_CACHE_CREATION_INPUT_TOKENS:
            self.log_output(
                f'[usage_cache_total] total_cache_hit: {LLMAgent.TOTAL_CACHED_TOKENS}, '
                f'total_cache_created: {LLMAgent.TOTAL_CACHE_CREATION_INPUT_TOKENS}'
            )

        yield messages

    def prepare_llm(self):
        """Initialize the LLM model from the configuration."""
        self.llm: LLM = LLM.from_config(self.config)

    def prepare_runtime(self):
        """Initialize the runtime context."""
        self.runtime: Runtime = Runtime(llm=self.llm)

    def read_history(self, messages: List[Message],
                     **kwargs) -> Tuple[DictConfig, Runtime, List[Message]]:
        """
        Load previous chat history from disk if available.

        Args:
            messages (List[Message]): Input message or history to resume from.

        Returns:
            Tuple[DictConfig, Runtime, List[Message]]: Updated config, runtime, and message history.
        """
        if isinstance(messages, str):
            query = messages
        else:
            query = messages[1].content
        if not query or not self.load_cache:
            return self.config, self.runtime, messages

        config, _messages = read_history(self.output_dir, self.tag)
        if config is not None and _messages is not None:
            if hasattr(config, 'runtime'):
                runtime = Runtime(llm=self.llm)
                runtime.from_dict(config.runtime)
                delattr(config, 'runtime')
            else:
                runtime = self.runtime
            if _messages[-1].role == 'tool':
                # Ignore and redo the last tool response
                # This is because it's the last calling, the unhandled error may be started from here
                _messages = _messages[:-1]
            return config, runtime, _messages
        else:
            return self.config, self.runtime, messages

    def get_user_id(self, default_user_id=DEFAULT_USER) -> Optional[str]:
        user_id = default_user_id
        if hasattr(self.config, 'memory') and self.config.memory:
            for memory_config in self.config.memory:
                if hasattr(memory_config, 'user_id') and memory_config.user_id:
                    user_id = memory_config.user_id
                    break
        return user_id

    def _get_step_memory_info(self, memory_config: DictConfig):
        user_id, agent_id, run_id, memory_type = get_memory_meta_safe(
            memory_config, 'add_after_step')
        if all(value is None
               for value in [user_id, agent_id, run_id, memory_type]):
            return None, None, None, None
        user_id = user_id or getattr(memory_config, 'user_id', None)
        return user_id, agent_id, run_id, memory_type

    def _get_run_memory_info(self, memory_config: DictConfig):
        user_id, agent_id, run_id, memory_type = get_memory_meta_safe(
            memory_config,
            'add_after_task',
            default_user_id=getattr(memory_config, 'user_id', None),
        )
        if all(value is None
               for value in [user_id, agent_id, run_id, memory_type]):
            return None, None, None, None
        user_id = user_id or getattr(memory_config, 'user_id', None)
        agent_id = agent_id or self.tag
        memory_type = memory_type or None
        return user_id, agent_id, run_id, memory_type

    async def add_memory(self, messages: List[Message], add_type, **kwargs):
        if hasattr(self.config, 'memory') and self.config.memory:
            tools_num = len(self.memory_tools) if self.memory_tools else 0

            for idx, (mem_instance_type,
                      memory_config) in enumerate(self.config.memory.items()):
                if add_type == 'add_after_task':
                    user_id, agent_id, run_id, memory_type = self._get_run_memory_info(
                        memory_config)
                else:
                    user_id, agent_id, run_id, memory_type = self._get_step_memory_info(
                        memory_config)

                if idx < tools_num:
                    if any(v is not None
                           for v in [user_id, agent_id, run_id, memory_type]):
                        await self.memory_tools[idx].add(
                            messages,
                            user_id=user_id,
                            agent_id=agent_id,
                            run_id=run_id,
                            memory_type=memory_type,
                        )

    def save_history(self, messages: List[Message], **kwargs):
        """
        Save current chat history to disk for future resuming.

        Args:
            messages (List[Message]): Current message history to save.
        """
        query = None
        if len(messages) > 1 and messages[1].role == 'user':
            query = messages[1].content
        elif messages:
            query = messages[0].content
        if not query:
            return

        if not getattr(self.config, 'save_history', True):
            return

        config: DictConfig = deepcopy(self.config)
        config.runtime = self.runtime.to_dict()
        save_history(
            self.output_dir, task=self.tag, config=config, messages=messages)

    async def run_loop(self, messages: Union[List[Message], str],
                       **kwargs) -> AsyncGenerator[Any, Any]:
        """Run the agent loop (LLM generation + tool calling).

        Skills, when configured, are exposed as standard tools
        (skills_list, skill_view, skill_manage) and injected into
        the system prompt—no special routing needed.

        Args:
            messages: Input prompt string or list of Message objects.


        run_loop 是 LLMAgent 的"主循环"，调用顺序：
            prepare_*（装配阶段）
                ↓
            read_history（崩溃恢复）
                ↓
            create_messages + do_rag（首轮才执行）
                ↓
            while not should_stop:
                step → add_memory(after_step) → save_history
            after_loop:
                on_task_end → cleanup_tools → 后台 add_memory(after_task)

        关键设计：
        1. 通过 `should_stop` + `max_chat_round` 双重终止：
           - should_stop：assistant 生成无 tool_calls 时由 after_tool_call 设为 True；
           - max_chat_round：避免无限循环，超出时强制收尾并追加截断说明。
        2. 异步生成器：每个 step 内部 yield messages，外层迭代以驱动流式渲染；
        3. 后台 add_memory(after_task)：用 run_in_executor 在后台线程跑长记忆写入，
           不阻塞 run_loop 返回，让用户更快看到最终结果；
        4. 异常友好：捕获后打印 traceback + 配置中的 help 提示，再重抛交给上层。
        """
        try:
            self.max_chat_round = getattr(self.config, 'max_chat_round',
                                          LLMAgent.DEFAULT_MAX_CHAT_ROUND)
            # 装配阶段：按顺序初始化 callbacks / llm / runtime / tools / skills / memory / rag。
            self.register_callback_from_config()
            self.prepare_llm()
            self.prepare_runtime()
            await self.prepare_tools()
            await self.prepare_skills()
            await self.load_memory()
            await self.prepare_rag()
            await self.prepare_knowledge_search()
            self.runtime.tag = self.tag

            if messages is None:
                messages = self.query

            # Load history and restore state
            # 读取磁盘历史：load_cache=True 时从上次中断处续跑，否则 noop。
            self.config, self.runtime, messages = self.read_history(messages)

            if self.runtime.round == 0:
                # 首轮专属逻辑：把 str 转成标准消息序列、跑 RAG 增强 query、触发 on_task_begin。
                messages = await self.create_messages(messages)
                await self.do_rag(messages)
                await self.on_task_begin(messages)

            for message in messages:
                if message.role != 'system':
                    self.log_output('[' + message.role + ']:')
                    self.log_output(message.content)
            while not self.runtime.should_stop:
                # 主循环：每轮一个 step；step 内部可能 yield 多个流式片段。
                async for messages in self.step(messages):
                    yield messages
                self.runtime.round += 1
                # save memory and history
                # add_after_step：可选的"每步即时记忆"，用于增量沉淀关键事实。
                await self.add_memory(
                    messages, add_type='add_after_step', **kwargs)
                self.save_history(messages)

                # +1 means the next round the assistant may give a conclusion
                # 留 1 轮给模型做"结论性回答"：避免在工具调用循环中突然截断。
                if self.runtime.round >= self.max_chat_round + 1:
                    if not self.runtime.should_stop:
                        messages.append(
                            Message(
                                role='assistant',
                                content=
                                f'Task {messages[1].content} was cutted off, because '
                                f'max round({self.max_chat_round}) exceeded.',
                            ))
                    self.runtime.should_stop = True
                    yield messages

            # save memory
            await self.on_task_end(messages)
            await self.cleanup_tools()
            yield messages

            def _add_memory():
                # 后台线程做长期记忆写入：不阻塞主流程返回，提升用户感知性能。
                asyncio.run(
                    self.add_memory(
                        messages, add_type='add_after_task', **kwargs))

            loop = asyncio.get_running_loop()
            # run_in_executor(None, ...)：投递到默认 ThreadPoolExecutor；与主 event loop 解耦。
            loop.run_in_executor(None, _add_memory)
        except Exception as e:
            import traceback

            logger.warning(traceback.format_exc())
            if hasattr(self.config, 'help'):
                # 业务方可在 config 中写 help 字段，提供问题排查指引。
                logger.error(
                    f'[{self.tag}] Runtime error, please follow the instructions:\n\n {self.config.help}'
                )
            raise e

    async def run(
            self, messages: Union[List[Message], str], **kwargs
    ) -> Union[List[Message], AsyncGenerator[List[Message], Any]]:
        """Agent 对外统一入口。

        - stream=True：返回异步生成器，调用方用 `async for` 拿到每个流式片段；
        - stream=False：内部 drain 完所有片段，仅返回最终消息列表，适合脚本/批处理；
        - config_context：进入/退出时调用 ConfigLifecycleHandler，让外部代码能在任务边界做钩子（如埋点、清理）。
        """
        stream = kwargs.get('stream', False)
        with self.config_context():
            if stream:
                # 把 generation_config.stream 强制写入 config，让 LLM.generate 默认走流式接口。
                OmegaConf.update(
                    self.config, 'generation_config.stream', True, merge=True)

                async def stream_generator():
                    async for _chunk in self.run_loop(
                            messages=messages, **kwargs):
                        yield _chunk

                return stream_generator()
            else:
                # 非流式：消费所有 yield，仅保留最后一份完整消息列表。
                res = None
                async for chunk in self.run_loop(messages=messages, **kwargs):
                    res = chunk
                return res
