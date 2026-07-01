# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块把"调起一个独立 LLMAgent 跑子任务"的能力包装成 capability，让父 agent 可以委派任务。

为什么独立成模块：
- 复杂任务往往需要"主 agent + 子 agent"协作（主 agent 规划、子 agent 执行具体子任务）；
- 把"创建 LLMAgent → 跑 query → 收集 response → 清理"封装为 capability，主 agent 只需调用工具；
- 同时提供同步（delegate_task）和异步（submit + check + get_result + cancel）两套接口，覆盖不同场景。

架构意义：
- 在 ms-agent 中实现"agent-as-tool"模式：子 agent 是父 agent 工具表的一员；
- 通过 AsyncTaskManager 管理后台任务，支持长耗时调用而不阻塞父 agent 的对话循环；
- 关键的 stdout 重定向技巧：MCP stdio 传输用 stdout 走 JSONRPC，agent 默认会污染该通道，必须重定向到 stderr。

关键设计：
- _BASIC_TOOL_DEFAULTS：内置三种"安全的"基础工具（file_system / todo_list / web_search），子 agent 默认可用；
- _BASIC_TOOL_ALIASES：兼容旧名称（filesystem → file_system），降低用户出错率；
- _build_agent_config：动态构造 OmegaConf 配置，让 LLM 通过简单的字符串参数即可启动子 agent。
"""
import contextlib
import logging
import os
import sys
from copy import deepcopy
from typing import Any

from ms_agent.capabilities.async_task import AsyncTask, get_default_manager
from ms_agent.capabilities.descriptor import CapabilityDescriptor
from ms_agent.capabilities.registry import CapabilityRegistry

logger = logging.getLogger(__name__)

# 全局 AsyncTaskManager 单例：跨多次 submit/check/get 调用共享同一份任务表
# 中文学习注释：必须在模块加载时拿到，否则每次 submit 都新建 manager，check 永远找不到 task
_manager = get_default_manager()

# 五个能力共用的输入参数 schema：把"如何启动子 agent"的所有参数集中定义，避免重复
# 中文学习注释：
# - query：必填，子 agent 要解决的核心问题；
# - system_prompt：可覆盖 agent 默认人设；
# - tools：用逗号分隔的工具列表（字符串而非数组，是为了简化 LLM 工具调用的参数填充）；
# - max_rounds：限制子 agent 最大对话轮次，防止无限循环烧 token；
# - config_path：高级用法，从 YAML 文件加载完整配置。
_DELEGATE_INPUT_PROPERTIES: dict[str, Any] = {
    'query': {
        'type': 'string',
        'description': 'The task or question for the agent to work on',
    },
    'system_prompt': {
        'type': 'string',
        'description': 'Custom system prompt for the agent (optional)',
    },
    'tools': {
        'type':
        'string',
        'description':
        ('Comma-separated basic tool component names to enable, e.g. '
         '"web_search,file_system,todo_list". Alias "filesystem" is accepted '
         'for backward compatibility. Leave empty to use the default agent '
         'config tools.'),
    },
    'max_rounds': {
        'type': 'integer',
        'description': 'Maximum tool-use rounds (default: 20)',
        'default': 20,
    },
    'config_path': {
        'type': 'string',
        'description': 'Path to an agent YAML config file (optional)',
    },
}

# 内置基础工具的默认配置：让用户只需写工具名（如 'file_system'）即可启用
# 中文学习注释：
# - mcp:False 表示不通过 MCP 协议加载，而是用 ms-agent 内置实现；
# - file_system 限定为读/写/列文件三件套，故意不暴露删除/移动等高危操作；
# - todo_list 提供 LLM 自我组织的 todo 管理；
# - web_search 默认用 arxiv（学术搜索更稳定），用户可在 config_path 中覆盖。
_BASIC_TOOL_DEFAULTS: dict[str, dict[str, Any]] = {
    'file_system': {
        'mcp': False,
        'include': ['write_file', 'read_file', 'list_files'],
    },
    'todo_list': {
        'mcp': False,
        'include': ['todo_write', 'todo_read'],
    },
    'web_search': {
        'mcp': False,
        'engine': 'arxiv',
    },
}

# 工具名别名表：为了向后兼容旧文档/旧代码
# 中文学习注释：'filesystem' → 'file_system' 是常见拼写，用别名表统一映射，避免硬编码 if/else
_BASIC_TOOL_ALIASES: dict[str, str] = {
    'filesystem': 'file_system',
    'file_system': 'file_system',
    'todo_list': 'todo_list',
    'web_search': 'web_search',
}

# 同步委派能力：阻塞调用，子 agent 跑完才返回
# 中文学习注释：granularity='project' 表示这是项目级能力（影响多文件/多步骤），不是单纯的工具调用
DELEGATE_TASK_DESCRIPTOR = CapabilityDescriptor(
    name='delegate_task',
    version='0.1.0',
    granularity='project',
    summary=('Delegate a task to an LLM agent that can use tools. '
             'Blocks until the agent completes.'),
    description=(
        'Creates an LLMAgent with the given configuration, runs it on the '
        'provided query, and returns the final response text.  The agent '
        'can use tools (web search, filesystem, etc.) to accomplish the '
        'task.  WARNING: this call blocks and may take minutes.'),
    input_schema={
        'type': 'object',
        'properties': _DELEGATE_INPUT_PROPERTIES,
        'required': ['query'],
    },
    output_schema={
        'type': 'object',
        'properties': {
            'status': {
                'type': 'string'
            },
            'response': {
                'type': 'string'
            },
        },
    },
    tags=['agent', 'delegate', 'llm', 'sync'],
    estimated_duration='minutes',
)

# 异步四件套：submit + check + get_result + cancel
# 中文学习注释：异步模式让父 agent 提交任务后立刻拿到 task_id，可继续对话或并发提交多个任务
SUBMIT_AGENT_TASK_DESCRIPTOR = CapabilityDescriptor(
    name='submit_agent_task',
    version='0.1.0',
    granularity='project',
    summary=('Submit an agent task to run in the background. '
             'Returns a task_id immediately.'),
    description=('Starts an LLMAgent in the background and returns a task_id. '
                 'Use check_agent_task(task_id) to poll progress and '
                 'get_agent_result(task_id) to retrieve the final response.'),
    input_schema={
        'type': 'object',
        'properties': _DELEGATE_INPUT_PROPERTIES,
        'required': ['query'],
    },
    output_schema={
        'type': 'object',
        'properties': {
            'task_id': {
                'type': 'string'
            },
            'status': {
                'type': 'string'
            },
        },
    },
    tags=['agent', 'delegate', 'llm', 'async', 'submit'],
    estimated_duration='seconds',
)

CHECK_AGENT_TASK_DESCRIPTOR = CapabilityDescriptor(
    name='check_agent_task',
    version='0.1.0',
    granularity='tool',
    summary='Check progress of a background agent task.',
    description=('Polls the status of an agent task previously submitted via '
                 'submit_agent_task. Returns the current status.'),
    input_schema={
        'type': 'object',
        'properties': {
            'task_id': {
                'type': 'string',
                'description': 'The task_id returned by submit_agent_task',
            },
        },
        'required': ['task_id'],
    },
    tags=['agent', 'delegate', 'async', 'progress'],
    estimated_duration='seconds',
)

GET_AGENT_RESULT_DESCRIPTOR = CapabilityDescriptor(
    name='get_agent_result',
    version='0.1.0',
    granularity='tool',
    summary='Get the result of a completed agent task.',
    description=('Retrieves the final response from a completed agent task. '
                 'If the task is still running, returns a status message.'),
    input_schema={
        'type': 'object',
        'properties': {
            'task_id': {
                'type': 'string',
                'description': 'The task_id returned by submit_agent_task',
            },
            'max_chars': {
                'type': 'integer',
                'description': 'Maximum characters to return (default: 50000)',
                'default': 50000,
            },
        },
        'required': ['task_id'],
    },
    tags=['agent', 'delegate', 'async', 'result'],
    estimated_duration='seconds',
)

CANCEL_AGENT_TASK_DESCRIPTOR = CapabilityDescriptor(
    name='cancel_agent_task',
    version='0.1.0',
    granularity='tool',
    summary='Cancel a running agent task.',
    description='Cancels a background agent task that is still in progress.',
    input_schema={
        'type': 'object',
        'properties': {
            'task_id': {
                'type': 'string',
                'description': 'The task_id returned by submit_agent_task',
            },
        },
        'required': ['task_id'],
    },
    tags=['agent', 'delegate', 'async', 'cancel'],
    estimated_duration='seconds',
)


def _parse_tools_str(tools_str: str | None) -> list[str] | None:
    """Parse a comma-separated tools string into a list (or None).

    中文学习注释：
    把"a, b, c"这种 LLM 友好的字符串参数转成 Python list。
    用 strip() 去空格 + filter 空串，容错处理常见的"拼写不规范"。
    """
    if not tools_str:
        return None
    return [t.strip() for t in tools_str.split(',') if t.strip()]


def _build_basic_tools_config(tools_list: list[str] | None) -> dict[str, Any]:
    """Map requested basic tools to framework-compatible config entries.

    中文学习注释：
    把工具名列表转成 ms-agent 期望的 tools 配置 dict。

    关键步骤：
    1. 用 alias 表归一化工具名（filesystem → file_system）；
    2. 不识别的名字打 warning 跳过，不报错（容错优先，让子 agent 至少能跑起来）；
    3. 用 deepcopy 拷贝默认配置，避免后续修改污染共享 _BASIC_TOOL_DEFAULTS。
    """
    if not tools_list:
        return {}

    tools_cfg: dict[str, Any] = {}
    for raw_name in tools_list:
        tool_name = _BASIC_TOOL_ALIASES.get(raw_name)
        if tool_name is None:
            # 容错：未知工具名打 warning 不报错，避免一个拼写错误导致整个委派失败
            logger.warning('Ignoring unsupported delegate tool name: %s',
                           raw_name)
            continue
        if tool_name in tools_cfg:
            # 去重：用户可能写"file_system,filesystem"重复指定同一工具
            continue
        # deepcopy 关键：_BASIC_TOOL_DEFAULTS 是模块级共享 dict，必须拷贝避免污染
        tools_cfg[tool_name] = deepcopy(_BASIC_TOOL_DEFAULTS[tool_name])
    return tools_cfg


def _build_agent_config(
    config_path: str | None = None,
    system_prompt: str | None = None,
    tools_list: list[str] | None = None,
    max_rounds: int = 20,
) -> Any:
    """Construct an OmegaConf DictConfig for :class:`LLMAgent`.

    When running as a delegate inside the MCP server, interactive callbacks
    (like ``input_callback``) are removed because stdin/stdout belong to
    the JSONRPC transport and must not be used for human I/O.

    中文学习注释：
    把零散的字符串参数转成 OmegaConf 配置树，喂给 LLMAgent 构造器。

    关键步骤：
    1. 加载 config_path（如果有）作为基底，否则空配置；
    2. system_prompt 覆盖默认 prompt；
    3. max_chat_round 限制最大对话轮次；
    4. 移除 input_callback（关键！）：MCP stdio 模式下 stdin 走 JSONRPC，不能让 agent 等人类输入；
    5. save_history=False 关闭历史保存（子 agent 是临时的，无需持久化）；
    6. 合并 tools 配置：用户显式声明的优先，否则用 _BASIC_TOOL_DEFAULTS。

    callbacks 处理的微妙之处：
    - LLMAgent.__init__ 会把默认 agent.yaml（含 input_callback）merge 进来；
    - 我们必须用 merge=False 强制覆盖，让我们的列表赢；
    - 如果用 merge=True，input_callback 会被合并回来，造成子 agent 卡在等输入。
    """
    from omegaconf import DictConfig, OmegaConf

    from ms_agent.config.config import Config

    # 优先用显式配置文件，否则空配置（后续会 merge 默认 agent.yaml）
    if config_path and os.path.isfile(config_path):
        config = Config.from_task(config_path)
    else:
        config = DictConfig({})

    if system_prompt:
        # merge=True：浅合并，保留 prompt 下其他字段
        OmegaConf.update(config, 'prompt.system', system_prompt, merge=True)

    OmegaConf.update(config, 'max_chat_round', max_rounds, merge=True)

    # Remove interactive callbacks that read from stdin (the JSONRPC channel).
    # Must always set this key because LLMAgent.__init__ merges the default
    # agent.yaml (which contains ``callbacks: [input_callback]``) AFTER we
    # return.  OmegaConf.merge(default, ours) lets our value win.
    # 中文学习注释：必须显式设置 callbacks 字段，否则后续 merge 会把 input_callback 加回来
    safe_cbs: list[str] = []
    if hasattr(config, 'callbacks') and config.callbacks:
        # 过滤掉所有 input_callback 类回调；未来扩展时在元组里加更多名字
        safe_cbs = [
            c for c in config.callbacks if c not in ('input_callback', )
        ]
    # merge=False 强制覆盖：必须用我们的安全列表，不让默认值合并回来
    OmegaConf.update(config, 'callbacks', safe_cbs, merge=False)

    # 子 agent 是临时的，不需要持久化历史（避免污染主 agent 的存档）
    OmegaConf.update(config, 'save_history', False, merge=True)

    if tools_list:
        tools_cfg = _build_basic_tools_config(tools_list)
        existing_tools = getattr(config, 'tools', DictConfig({}))
        for tool_name, tool_cfg in tools_cfg.items():
            # Preserve explicit config_path tool settings when already present.
            # 中文学习注释：config_path 中显式声明的工具优先，避免覆盖用户精心定制的设置
            if hasattr(existing_tools, tool_name):
                continue
            OmegaConf.update(
                config, f'tools.{tool_name}', tool_cfg, merge=True)

    return config


@contextlib.contextmanager
def _redirect_stdout():
    """Redirect stdout to stderr while running an in-process LLMAgent.

    MCP stdio transport uses stdout for JSONRPC messages.  LLMAgent.step()
    writes streaming content and reasoning to sys.stdout, which would
    corrupt the protocol.  Redirecting to stderr keeps the channel clean
    while still allowing the output to appear in server logs.

    中文学习注释：
    极其重要的兼容性技巧：MCP stdio 模式下 stdout 是 JSONRPC 通道，任何打印都会破坏协议。

    LLMAgent 内部会用 print() 显示流式输出（reasoning + content），
    在 MCP 模式下必须重定向到 stderr 才不会污染 stdout 的 JSON 流。

    用 contextmanager + try/finally 保证：
    - with 块退出后必复原 sys.stdout，避免污染后续代码；
    - 即使 agent 抛异常也能正确还原（finally 保证执行）。
    """
    old_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        yield
    finally:
        # 必须恢复，否则后续的 print 全都跑到 stderr 去了
        sys.stdout = old_stdout


async def _run_agent(
    query: str,
    system_prompt: str | None = None,
    tools_list: list[str] | None = None,
    max_rounds: int = 20,
    config_path: str | None = None,
) -> str:
    """Create, run, and clean up an LLMAgent.  Returns the response text.

    中文学习注释：
    完整的 agent 生命周期管理：构造 → 运行 → 清理。

    关键设计：
    1. import LLMAgent 放函数内：避免模块导入期触发庞大的 agent 依赖链（启动慢且潜在循环依赖）；
    2. 用 _redirect_stdout 包裹 agent.run：保护 MCP 协议通道；
    3. 提取 assistant 消息：result 是 List[Message]，只取助手回复拼接（用户消息和系统消息无需返回）；
    4. finally 中清理 tool_manager：避免子 agent 持有的资源（HTTP client、子进程等）泄漏。

    返回值类型：
    - 列表 List[Message] → 拼接 assistant content；
    - 其他 → str() 兜底，确保返回字符串供调用方使用。
    """
    from ms_agent.agent.llm_agent import LLMAgent

    config = _build_agent_config(config_path, system_prompt, tools_list,
                                 max_rounds)
    agent = LLMAgent(config=config, tag='delegate')

    try:
        # 用 _redirect_stdout 保护 MCP stdio 通道
        with _redirect_stdout():
            result = await agent.run(query)

        # result is List[Message] -- extract assistant replies
        # 中文学习注释：典型的 LLMAgent 返回值是消息列表，只取助手回复
        if isinstance(result, list):
            parts = []
            for m in result:
                if m.role == 'assistant' and m.content:
                    parts.append(m.content)
            return '\n'.join(parts) if parts else ''
        # 兜底：未来 LLMAgent 可能返回其他类型，str() 转换避免 TypeError
        return str(result)
    finally:
        # 清理是关键：tool_manager 可能持有 MCP 子进程、HTTP session 等资源
        try:
            if agent.tool_manager:
                with _redirect_stdout():
                    await agent.cleanup_tools()
        except Exception:
            # 清理失败不应阻断返回，仅 debug 日志记录便于排查资源泄漏
            logger.debug('Error during agent tool cleanup', exc_info=True)


async def _handle_delegate_task(args: dict[str, Any],
                                **kwargs: Any) -> dict[str, Any]:
    """Synchronous agent delegation -- blocks until the agent finishes.

    中文学习注释：
    同步委派：主 agent 调用此工具会阻塞，直到子 agent 跑完返回结果。

    适用场景：
    - 子任务必须完成后才能继续（如生成报告、查证关键事实）；
    - 子任务预期较快（< 30 秒）。

    长任务请用 submit_agent_task + check + get_result 异步流程，避免主 agent 长时间无响应。
    """
    query = (args.get('query') or '').strip()
    if not query:
        return {'error': 'query is required'}

    try:
        response = await _run_agent(
            query=query,
            system_prompt=args.get('system_prompt'),
            tools_list=_parse_tools_str(args.get('tools')),
            max_rounds=args.get('max_rounds', 20),
            config_path=args.get('config_path'),
        )
        return {'status': 'completed', 'response': response}
    except Exception as exc:
        # 异常包装为结构化结果，避免破坏 LLM 工具调用循环
        return {'status': 'failed', 'error': str(exc)}


async def _background_agent(task: AsyncTask) -> dict[str, Any]:
    """Background coroutine for async agent delegation.

    中文学习注释：
    异步委派的"实际工作协程"，由 AsyncTaskManager 在后台运行。

    通过 task.metadata 取参数：把 submit 时传入的 args 拿出来重新调用 _run_agent。
    返回 dict 而非裸 str：与 manager.get_result 的契约一致（result 字段是 dict）。
    """
    meta = task.metadata
    response = await _run_agent(
        query=meta['query'],
        system_prompt=meta.get('system_prompt'),
        tools_list=meta.get('tools_list'),
        max_rounds=meta.get('max_rounds', 20),
        config_path=meta.get('config_path'),
    )
    return {'response': response}


async def _handle_submit_agent_task(args: dict[str, Any],
                                    **kwargs: Any) -> dict[str, Any]:
    """Submit an agent task to run in the background.

    中文学习注释：
    异步模式入口：把任务提交给 manager，立刻返回 task_id 让主 agent 继续干别的。

    返回值包含友好的 message：直接告诉 LLM 下一步怎么查询，减少 LLM 推理负担。
    """
    query = (args.get('query') or '').strip()
    if not query:
        return {'error': 'query is required'}

    task = _manager.submit(
        task_type='agent_delegate',
        coroutine_fn=_background_agent,
        metadata={
            'query': query,
            'system_prompt': args.get('system_prompt'),
            'tools_list': _parse_tools_str(args.get('tools')),
            'max_rounds': args.get('max_rounds', 20),
            'config_path': args.get('config_path'),
        },
    )
    return {
        'task_id':
        task.task_id,
        'status':
        'running',
        'message':
        (f'Agent task {task.task_id} started. '
         f'Use check_agent_task(task_id="{task.task_id}") to poll status.'),
    }


async def _handle_check_agent_task(args: dict[str, Any],
                                   **kwargs: Any) -> dict[str, Any]:
    """Check progress of a background agent task.

    中文学习注释：薄封装：直接转发给 manager.check，无业务逻辑。
    """
    return _manager.check(args['task_id'])


async def _handle_get_agent_result(args: dict[str, Any],
                                   **kwargs: Any) -> dict[str, Any]:
    """Get the result of a completed agent task.

    中文学习注释：
    获取最终结果，特殊处理：
    - 如果完成且结果是 dict：把 response 字符串截断到 max_chars 防止爆 LLM context；
    - 截断时附加 '... [truncated]' 标记，让 LLM 知道结果不完整可以再查；
    - 把原始 result 字段删除，用扁平的 response 字段替换，简化 LLM 解析。

    截断设计的好处：
    - 主 agent 看到的不是几十万字的报告，而是 5 万字的摘要；
    - 完整结果仍在 manager 中，需要时可以分段取（未来可能扩展 offset 参数）。
    """
    task_id = args['task_id']
    max_chars = args.get('max_chars', 50000)
    result = _manager.get_result(task_id)

    # Truncate response if needed
    # 中文学习注释：仅对 completed 状态做截断；running/failed 直接返回原状态
    if result.get('status') == 'completed' and isinstance(
            result.get('result'), dict):
        response = result['result'].get('response', '')
        truncated = len(response) > max_chars
        if truncated:
            # 显式标注截断，提示 LLM 可主动查更多
            response = response[:max_chars] + '\n\n... [truncated]'
        result['response'] = response
        result['truncated'] = truncated
        del result['result']  # replace raw result with formatted response

    return result


async def _handle_cancel_agent_task(args: dict[str, Any],
                                    **kwargs: Any) -> dict[str, Any]:
    """Cancel a running agent task.

    中文学习注释：薄封装：转发给 manager.cancel，由 manager 处理实际取消逻辑。
    """
    return await _manager.cancel(args['task_id'])


def register_all(registry: CapabilityRegistry, config: Any = None) -> None:
    """Register agent delegate capabilities into the registry.

    中文学习注释：
    把"同步 1 个 + 异步 4 个"五个能力一并注册。
    主 agent 启动时通过此函数把所有 delegate 能力挂入工具表，LLM 可按场景选择同步或异步模式。
    """
    # Sync
    registry.register(DELEGATE_TASK_DESCRIPTOR, _handle_delegate_task)
    # Async quartet
    registry.register(SUBMIT_AGENT_TASK_DESCRIPTOR, _handle_submit_agent_task)
    registry.register(CHECK_AGENT_TASK_DESCRIPTOR, _handle_check_agent_task)
    registry.register(GET_AGENT_RESULT_DESCRIPTOR, _handle_get_agent_result)
    registry.register(CANCEL_AGENT_TASK_DESCRIPTOR, _handle_cancel_agent_task)
