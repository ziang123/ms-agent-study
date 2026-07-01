# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块把 LSP（Language Server Protocol）代码诊断能力包装为可被 LLM 调用的 capability。

为什么独立成模块：
- LLM 经常生成代码，但生成完后需要静态检查（类型错误、import 缺失、语法问题）；
- 把 typescript-language-server / pyright / jdtls 这些 LSP 后端统一成两个工具：
  · check_directory：一次性扫整个目录，适合首次校验；
  · update_and_check：增量更新单文件后立刻校验，适合迭代修改。
- LSP 服务进程级常驻，避免每次校验都重启 server（启动慢且有 cold start 损耗）。

架构意义：
- 在 capability 层提供"代码质量门禁"，让 LLM 自我闭环：写代码 → 检查 → 修错 → 再检查；
- 通过 _lsp_instances 缓存实现"每个 workspace 一个 server 实例"，匹配 LSP 协议的 workspace 概念；
- 与 ms_agent.tools.code_server.lsp_code_server 解耦：本模块只做 capability 适配，不实现 LSP 通信细节。
"""
import os
from typing import Any

from ms_agent.capabilities.descriptor import CapabilityDescriptor
from ms_agent.capabilities.registry import CapabilityRegistry

# check_directory 子能力描述符：扫描目录下所有匹配文件
# 中文学习注释：
# - granularity='component'：表示是组件而非原子工具，但仍有独立 input/output schema；
# - parent='lsp_code_server'：声明父能力，便于 LLM 通过组件树组织能力；
# - estimated_duration='minutes'：目录级扫描通常较慢，提示用户预期。
CHECK_DIRECTORY_DESCRIPTOR = CapabilityDescriptor(
    name='lsp_check_directory',
    version='0.1.0',
    granularity='component',
    summary=('Run LSP diagnostics on all code files in a directory. '
             'Supports TypeScript/JavaScript, Python, and Java.'),
    description=(
        'Starts the appropriate Language Server Protocol backend '
        '(typescript-language-server, pyright, or jdtls) and runs '
        'diagnostics on every matching file in the given directory. '
        'Returns structured error/warning information. Useful for '
        'validating generated code or checking a project for issues.'),
    input_schema={
        'type': 'object',
        'properties': {
            'directory': {
                'type':
                'string',
                'description':
                'Path to the directory to check (relative to workspace or absolute)',
            },
            'language': {
                'type':
                'string',
                'enum': ['typescript', 'python', 'java'],
                'description':
                ('Programming language to check. '
                 'typescript covers .ts/.tsx/.js/.jsx/.mjs/.cjs files'),
            },
        },
        'required': ['directory', 'language'],
    },
    output_schema={
        'type': 'object',
        'properties': {
            'result': {
                'type': 'string',
                'description': 'Diagnostic summary'
            },
        },
    },
    tags=[
        'code', 'lsp', 'diagnostics', 'validation', 'typescript', 'python',
        'java'
    ],
    estimated_duration='minutes',
    parent='lsp_code_server',
    requires={'bins': []},
)

# update_and_check 子能力：增量更新单文件并诊断（更高频、更轻量）
# 中文学习注释：与 check_directory 配套，LLM 改一个文件就触发一次此调用
UPDATE_AND_CHECK_DESCRIPTOR = CapabilityDescriptor(
    name='lsp_update_and_check',
    version='0.1.0',
    granularity='tool',
    summary=(
        'Incrementally update a file and check for LSP errors. '
        'More efficient than a full directory check for single-file edits.'),
    description=(
        'Updates a file with new content and runs LSP diagnostics on it. '
        'The LSP server is reused across calls, making repeated checks on '
        'the same project very efficient.'),
    input_schema={
        'type': 'object',
        'properties': {
            'file_path': {
                'type':
                'string',
                'description':
                'Path to the file (relative to workspace or absolute)',
            },
            'content': {
                'type': 'string',
                'description': 'Updated file content to validate',
            },
            'language': {
                'type': 'string',
                'enum': ['typescript', 'python', 'java'],
                'description': 'Programming language of the file',
            },
        },
        'required': ['file_path', 'content', 'language'],
    },
    output_schema={
        'type': 'object',
        'properties': {
            'result': {
                'type': 'string',
                'description': 'Diagnostic output'
            },
        },
    },
    tags=['code', 'lsp', 'diagnostics', 'validation'],
    estimated_duration='seconds',
    parent='lsp_code_server',
)

# 父能力描述符：作为容器声明 sub_capabilities，让 LLM 可一次性看到能力族
# 中文学习注释：sub_capabilities 字段是 capability 协议的"组件树"机制，便于 LLM 浏览
LSP_SERVER_DESCRIPTOR = CapabilityDescriptor(
    name='lsp_code_server',
    version='0.1.0',
    granularity='component',
    summary=
    ('LSP-based code validation server supporting TypeScript, Python, and Java. '
     'Provides directory-wide and incremental file-level diagnostics.'),
    description=(
        'A component that wraps Language Server Protocol backends to provide '
        'code diagnostics without requiring an IDE. Sub-capabilities: '
        'lsp_check_directory (full project scan) and lsp_update_and_check '
        '(incremental single-file validation).'),
    input_schema={
        'type': 'object',
        'properties': {}
    },
    tags=['code', 'lsp', 'diagnostics', 'validation'],
    estimated_duration='minutes',
    sub_capabilities=['lsp_check_directory', 'lsp_update_and_check'],
)

# 模块级缓存：每个 workspace 一个 LSP 实例
# 中文学习注释：
# - LSP server 进程很重，启动需要解析整个项目（建索引、加载类型定义）；
# - 同一 workspace 多次调用必须复用 server，否则每次都冷启动；
# - key 用 realpath 是为了把符号链接和相对路径归一化，避免缓存命中失败。
_lsp_instances: dict[str, Any] = {}


def _get_lsp_server(workspace: str) -> Any:
    """Return an LSPCodeServer rooted at *workspace*.

    Instances are cached per workspace path so that repeated checks on
    the same project reuse the LSP server.

    中文学习注释：
    懒加载 + 缓存：第一次访问某 workspace 时启动 server，后续命中缓存。

    实现细节：
    - 用 SimpleNamespace 临时构造 config 对象（LSPCodeServer 期望 config.output_dir）；
    - 把 import 放函数内：避免模块导入期触发 LSP 库的连锁 import（启动慢且可能失败）。
    """
    # realpath 解决符号链接 / 相对路径导致的缓存失效问题
    key = os.path.realpath(workspace)
    if key in _lsp_instances:
        return _lsp_instances[key]

    from types import SimpleNamespace

    from ms_agent.tools.code_server.lsp_code_server import LSPCodeServer

    # 用 SimpleNamespace 构造极简 config：LSPCodeServer 只需 output_dir 与可选 tools 字段
    config = SimpleNamespace(output_dir=workspace, tools=SimpleNamespace())
    lsp = LSPCodeServer(config)
    _lsp_instances[key] = lsp
    return lsp


def _resolve_workspace(directory: str, fallback: str) -> str:
    """Determine the LSP workspace root for *directory*.

    If *directory* is an absolute path, it becomes its own workspace root
    so pyright's rootUri encompasses the files being checked.

    中文学习注释：
    决定用哪个目录作为 LSP workspace 根。

    设计原因：
    - LSP 协议的 workspace 概念决定 server 看到哪些文件、加载哪些 config；
    - 若用户传绝对路径，必须以该目录为 root，否则 pyright 找不到 pyproject.toml；
    - 若用户传相对路径，按 fallback（通常是 agent 的 output_dir）作为 root。
    """
    if os.path.isabs(directory):
        return directory
    return fallback


async def _handle_check_directory(args: dict[str, Any],
                                  **kwargs: Any) -> dict[str, Any]:
    """处理 check_directory 调用：扫描目录所有文件并返回诊断。

    中文学习注释：
    步骤：
    1. 计算 workspace（绝对路径就用自身、相对路径用 fallback）；
    2. 拿到/创建 LSP server 实例；
    3. 把目录路径转为相对 workspace 的相对路径（LSP 协议要求 workspace 内相对路径）；
    4. 调 lsp.call_tool 触发实际诊断。

    fallback 优先级：kwargs.workspace > 环境变量 MS_AGENT_OUTPUT_DIR > cwd。
    """
    fallback = kwargs.get('workspace') or os.environ.get(
        'MS_AGENT_OUTPUT_DIR', os.getcwd())
    directory = args['directory']
    workspace = _resolve_workspace(directory, fallback)
    lsp = _get_lsp_server(workspace)

    # LSP 协议要求路径相对于 workspace；若用户传绝对路径则做相对换算
    rel_dir = os.path.relpath(
        directory, workspace) if os.path.isabs(directory) else directory

    result = await lsp.call_tool(
        'lsp_code_server',
        tool_name='check_directory',
        tool_args={
            'directory': rel_dir,
            'language': args['language'],
        },
    )
    return {'result': result}


async def _handle_update_and_check(args: dict[str, Any],
                                   **kwargs: Any) -> dict[str, Any]:
    """处理 update_and_check 调用：把新内容写入文件并立即诊断。

    中文学习注释：
    与 check_directory 的差异：
    - 输入是单文件路径 + 新内容；
    - workspace 推断更精细：用 file_path 的父目录作为 workspace（如果是绝对路径），
      让 LSP server 能正确定位项目根。

    典型使用场景：LLM 改了一个文件，立刻想知道"这次修改有没有引入新错误"。
    """
    fallback = kwargs.get('workspace') or os.environ.get(
        'MS_AGENT_OUTPUT_DIR', os.getcwd())
    file_path = args['file_path']
    # 绝对路径文件：用其父目录作为 workspace 根；相对路径直接用 fallback
    workspace = _resolve_workspace(
        os.path.dirname(file_path),
        fallback) if os.path.isabs(file_path) else fallback
    lsp = _get_lsp_server(workspace)

    rel_path = os.path.relpath(
        file_path, workspace) if os.path.isabs(file_path) else file_path

    result = await lsp.call_tool(
        'lsp_code_server',
        tool_name='update_and_check',
        tool_args={
            'file_path': rel_path,
            'content': args['content'],
            'language': args['language'],
        },
    )
    return {'result': result}


def register_all(registry: CapabilityRegistry, config: Any = None) -> None:
    """Register LSP code server capabilities into the registry.

    中文学习注释：
    把三个 capability 一并注册：父 component + 两个子 tool。

    注意 LSP_SERVER_DESCRIPTOR 也指向 _handle_check_directory：
    这是为了兼容"直接调父能力"的调用方式（旧风格），新风格应直接调子能力。
    """
    registry.register(LSP_SERVER_DESCRIPTOR, _handle_check_directory)
    registry.register(CHECK_DIRECTORY_DESCRIPTOR, _handle_check_directory)
    registry.register(UPDATE_AND_CHECK_DESCRIPTOR, _handle_update_and_check)
