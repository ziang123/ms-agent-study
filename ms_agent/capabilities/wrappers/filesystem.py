# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本文件把 ms-agent 内部的"文件替换"能力封装为可被 MCP 客户端使用的 Capability。
两类操作：
1. replace_file_contents：按精确字符串替换，对并行编辑友好；
2. replace_file_lines：按行号区间替换、插入或追加。

设计意图：
- 与 FileSystemTool 内部实现共享同语义但路径独立，形成"对内 LLM 工具 + 对外 MCP 能力"的对称形态；
- 所有路径都基于 workspace 折算，避免越权写入。
"""
import os
from typing import Any

from ms_agent.capabilities.descriptor import CapabilityDescriptor
from ms_agent.capabilities.registry import CapabilityRegistry

REPLACE_CONTENTS_DESCRIPTOR = CapabilityDescriptor(
    name='replace_file_contents',
    version='0.1.0',
    granularity='tool',
    summary=('Replace exact content in a file without line numbers. '
             'Concurrent-safe: matches by content instead of line numbers, '
             'so parallel edits on the same file do not conflict.'),
    description=
    ('Performs an exact-string replacement inside a file.  The caller supplies '
     'the verbatim `source` text to find and the `target` text to replace it with.  '
     'An `occurrence` parameter controls which match to replace (1-based) or '
     '-1 for all.  Because it relies on content matching rather than line numbers, '
     'it is safe to use from multiple agents editing the same file concurrently.'
     ),
    input_schema={
        'type': 'object',
        'properties': {
            'path': {
                'type':
                'string',
                'description':
                'Path to the file to modify (relative to workspace or absolute)',
            },
            'source': {
                'type':
                'string',
                'description':
                ('Exact content to find. Must match the file content verbatim '
                 'including whitespace, punctuation, and line breaks.'),
            },
            'target': {
                'type': 'string',
                'description': 'New content to replace the source with',
            },
            'occurrence': {
                'type':
                'integer',
                'description':
                ('Which occurrence to replace (1-based). '
                 'Use -1 to replace all occurrences. Default: 1'),
                'default':
                1,
            },
        },
        'required': ['path', 'source', 'target'],
    },
    output_schema={
        'type': 'object',
        'properties': {
            'result': {
                'type': 'string'
            },
        },
    },
    tags=['filesystem', 'edit', 'replace', 'diff', 'concurrent-safe'],
    estimated_duration='seconds',
)
# 上方描述符把"按精确文本替换"的能力暴露为 MCP 工具：
# - granularity='tool' 表示属于细粒度可单独调用；
# - tags 中的 concurrent-safe 提示并发场景下优先使用本能力而不是按行号替换。

REPLACE_LINES_DESCRIPTOR = CapabilityDescriptor(
    name='replace_file_lines',
    version='0.1.0',
    granularity='tool',
    summary=
    ('Replace, insert, or append content by line range. '
     'Supports insert-at-beginning (start_line=0) and append-at-end (start_line=-1).'
     ),
    description=(
        'Replaces a range of lines in a file with new content.  '
        'Special modes: start_line=0 inserts at the beginning, '
        'start_line=-1 appends at the end.  Line numbers are 1-based inclusive.'
    ),
    input_schema={
        'type': 'object',
        'properties': {
            'path': {
                'type': 'string',
                'description': 'Path to the file to modify',
            },
            'content': {
                'type': 'string',
                'description': 'New content to insert or replace with',
            },
            'start_line': {
                'type':
                'integer',
                'description':
                ('Start line (1-based inclusive). '
                 '0 = insert at beginning, -1 = append at end.'),
            },
            'end_line': {
                'type':
                'integer',
                'description':
                'End line (1-based inclusive). Required unless start_line is 0 or -1.',
            },
        },
        'required': ['path', 'content', 'start_line'],
    },
    output_schema={
        'type': 'object',
        'properties': {
            'result': {
                'type': 'string'
            },
        },
    },
    tags=['filesystem', 'edit', 'replace', 'lines'],
    estimated_duration='seconds',
)
# replace_file_lines：按行号修改文件，支持插入头部、追加尾部和精确区间替换。


def _resolve_path(path: str, workspace: str | None) -> str:
    """Resolve *path* against an optional workspace root.

    中文学习注释：
    路径折算策略：
    - 绝对路径直接返回；
    - 否则若 workspace 非空，拼接 workspace；
    - 否则当作工作目录的相对路径处理。
    这种策略确保 capability 在 MCP server 上下文中默认相对于 workspace。
    """
    if os.path.isabs(path):
        return path
    if workspace:
        return os.path.join(workspace, path)
    return os.path.abspath(path)


async def _handle_replace_contents(args: dict[str, Any],
                                   **kwargs: Any) -> dict[str, Any]:
    """replace_file_contents 的真实实现。

    中文学习注释：
    本函数与 FileSystemTool.replace_file_contents 同语义：
    - 全部按字符串精确匹配，不依赖行号；
    - 通过 occurrence 参数控制替换第几个匹配或全部匹配；
    - 不存在或不匹配时返回 {'error': ...} 而不是抛错，符合 capability 错误降级约定。
    """
    workspace = kwargs.get('workspace') or os.environ.get(
        'MS_AGENT_OUTPUT_DIR', '')
    path = _resolve_path(args['path'], workspace)
    source: str = args['source']
    target: str = args['target']
    occurrence: int = args.get('occurrence', 1)

    if not source:
        return {'error': '`source` must be a non-empty string'}
    if target is None:
        return {'error': '`target` is required'}
    if not os.path.isfile(path):
        return {'error': f'File not found: {path}'}

    with open(path, 'r', encoding='utf-8') as f:
        content = f.read()

    if source not in content:
        return {
            'error': f'Could not find the exact content to replace in {path}'
        }

    count = content.count(source)

    if occurrence == -1:
        # 全量替换：当用户希望批量更新所有匹配时使用。
        updated = content.replace(source, target)
        msg = f'Replaced all {count} occurrence(s)'
    elif occurrence < 1:
        return {'error': f'occurrence must be >= 1 or -1, got {occurrence}'}
    elif occurrence > count:
        return {'error': f'occurrence {occurrence} exceeds total ({count})'}
    else:
        # 精确替换第 occurrence 个匹配：split 后只在指定位置拼上 target。
        parts = content.split(source, occurrence)
        updated = source.join(parts[:occurrence]) + target + source.join(
            parts[occurrence:])
        msg = f'Replaced occurrence {occurrence} of {count}'

    with open(path, 'w', encoding='utf-8') as f:
        f.write(updated)

    return {'result': f'{msg} in {path}'}


async def _handle_replace_lines(args: dict[str, Any],
                                **kwargs: Any) -> dict[str, Any]:
    """replace_file_lines 的真实实现。

    中文学习注释：
    与 FileSystemTool.replace_file_lines 共享同一行号语义：
    - start_line=0：插入到文件开头；
    - start_line=-1：追加到文件末尾；
    - 其它正整数：替换 start_line..end_line 闭区间内的所有行。
    与 FileSystemTool 不同的是，这里不会做 output_dir 的越权检查（保持工具粒度灵活），
    需要调用方自己控制 workspace 范围。
    """
    workspace = kwargs.get('workspace') or os.environ.get(
        'MS_AGENT_OUTPUT_DIR', '')
    path = _resolve_path(args['path'], workspace)
    new_content: str = args['content']
    start_line: int = args['start_line']
    end_line: int | None = args.get('end_line')

    if os.path.isfile(path):
        with open(path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    else:
        # 文件不存在时也允许写入：自动创建父目录并以空内容初始化，便于"插入即创建"流程。
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        lines = []

    if new_content and not new_content.endswith('\n'):
        # 自动补尾换行，保证插入后的内容不会与下一行黏在一起。
        new_content += '\n'

    if start_line == 0:
        # 插入到文件开头：把 new_content 放在 lines 之前。
        new_lines = [new_content] + lines
        operation = 'Inserted at beginning'
    elif start_line == -1:
        # 追加到末尾：把 new_content 放在 lines 之后。
        new_lines = lines + [new_content]
        operation = 'Appended at end'
    else:
        if end_line is None:
            return {'error': 'end_line is required when start_line > 0'}
        # 1-based 闭区间换算成 0-based 的切片范围。
        s = max(0, start_line - 1)
        e = min(len(lines), end_line)
        new_lines = lines[:s] + [new_content] + lines[e:]
        operation = f'Replaced lines {start_line}-{end_line}'

    with open(path, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)

    return {'result': f'{operation} in {path}'}


def register_all(registry: CapabilityRegistry, config: Any = None) -> None:
    """Register filesystem capabilities into the registry.

    中文学习注释：
    入口函数：被 capabilities/__init__.py::create_registry 调用，
    把上述两个 descriptor + handler 一次性注册到 CapabilityRegistry。
    config 参数预留给未来按工程级别启用/禁用某些文件能力使用。
    """
    registry.register(REPLACE_CONTENTS_DESCRIPTOR, _handle_replace_contents)
    registry.register(REPLACE_LINES_DESCRIPTOR, _handle_replace_lines)
