# Copyright (c) ModelScope Contributors. All rights reserved.
import argparse
import logging
import os
import sys

import json
from dotenv import find_dotenv, load_dotenv
from ms_agent.capabilities import create_registry

logger = logging.getLogger(__name__)


def _protect_stdout() -> None:
    """Replace sys.stdout with stderr so stray prints never corrupt the
    MCP stdio JSONRPC channel.

    FastMCP's stdio transport writes to the *original* stdout file
    descriptor, so replacing the Python-level ``sys.stdout`` object is
    safe: library code that accidentally does ``print()`` or
    ``sys.stdout.write()`` will be routed to stderr instead.

    中文学习注释：
    MCP stdio transport 通过文件描述符 1（stdout）传输 JSON-RPC，
    任何 print 都会污染协议字节流，导致客户端解析失败。
    这里把 Python 级 sys.stdout 改成 sys.stderr，让 print 默认落到 stderr，
    但 FastMCP 仍能用底层 fd 1 发送协议消息——是一个非常巧妙的兼容做法。
    """
    sys.stdout = sys.stderr


def _load_env(env_file: str | None = None) -> None:
    """Load environment variables from a ``.env`` file.

    *Existing* environment variables are **not** overwritten (``override=False``),
    so values set via the MCP client's ``env`` block or ``export`` always win.

    中文学习注释：
    优先级：进程已有 env > .env 文件。
    这是为了让 MCP 客户端通过 env 字段或 shell export 设置的值不会被静态文件覆盖。
    """
    if env_file:
        if not os.path.isfile(env_file):
            logger.warning('--env-file %s does not exist, skipping', env_file)
            return
        loaded_path = env_file
    else:
        loaded_path = find_dotenv(usecwd=True)

    if loaded_path:
        load_dotenv(loaded_path, override=False)
        logger.debug('Loaded env from %s', loaded_path)
    else:
        logger.debug('No .env file found')


def _print_check() -> None:
    """Quick health check: print available capabilities and exit.

    中文学习注释：
    --check 模式仅打印能力清单，便于运维或 CI 在不真正启动 MCP server 的前提下确认能力是否注册成功。
    """
    registry = create_registry()
    caps = registry.list_all()
    info = {
        'status':
        'ok',
        'capabilities': [{
            'name': c.name,
            'granularity': c.granularity,
            'summary': c.summary,
        } for c in caps],
    }
    print(json.dumps(info, indent=2))


def main() -> None:
    """MCP Server adapter for the ms-agent Capability Gateway.

    Exposes registered capabilities over the Model Context Protocol so that any
    MCP-compatible client (nanobot, CoPaw, Cursor, Claude Desktop, ...) can
    discover and invoke ms-agent tools.

    Environment & API Keys
    ----------------------
    On startup the server loads environment variables from a ``.env`` file so that
    API keys (``OPENAI_API_KEY``, ``EXA_API_KEY``, ``SERPAPI_API_KEY``, etc.) are
    available to all capabilities and their subprocesses.  The lookup order is:

    1. Variables already set in the process environment (e.g. via the MCP
    client's ``env`` config block) — **highest priority**.
    2. An explicit ``--env-file /path/to/.env`` argument.
    3. Auto-discovered ``.env`` by walking up from the current directory.

    Usage
    -----
    Start as a stdio MCP server (the most common transport for local tools)::

        python -m ms_agent.capabilities.mcp_server

    With a specific env file::

        python -m ms_agent.capabilities.mcp_server --env-file /path/to/project/.env

    Or with a custom workspace directory::

        MS_AGENT_OUTPUT_DIR=/path/to/workspace python -m ms_agent.capabilities.mcp_server

    Configure in nanobot ``config.json``::

        {
            "tools": {
                "mcpServers": {
                    "ms-agent": {
                        "command": "python",
                        "args": ["-m", "ms_agent.capabilities.mcp_server"],
                        "env": {"MS_AGENT_OUTPUT_DIR": "/path/to/workspace"}
                    }
                }
            }
        }

    Configure in CoPaw MCP settings::

        {
            "transport": "stdio",
            "command": "python",
            "args": ["-m", "ms_agent.capabilities.mcp_server"]
        }
    """

    parser = argparse.ArgumentParser(
        description='ms-agent MCP Capability Server', )
    parser.add_argument(
        '--check',
        action='store_true',
        help='Print available capabilities as JSON and exit',
    )
    parser.add_argument(
        '--transport',
        choices=['stdio', 'streamable-http'],
        default='stdio',
        help='MCP transport to use (default: stdio)',
    )
    parser.add_argument(
        '--port',
        type=int,
        default=8765,
        help='Port for streamable-http transport (default: 8765)',
    )
    parser.add_argument(
        '--env-file',
        default=None,
        help='Path to .env file (auto-discovered if omitted)',
    )
    args = parser.parse_args()

    _load_env(args.env_file)

    if args.check:
        # 健康检查路径：输出能力清单后立即退出，不进入正式 MCP server 模式。
        _print_check()
        return

    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:
        # 把缺少依赖的错误信息打印到 stderr，避免污染 stdio 协议通道。
        print(
            'ERROR: The "mcp" package is required.  Install it with:\n'
            '  pip install mcp\n',
            file=sys.stderr,
        )
        sys.exit(1)

    registry = create_registry()
    workspace = os.environ.get('MS_AGENT_OUTPUT_DIR', os.getcwd())  # 工作区根目录：所有相对路径在 capability 内都会折算到这里。

    server = FastMCP(
        'ms-agent-capabilities',
        instructions=('ms-agent Capability Gateway. Provides deep research, '
                      'LSP code validation, and advanced file-editing tools.'),
    )

    # 把每个 CapabilityDescriptor 映射成一个 MCP tool。
    # project 粒度的能力且包含子能力时单独注册；
    # 父级带子能力但本身无 parent 的描述符跳过，避免重复登记。
    for cap in registry.list_all():
        if cap.granularity == 'project' and cap.sub_capabilities:
            # Project-level: register as a tool but note long duration in description
            _register_cap(server, registry, cap, workspace)
        elif cap.sub_capabilities and not cap.parent:
            # Parent component descriptor -- skip (children are registered individually)
            continue
        else:
            _register_cap(server, registry, cap, workspace)

    server.run(transport=args.transport)


def _build_handler(registry, cap, workspace: str):
    """Build a handler function with a proper signature for FastMCP.

    FastMCP uses ``inspect.signature()`` to discover parameters, so we
    dynamically create a function whose parameter list matches the
    capability's JSON Schema.

    中文学习注释：
    FastMCP 把 Python 函数当作 MCP tool 自动暴露，
    它依赖 inspect.signature() 拿到参数表。但 ms-agent 的 capability handler 都是 async (args, **kwargs) 形式，
    没有显式参数，FastMCP 无法为客户端生成正确 schema。

    解决思路：根据 cap.input_schema 动态构造一个新的函数签名，
    然后把它写入 handler.__signature__ / __annotations__，FastMCP 反射时就能拿到正确参数。
    """
    import inspect
    import typing

    properties = cap.input_schema.get('properties', {})
    required_params = set(cap.input_schema.get('required', []))

    # JSON Schema 类型到 Python 类型的映射；不在表中的统一回退到 str。
    type_map = {
        'string': str,
        'integer': int,
        'number': float,
        'boolean': bool,
    }

    params = []
    annotations = {}
    for pname, pschema in properties.items():
        py_type = type_map.get(pschema.get('type', 'string'), str)
        if pname in required_params:
            # 必需参数：没有默认值，FastMCP 会作为 required 暴露。
            params.append(
                inspect.Parameter(
                    pname, inspect.Parameter.KEYWORD_ONLY, annotation=py_type))
        else:
            # 可选参数：包成 Optional[...]，并使用 schema 中的 default。
            opt_type = typing.Optional[py_type]
            default = pschema.get('default')
            params.append(
                inspect.Parameter(
                    pname,
                    inspect.Parameter.KEYWORD_ONLY,
                    default=default,
                    annotation=opt_type))
        annotations[pname] = params[-1].annotation

    cap_name = cap.name

    async def handler(**kw):
        # 关键防护：把 stdout 暂时切到 stderr，避免被 capability 内部的 print 污染 MCP 协议字节流。
        saved = sys.stdout
        sys.stdout = sys.stderr
        try:
            result = await registry.invoke(cap_name, kw, workspace=workspace)
        finally:
            sys.stdout = saved
        # MCP tool 期望返回字符串内容，因此把 dict 序列化为 JSON。
        return json.dumps(result, ensure_ascii=False)

    # 注入合成签名，让 FastMCP 反射时看到 capability 真实参数表。
    handler.__name__ = cap_name
    handler.__qualname__ = cap_name
    handler.__signature__ = inspect.Signature(params)
    handler.__annotations__ = annotations
    return handler


def _register_cap(server, registry, cap, workspace: str) -> None:
    """Register a single capability as an MCP tool on *server*.

    中文学习注释：
    把 CapabilityDescriptor 的 summary 作为工具描述，
    若执行时间超过秒级则在描述末尾追加估计时长，
    便于 LLM 调用方做 ETA 预估和并发决策。
    """
    desc = cap.summary
    if cap.estimated_duration in ('minutes', 'hours'):
        desc += f' [estimated duration: {cap.estimated_duration}]'

    handler = _build_handler(registry, cap, workspace)
    handler.__doc__ = desc
    # 通过 FastMCP 的装饰器把 handler 注册为 MCP tool。
    server.tool(name=cap.name, description=desc)(handler)


if __name__ == '__main__':
    main()
