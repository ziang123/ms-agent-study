# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块把"深度研究"工作流包装为可被 LLM 调用的 capability，支持后台执行长任务。

为什么独立成模块：
- 深度研究通常需要 20-60 分钟（多轮搜索、分析、报告生成），同步阻塞会让 MCP 客户端超时；
- 拆为 submit + check + get 三件套异步流程，让父 agent 提交后可继续干别的，定期来查；
- 通过 subprocess 而非 in-process 运行：把 LLM 输出隔离在子进程，避免污染主 agent 的 stdout（关键！）。

架构意义：
- 在 ms-agent 中实现"超长任务委派"模式：父 agent 不阻塞，子进程独立跑；
- 通过 _count_evidence/_find_report 暴露细粒度进度（已收集多少证据、报告是否就绪）；
- subprocess 启动 ms_agent.cli.cli run 命令：复用现有 CLI 基础设施，不需要重复实现研究流程。

关键设计：
- stdout=DEVNULL：避免 LLMAgent 流式输出导致 BrokenPipeError；
- stderr=PIPE：保留错误信息便于诊断；
- _find_report：自适应查找报告（final_report.md 或递归查 report.md）。
"""
import asyncio
import os
import sys
import time
from pathlib import Path
from typing import Any

from ms_agent.capabilities.async_task import AsyncTask, get_default_manager
from ms_agent.capabilities.descriptor import CapabilityDescriptor
from ms_agent.capabilities.registry import CapabilityRegistry

# Shared task manager instance
# 中文学习注释：模块级单例，跨多次 submit/check/get 调用共享同一份任务表
_manager = get_default_manager()

# Capability descriptors
# submit_research_task：异步提交，立刻返回 task_id
# 中文学习注释：granularity='project' 表示这是项目级能力（产出文件、影响目录），非纯工具调用
SUBMIT_DESCRIPTOR = CapabilityDescriptor(
    name='submit_research_task',
    version='0.1.0',
    granularity='project',
    summary=('Submit a deep research task that runs in the background. '
             'Returns a task_id immediately -- use check_research_progress '
             'and get_research_report to poll results.'),
    description=(
        'Launches the deep_research v2 pipeline as a background subprocess. '
        'The calling agent is NOT blocked and can continue other work. '
        'Use check_research_progress(task_id) to poll status, and '
        'get_research_report(task_id) to retrieve the final report.'),
    input_schema={
        'type': 'object',
        'properties': {
            'query': {
                'type': 'string',
                'description': 'The research question or topic to investigate',
            },
            'config_path': {
                'type':
                'string',
                'description': ('Path to researcher.yaml config. '
                                'Defaults to the bundled v2 config.'),
            },
            'output_dir': {
                'type':
                'string',
                'description':
                'Directory for research outputs (auto-generated if omitted)',
            },
        },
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
            'output_dir': {
                'type': 'string'
            },
        },
    },
    tags=['research', 'search', 'report', 'async', 'submit'],
    estimated_duration='seconds',
)

CHECK_PROGRESS_DESCRIPTOR = CapabilityDescriptor(
    name='check_research_progress',
    version='0.1.0',
    granularity='tool',
    summary=('Check the progress of a running deep research task. '
             'Returns status, evidence count, and latest activity.'),
    description=(
        'Polls the status of a research task previously submitted via '
        'submit_research_task.  Inspects the output directory to report '
        'how many evidence notes and analyses have been collected so far.'),
    input_schema={
        'type': 'object',
        'properties': {
            'task_id': {
                'type': 'string',
                'description': 'The task_id returned by submit_research_task',
            },
        },
        'required': ['task_id'],
    },
    tags=['research', 'async', 'progress'],
    estimated_duration='seconds',
)

GET_REPORT_DESCRIPTOR = CapabilityDescriptor(
    name='get_research_report',
    version='0.1.0',
    granularity='tool',
    summary=('Retrieve the final report from a completed deep research task. '
             'Returns the report content or an error if not yet complete.'),
    description=(
        'Reads the final research report produced by a completed task. '
        'If the task is still running, returns a message to wait. '
        'If completed, returns the full report markdown content.'),
    input_schema={
        'type': 'object',
        'properties': {
            'task_id': {
                'type': 'string',
                'description': 'The task_id returned by submit_research_task',
            },
            'max_chars': {
                'type': 'integer',
                'description': 'Maximum characters to return (default: 50000)',
                'default': 50000,
            },
        },
        'required': ['task_id'],
    },
    tags=['research', 'async', 'report'],
    estimated_duration='seconds',
)

# Keep the synchronous descriptor for direct invocation
# 中文学习注释：保留同步 API 是为了向后兼容老脚本和直接 Python API 调用场景
# requires={'env': ['OPENAI_API_KEY']}：声明依赖的环境变量，capability registry 可在调用前预检
DEEP_RESEARCH_SYNC_DESCRIPTOR = CapabilityDescriptor(
    name='deep_research',
    version='0.1.0',
    granularity='project',
    summary=(
        'Run deep research synchronously (BLOCKS until complete, 20-60 min). '
        'Prefer submit_research_task for non-blocking usage.'),
    description=(
        'Synchronous version that blocks until the research is complete. '
        'WARNING: This can take 20-60 minutes. Most MCP clients will '
        'timeout. Use submit_research_task + check_research_progress + '
        'get_research_report for non-blocking async operation.'),
    input_schema={
        'type': 'object',
        'properties': {
            'query': {
                'type': 'string',
                'description': 'The research question or topic to investigate',
            },
            'config_path': {
                'type': 'string',
                'description': 'Path to researcher.yaml'
            },
            'output_dir': {
                'type': 'string',
                'description': 'Output directory'
            },
        },
        'required': ['query'],
    },
    tags=['research', 'search', 'report', 'sync'],
    estimated_duration='hours',
    requires={'env': ['OPENAI_API_KEY']},
)


def _find_default_config() -> str | None:
    """Locate the bundled deep_research v2 researcher.yaml.

    中文学习注释：
    定位内置的 researcher.yaml，支持两种发现模式：
    1. importlib.resources：用于 pip 安装后的包；
    2. 相对 __file__ 推算：用于源码运行 / 开发模式。

    importlib.resources 优先（通过 insert(0)），因为它对 pip 安装的 wheel 更可靠。
    fallback 路径用于开发：从 wrappers 目录回退到 projects/deep_research/v2。
    """
    candidates = [
        os.path.join(
            os.path.dirname(__file__), '..', '..', '..', 'projects',
            'deep_research', 'v2', 'researcher.yaml'),
    ]
    try:
        from importlib import resources as importlib_resources
        # importlib.resources 是 pip 安装包的标准定位方式，优先尝试
        trav = importlib_resources.files('ms_agent').joinpath(
            'projects', 'deep_research', 'v2', 'researcher.yaml')
        candidates.insert(0, str(trav))
    except Exception:
        # importlib 失败（如旧版 Python 或非标安装）时只用相对路径兜底
        pass

    for p in candidates:
        if os.path.isfile(p):
            return os.path.abspath(p)
    return None


def _build_cmd(config_path: str, query: str, output_dir: str) -> list[str]:
    """构造调用 ms_agent CLI 的命令行参数。

    中文学习注释：
    用 sys.executable 而非硬编码 'python'，确保用同一个 Python 环境（venv 一致性）。
    --trust_remote_code true：允许远程加载 skill / capability，深度研究需要从 ms 仓库下载组件。
    """
    return [
        sys.executable,
        '-m',
        'ms_agent.cli.cli',
        'run',
        '--config',
        config_path,
        '--query',
        query,
        '--output_dir',
        output_dir,
        '--trust_remote_code',
        'true',
    ]


def _find_report(output_dir: str) -> str:
    """在 output_dir 中查找研究报告文件。

    中文学习注释：
    两层查找逻辑：
    1. 优先 output_dir/final_report.md（标准位置）；
    2. 兜底递归查任意 report.md（兼容自定义工作流命名）。

    返回空串（而非 None）：调用方可直接 if not report_path 判断。
    """
    report_path = os.path.join(output_dir, 'final_report.md')
    if os.path.isfile(report_path):
        return report_path
    # rglob 递归查找：兼容老版工作流把 report 放子目录的情况
    candidates = list(Path(output_dir).rglob('report.md'))
    return str(candidates[0]) if candidates else ''


def _count_evidence(output_dir: str) -> dict[str, int]:
    """Count evidence files in the output directory.

    中文学习注释：
    通过文件计数提供"细粒度进度"：用户能看到"已收集 X 条笔记 / Y 条分析"。
    比单纯的 running 状态有用得多 —— LLM 可据此判断是该等还是该取消。

    返回 dict 而非 tuple：便于扩展更多统计指标（未来可加 'sources' / 'images' 等）。
    """
    evidence_dir = os.path.join(output_dir, 'evidence')
    notes_dir = os.path.join(evidence_dir, 'notes')
    analyses_dir = os.path.join(evidence_dir, 'analyses')
    return {
        'notes':
        len(list(Path(notes_dir).glob('*.md')))
        if os.path.isdir(notes_dir) else 0,
        'analyses':
        len(list(Path(analyses_dir).glob('*.md')))
        if os.path.isdir(analyses_dir) else 0,
    }


def _research_progress_fn(task: AsyncTask) -> dict[str, Any]:
    """Progress callback for research tasks -- counts evidence files.

    中文学习注释：
    AsyncTaskManager.check 的可选回调：把研究专属的进度信息（证据数、报告路径）合并进 status 返回值。

    设计要点：
    - 不需要 IPC 通信，纯靠"扫描子进程产出的文件"推断进度（无侵入式监控）；
    - 即使子进程崩溃，文件还在硬盘上，依然能告诉用户"已经收集了多少"；
    - 与 manager.check 的接口约定一致：返回 dict 即可被 update 进 info。
    """
    output_dir = task.metadata.get('output_dir', '')
    evidence = _count_evidence(output_dir)
    report_path = _find_report(output_dir)
    info: dict[str, Any] = {
        'query': task.metadata.get('query', ''),
        'output_dir': output_dir,
        'evidence_notes': evidence['notes'],
        'evidence_analyses': evidence['analyses'],
        'report_available': bool(report_path),
    }
    if task.status == 'completed':
        # completed 时优先用 metadata 里记录的精确路径，兜底用文件扫描结果
        info['report_path'] = task.metadata.get('report_path',
                                                '') or report_path
    return info


async def _background_research(task: AsyncTask) -> dict[str, Any]:
    """Run the research subprocess in the background.

    Returns a result dict on success; raises on failure (the
    AsyncTaskManager wrapper handles status transitions).

    stdout is sent to DEVNULL because the inner LLMAgent writes streaming
    content via ``sys.stdout.write()`` which causes BrokenPipeError when
    connected to a pipe.  All meaningful output goes to the ms_agent.log
    file inside the working directory; the final report is read from disk.

    中文学习注释：
    后台研究协程的核心：用 asyncio.create_subprocess_exec 启动 ms_agent CLI。

    关键设计：
    1. stdout=DEVNULL：LLMAgent 频繁 print 流式 token，连到 pipe 会 BrokenPipeError；
       直接丢弃即可，meaningful output 都写到 log 文件了；
    2. stderr=PIPE：保留错误便于诊断（仅取最后 2000 字节避免内存爆炸）；
    3. cwd=config_path 父目录：让相对路径引用（如 prompts/）能解析；
    4. task._process = proc：挂载到 task 让 manager.cancel 能杀子进程；
    5. task.metadata['pid'] = pid：用于 UI 展示和外部诊断。

    异常路径：
    - returncode != 0 抛 RuntimeError，由 AsyncTaskManager._wrapper 捕获并设置 task.error；
    - 错误信息只取最后 2000 字符：避免巨型 traceback 撑爆 task.error 字段。
    """
    query = task.metadata['query']
    config_path = task.metadata['config_path']
    output_dir = task.metadata['output_dir']

    cmd = _build_cmd(config_path, query, output_dir)
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
        cwd=os.path.dirname(config_path),
    )
    # 挂载子进程到 task，让 cancel() 能正确杀进程
    task._process = proc
    task.metadata['pid'] = proc.pid

    stderr = await proc.stderr.read()
    await proc.wait()

    if proc.returncode == 0:
        report_path = _find_report(output_dir)
        # 把找到的报告路径记录在 metadata 中，避免后续 get_report 重复扫描
        task.metadata['report_path'] = report_path
        return {'report_path': report_path, 'output_dir': output_dir}
    else:
        # 只保留 stderr 末尾 2000 字符：典型 traceback 的关键错误信息在结尾
        raise RuntimeError(stderr.decode('utf-8', errors='replace')[-2000:])


async def _handle_submit(args: dict[str, Any],
                         **kwargs: Any) -> dict[str, Any]:
    """Submit a research task to run in the background.

    中文学习注释：
    submit 流程：
    1. 解析 config_path（用户传 > 内置默认）；
    2. 自动生成 output_dir（带时间戳，避免冲突）；
    3. mkdir 确保目录存在；
    4. 提交给 manager，返回 task_id 和友好提示。

    时间戳目录的好处：
    - 多次研究互不覆盖；
    - 用户可按时间检索历史报告；
    - 默认放 output/ 下，与 ms-agent 约定一致。
    """
    query: str = args['query']
    config_path = args.get('config_path', '') or _find_default_config() or ''
    output_dir = args.get('output_dir', '')

    if not config_path or not os.path.isfile(config_path):
        return {'error': f'Config not found: {config_path}'}

    if not output_dir:
        # 时间戳格式：年月日_时分秒，确保单进程内唯一
        ts = time.strftime('%Y%m%d_%H%M%S')
        output_dir = os.path.abspath(f'output/deep_research_{ts}')
    os.makedirs(output_dir, exist_ok=True)

    task = _manager.submit(
        task_type='research',
        coroutine_fn=_background_research,
        metadata={
            'query': query,
            'config_path': config_path,
            'output_dir': output_dir,
        },
    )

    return {
        'task_id':
        task.task_id,
        'status':
        'running',
        'output_dir':
        output_dir,
        'message':
        (f'Research task {task.task_id} started. '
         f'Use check_research_progress(task_id="{task.task_id}") to poll status.'
         ),
    }


async def _handle_check_progress(args: dict[str, Any],
                                 **kwargs: Any) -> dict[str, Any]:
    """Check the progress of a running research task.

    中文学习注释：
    薄封装：把 _research_progress_fn 注入 manager.check，让进度信息包含证据计数。
    """
    task_id: str = args['task_id']
    return _manager.check(task_id, progress_fn=_research_progress_fn)


async def _handle_get_report(args: dict[str, Any],
                             **kwargs: Any) -> dict[str, Any]:
    """Retrieve the final report from a completed task.

    中文学习注释：
    根据任务状态返回不同结果：
    - unknown：error；
    - running：附带"已收集 X 条证据"提示，让用户预估剩余时间；
    - failed：返回 task.error；
    - completed：读 markdown 报告文件，截断到 max_chars。

    比 manager.get_result 更智能：能读取磁盘上的报告文件，而不是依赖 task.result 字段。
    """
    task_id: str = args['task_id']
    max_chars: int = args.get('max_chars', 50000)
    task = _manager.get(task_id)

    if task is None:
        return {'error': f'Unknown task_id: {task_id}'}

    if task.status == 'running':
        evidence = _count_evidence(task.metadata.get('output_dir', ''))
        return {
            'task_id':
            task_id,
            'status':
            'running',
            'message':
            ('Research is still in progress. '
             f'Evidence collected so far: {evidence["notes"]} notes, '
             f'{evidence["analyses"]} analyses. '
             'Please check again later.'),
        }

    if task.status == 'failed':
        return {
            'task_id': task_id,
            'status': 'failed',
            'error': task.error,
        }

    output_dir = task.metadata.get('output_dir', '')
    # 优先用 metadata 中记录的报告路径（已验证存在），找不到时再扫描
    report_path = task.metadata.get('report_path',
                                    '') or _find_report(output_dir)
    if not report_path or not os.path.isfile(report_path):
        # completed 但找不到报告：可能是工作流命名变了或写盘失败
        return {
            'task_id': task_id,
            'status': 'completed',
            'error': 'Report file not found in output directory',
            'output_dir': output_dir,
        }

    with open(report_path, 'r', encoding='utf-8') as f:
        content = f.read()

    truncated = len(content) > max_chars
    if truncated:
        # 截断标记：明确告诉 LLM 报告未截完，可加大 max_chars 或直接读文件
        content = content[:max_chars] + '\n\n... [truncated, use a larger max_chars or read the file directly]'

    return {
        'task_id': task_id,
        'status': 'completed',
        'report_path': report_path,
        'report_content': content,
        'truncated': truncated,
    }


async def _handle_deep_research_sync(args: dict[str, Any],
                                     **kwargs: Any) -> dict[str, Any]:
    """Launch deep_research synchronously (blocks until complete).

    中文学习注释：
    同步版本：阻塞调用方直到子进程结束，适合：
    - 直接用 Python API 跑研究（脚本场景）；
    - 后端服务有足够长的 timeout；
    - 不需要中途查询进度的批处理。

    与 _background_research 的区别：
    - 同步路径不通过 AsyncTaskManager；
    - 全部错误用 status:failed 包装返回，不抛异常（保持工具调用契约）；
    - 不挂载 _process（不需要远程 cancel）。

    MCP 客户端通常会在几分钟后超时，所以仍优先推荐 submit + check + get 异步流程。
    """
    query: str = args['query']
    config_path = args.get('config_path', '') or _find_default_config() or ''
    output_dir = args.get('output_dir', '')

    if not config_path or not os.path.isfile(config_path):
        return {
            'status': 'failed',
            'error': f'Config not found: {config_path}'
        }

    if not output_dir:
        ts = time.strftime('%Y%m%d_%H%M%S')
        output_dir = os.path.abspath(f'output/deep_research_{ts}')
    os.makedirs(output_dir, exist_ok=True)

    cmd = _build_cmd(config_path, query, output_dir)
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            cwd=os.path.dirname(config_path),
        )
        stderr = await proc.stderr.read()
        await proc.wait()
        report_path = _find_report(output_dir)
        if proc.returncode == 0:
            return {
                'status': 'completed',
                'output_dir': output_dir,
                'report_path': report_path
            }
        else:
            return {
                'status': 'failed',
                'output_dir': output_dir,
                'error': stderr.decode('utf-8', errors='replace')[-2000:]
            }
    except Exception as e:
        # 兜底异常处理：任何意外都包装成 failed 状态返回
        return {'status': 'failed', 'error': str(e)}


def register_all(registry: CapabilityRegistry, config: Any = None) -> None:
    """Register all deep_research capabilities into the registry.

    中文学习注释：
    一次注册四个能力：异步三件套 + 同步兜底。

    注册顺序无关：CapabilityRegistry 用 dict 存储，按 name 索引。
    建议主 agent 优先用异步三件套，避免 MCP 超时。
    """
    # Async trio (recommended for MCP / external agents)
    registry.register(SUBMIT_DESCRIPTOR, _handle_submit)
    registry.register(CHECK_PROGRESS_DESCRIPTOR, _handle_check_progress)
    registry.register(GET_REPORT_DESCRIPTOR, _handle_get_report)
    # Sync (for direct Python API or long-timeout scenarios)
    registry.register(DEEP_RESEARCH_SYNC_DESCRIPTOR,
                      _handle_deep_research_sync)
