# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块提供通用的异步任务管理框架，让任意 capability 都能把"长耗时操作"放后台运行。

为什么独立成模块：
- 多个 capability（deep_research / agent_delegate 等）都需要"提交后台任务、查询状态、取结果、取消"四件套；
- 抽象出 AsyncTaskManager 后，每个 capability 不必重复实现任务追踪逻辑；
- 与具体业务无关，只关心调度与状态机。

架构意义：
- 在 capability 层提供"轻量级任务调度"，区别于 Celery/Airflow 等重型框架；
- 仅在内存中追踪任务（无持久化、无跨进程），适合单进程长会话场景；
- 状态机：running → completed / failed / cancelled，符合标准 future 模型。

关键模式：
- Singleton：通过 get_default_manager() 提供全局单例，避免多个 manager 重复管理任务；
- Wrapper Pattern：用 _wrapper 异常捕获让 coroutine_fn 不必关心错误处理；
- Type Alias：WorkCoroutine / ProgressCallback 让回调签名清晰可读。
"""
import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

logger = logging.getLogger(__name__)

# Type alias for the coroutine that does the actual work.
# It receives the AsyncTask (for metadata / process attachment) and returns
# an arbitrary result dict on success.
# 中文学习注释：
# WorkCoroutine 是"实际干活的协程"的类型别名：
# - 接收 AsyncTask 对象（可读 metadata 或挂载子进程引用）；
# - 返回任意结果，由 manager 自动写入 task.result。
WorkCoroutine = Callable[['AsyncTask'], Awaitable[Any]]

# Optional progress callback: given a task, return extra status fields.
# 进度回调：传入 task，返回额外的状态字段（如 percent_done / current_step）；
# manager.check 会把这些字段合并进返回的状态 dict。
ProgressCallback = Callable[['AsyncTask'], dict[str, Any]]


@dataclass
class AsyncTask:
    """Represents a single background task.

    中文学习注释：
    AsyncTask 是单个后台任务的状态容器，跨越任务整个生命周期。

    字段含义：
    - task_id：8 位 hex（uuid.uuid4().hex[:8]），全局唯一；
    - task_type：业务类型标签，如 'research' / 'agent_delegate'，便于分类查询；
    - status：状态机的当前状态（pending / running / completed / failed / cancelled）；
    - created_at / completed_at：ISO8601 时间戳，用于审计与展示；
    - metadata：业务自定义字段，coroutine_fn 通过 task.metadata 读取参数；
    - result：任务成功时的返回值；
    - error：任务失败时的异常字符串。

    内部字段（不参与 repr / 比较）：
    - _asyncio_task：asyncio.Task 对象，用于 cancel；
    - _process：可选的 subprocess，coroutine_fn 启动子进程时挂载进来，便于 cancel 时杀进程。
    """

    task_id: str
    task_type: str
    status: str = 'running'  # pending | running | completed | failed | cancelled
    created_at: str = ''
    completed_at: str = ''
    metadata: dict = field(default_factory=dict)
    result: Any = None
    error: str = ''

    # Internal handles -- not included in repr / comparison
    # 用 repr=False 让 dataclass 的 repr 不包含敏感/冗长字段；compare=False 让 == 比较忽略
    _asyncio_task: asyncio.Task | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    _process: asyncio.subprocess.Process | None = field(
        default=None,
        repr=False,
        compare=False,
    )


class AsyncTaskManager:
    """Generic async task manager for long-running capabilities.

    Provides a reusable submit / check / get_result / cancel pattern so that
    any capability wrapper can run work in the background without reinventing
    task-tracking logic.

    All tasks are stored in a simple dict keyed by ``task_id``.  This is
    intentionally minimal -- no persistence, no inter-process sharing.

    Usage::

        from ms_agent.capabilities.async_task import get_default_manager, AsyncTask

        manager = get_default_manager()

        async def my_work(task: AsyncTask) -> dict:
            # do expensive work, reading task.metadata as needed
            return {"answer": 42}

        task = manager.submit("my_type", my_work, metadata={"key": "value"})
        info = manager.check(task.task_id)
        result = manager.get_result(task.task_id)

    中文学习注释：
    通用异步任务管理器，提供 submit / check / get_result / cancel 四件套。

    设计取舍：
    - 极简：仅内存 dict 存储，无持久化（崩溃即丢失），无跨进程（多进程不可见）；
    - 适合单进程长会话场景：如 LLM agent 在同一会话中提交后台任务，稍后取结果；
    - 不适合需要持久化、跨进程或集群调度的生产级任务编排（请用 Celery/Airflow/Temporal）。

    关键能力：
    - 异常隔离：coroutine 抛异常自动写入 task.error，不影响 manager 自身；
    - 取消支持：cancel 会同时取消 asyncio task 和挂载的子进程；
    - 进度查询：check 接受可选 progress_fn，业务可暴露细粒度进度；
    - 类型过滤：list_all 可按 task_type 过滤，便于运维。
    """

    def __init__(self) -> None:
        # 内存任务表：key=task_id, value=AsyncTask；非线程安全（asyncio 单线程模型下足够）
        self._tasks: dict[str, AsyncTask] = {}

    def submit(
        self,
        task_type: str,
        coroutine_fn: WorkCoroutine,
        metadata: dict | None = None,
    ) -> AsyncTask:
        """Create a task and start the work coroutine in the background.

        Parameters
        ----------
        task_type:
            A short label such as ``"research"`` or ``"agent_delegate"``.
        coroutine_fn:
            An ``async def fn(task: AsyncTask) -> Any`` that does the work.
            On success its return value is stored as ``task.result``.
            On failure the exception message is stored as ``task.error``.
        metadata:
            Arbitrary dict attached to the task for the coroutine to read.

        Returns
        -------
        The newly-created :class:`AsyncTask` (status will be ``"running"``).

        中文学习注释：
        提交一个后台任务并立即返回 AsyncTask。

        关键步骤：
        1. 生成 8 位 hex task_id（足够单进程内不重复，比 36 位 uuid 友好）；
        2. 构造 AsyncTask 状态对象并入表；
        3. 通过 _wrapper 包装 coroutine_fn：捕获异常、更新状态、记录时间戳；
        4. asyncio.create_task 立即启动协程，本方法不等待结果直接返回。

        异常处理三分支：
        - asyncio.CancelledError：cancel 触发，状态置 cancelled；
        - 普通 Exception：状态置 failed，记录错误信息和 traceback；
        - 正常返回：写入 task.result，状态置 completed。
        """
        task_id = uuid.uuid4().hex[:8]
        task = AsyncTask(
            task_id=task_id,
            task_type=task_type,
            status='running',
            created_at=time.strftime('%Y-%m-%dT%H:%M:%S'),
            metadata=metadata or {},
        )
        self._tasks[task_id] = task

        async def _wrapper() -> None:
            """内部包装：捕获 coroutine_fn 异常并更新 task 状态。"""
            try:
                result = await coroutine_fn(task)
                task.result = result
                task.status = 'completed'
            except asyncio.CancelledError:
                # cancel 路径：保留 result=None，状态置 cancelled
                task.status = 'cancelled'
            except Exception as exc:
                # 一般异常：记录错误字符串到 task.error；同时打 logger 留 traceback 便于排查
                task.status = 'failed'
                task.error = str(exc)
                logger.exception('Task %s (%s) failed', task_id, task_type)
            finally:
                # 任何路径都要更新 completed_at，确保状态机闭合
                task.completed_at = time.strftime('%Y-%m-%dT%H:%M:%S')

        # asyncio.create_task：立即返回 Task handle，不等待协程执行
        task._asyncio_task = asyncio.create_task(_wrapper())
        return task

    def get(self, task_id: str) -> AsyncTask | None:
        """Look up a task by ID (returns ``None`` if unknown).

        中文学习注释：
        最低层查询接口：直接返回 AsyncTask 对象（含内部字段）。
        高层用 check / get_result，外部用户尽量不直接用 get。
        """
        return self._tasks.get(task_id)

    def list_all(self, task_type: str | None = None) -> list[AsyncTask]:
        """Return all tracked tasks, optionally filtered by type.

        中文学习注释：
        列表查询：可按 task_type 过滤；用于"我现在有哪些研究任务在跑"这种诊断场景。
        """
        tasks = list(self._tasks.values())
        if task_type is not None:
            tasks = [t for t in tasks if t.task_type == task_type]
        return tasks

    def check(
        self,
        task_id: str,
        progress_fn: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Return a status snapshot for the given task.

        If *progress_fn* is provided it will be called with the task and its
        return dict will be merged into the result.

        中文学习注释：
        返回任务当前状态快照。

        关键设计：
        - 任务不存在：返回 error + 已知任务列表（帮助诊断 task_id 拼写错误）；
        - 失败任务：自动附带 error 字段；
        - 终态任务：附带 completed_at；
        - progress_fn 可选：业务可注入"我已完成 50%"等细粒度进度信息。

        异常隔离：
        progress_fn 抛异常不影响 check 自身，仅 debug 日志记录。
        """
        task = self._tasks.get(task_id)
        if task is None:
            # 友好错误：列出已知 task_id，方便诊断拼写错误
            known = [t.task_id for t in self._tasks.values()]
            return {
                'error': f'Unknown task_id: {task_id}',
                'known_tasks': known
            }

        info: dict[str, Any] = {
            'task_id': task.task_id,
            'task_type': task.task_type,
            'status': task.status,
            'created_at': task.created_at,
        }
        if task.status == 'failed':
            info['error'] = task.error
        if task.status in ('completed', 'failed', 'cancelled'):
            info['completed_at'] = task.completed_at

        if progress_fn is not None:
            try:
                info.update(progress_fn(task))
            except Exception:
                # progress_fn 抛异常不应阻断 check 主流程，仅 debug 日志便于排查
                logger.debug(
                    'progress_fn raised for task %s', task_id, exc_info=True)

        return info

    def get_result(self, task_id: str) -> dict[str, Any]:
        """Return the final result of a completed task.

        中文学习注释：
        获取任务最终结果。状态分支处理：
        - 不存在：error；
        - running：返回"还在跑"提示，调用方稍后再试；
        - failed：返回错误信息；
        - cancelled：返回取消状态；
        - completed：返回 result。

        与 check 的区别：
        - check 只关心状态；get_result 拿真实结果（可能阻塞业务调用方等待）；
        - 业务通常先 check 直到 completed，再 get_result。
        """
        task = self._tasks.get(task_id)
        if task is None:
            return {'error': f'Unknown task_id: {task_id}'}
        if task.status == 'running':
            return {
                'task_id': task_id,
                'status': 'running',
                'message': 'Task is still in progress.',
            }
        if task.status == 'failed':
            return {
                'task_id': task_id,
                'status': 'failed',
                'error': task.error
            }
        if task.status == 'cancelled':
            return {'task_id': task_id, 'status': 'cancelled'}
        return {
            'task_id': task_id,
            'status': 'completed',
            'result': task.result,
        }

    async def cancel(self, task_id: str) -> dict[str, Any]:
        """Cancel a running task (best-effort).

        中文学习注释：
        尽力取消正在运行的任务（best-effort，不保证立刻停止）。

        取消两步：
        1. asyncio.Task.cancel：触发 CancelledError 让协程退出；
        2. 杀挂载的子进程：如果 coroutine_fn 启动了子进程并挂到 task._process，
           这里 SIGKILL 杀进程；ProcessLookupError 表示已退出，安全忽略。

        本方法是 async：因为 cancel 本身是同步的，但留出 async 签名便于未来扩展
        （如等待协程真正退出再返回）。
        """
        task = self._tasks.get(task_id)
        if task is None:
            return {'error': f'Unknown task_id: {task_id}'}
        if task.status != 'running':
            # 非 running 任务无法取消，直接报错
            return {
                'error':
                f'Task {task_id} is not running (status: {task.status})',
            }

        # Cancel the asyncio task first
        # 第一步：取消协程
        if task._asyncio_task and not task._asyncio_task.done():
            task._asyncio_task.cancel()

        # Kill subprocess if one was attached
        # 第二步：杀子进程（如果 coroutine_fn 启动了的话）
        if task._process and task._process.returncode is None:
            try:
                task._process.kill()
            except ProcessLookupError:
                # 进程已退出，忽略
                pass

        task.status = 'cancelled'
        task.completed_at = time.strftime('%Y-%m-%dT%H:%M:%S')
        return {'task_id': task_id, 'status': 'cancelled'}


# 进程级单例：避免多个 manager 重复追踪同一批任务
_default_manager: Optional[AsyncTaskManager] = None


def get_default_manager() -> AsyncTaskManager:
    """Return the process-wide default :class:`AsyncTaskManager`.

    中文学习注释：
    Singleton 工厂方法：第一次调用时创建 manager，后续调用复用同一实例。

    全局单例的合理性：
    - 任务表必须在多个 capability 间共享（用户提交后随时查询）；
    - 进程级即可，无需跨进程；
    - 通过函数访问而非全局变量，便于测试时 monkey-patch。
    """
    global _default_manager
    if _default_manager is None:
        _default_manager = AsyncTaskManager()
    return _default_manager
