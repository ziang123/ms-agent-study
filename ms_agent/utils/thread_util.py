# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块提供"线程池执行"相关的装饰器和定制 ThreadPoolExecutor。

为什么独立成模块：
- ms-agent 处理批量任务时常需并发执行（如批量调 LLM、批量解析文档）；
- 把"线程池 + 进度条 + 错误处理"封装成 @thread_executor 装饰器，让业务代码用一行注解完成；
- DaemonThreadPoolExecutor 解决"程序退出时被阻塞"的实际问题。

架构意义：
- 在 utils 层提供并发基础设施，避免业务代码重复造轮子；
- 与 asyncio 互补：线程适合 IO 阻塞型，asyncio 适合 IO 密集型；
- 通过环境变量 DEFAULT_MAX_WORKERS 让运维可在不改代码下调优。
"""
import os
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import wraps

from ms_agent.utils.logger import get_logger
from tqdm.auto import tqdm

logger = get_logger()

# 默认 worker 数：min(8, cpu_count + 4) 是一个经验配置
# 中文学习注释：
# - cpu_count + 4 适合 IO 阻塞场景（线程多但 CPU 不饱和）；
# - 上限 8 避免过多 worker 加剧资源竞争和上下文切换；
# - 通过环境变量可覆盖，方便不同部署环境调优。
DEFAULT_MAX_WORKERS = int(
    os.getenv('DEFAULT_MAX_WORKERS', min(8,
                                         os.cpu_count() + 4)))


def thread_executor(max_workers: int = DEFAULT_MAX_WORKERS,
                    disable_tqdm: bool = False,
                    tqdm_desc: str = None):
    """
    A decorator to execute a function in a threaded manner using ThreadPoolExecutor.

    Args:
        max_workers (int): The maximum number of threads to use.
        disable_tqdm (bool): disable progress bar.
        tqdm_desc (str): Desc of tqdm.

    Returns:
        function: A wrapped function that executes with threading and a progress bar.

    Examples:
        >>> from modelscope.utils.thread_utils import thread_executor
        >>> import time
        >>> @thread_executor(max_workers=8)
        ... def process_item(item, x, y):
        ...     # do something to single item
        ...     time.sleep(1)
        ...     return str(item) + str(x) + str(y)

        >>> items = [1, 2, 3]
        >>> process_item(items, x='abc', y='xyz')

    中文学习注释：
    把"对每个 item 调用 func"的逻辑改成"线程池并行调用 + 进度条"。

    使用模式：
    1. @thread_executor 装饰一个"处理单 item"的函数；
    2. 调用时传可迭代对象（如 list），其余参数会传给每个 item 的 func 调用；
    3. 自动并发执行，进度条实时展示。

    设计取舍：
    - 用 as_completed 而非 map：让进度条按完成顺序更新（map 按提交顺序）；
    - 默认带进度条：长任务用户能看到进度，短任务可 disable_tqdm=True 关闭。
    """

    def decorator(func):

        @wraps(func)
        def wrapper(iterable, *args, **kwargs):
            results = []
            # Create a tqdm progress bar with the total number of items to process
            with tqdm(
                    unit_scale=True,
                    unit_divisor=1024,
                    initial=0,
                    total=len(iterable),
                    desc=tqdm_desc or f'Processing {len(iterable)} items',
                    disable=disable_tqdm,
            ) as pbar:
                # Define a wrapper function to update the progress bar
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    # Submit all tasks
                    # 中文学习注释：futures dict 同时记录 future → item，便于后续诊断（哪个 item 失败了）
                    futures = {
                        executor.submit(func, item, *args, **kwargs): item
                        for item in iterable
                    }

                    # Update the progress bar as tasks complete
                    # as_completed 按完成顺序迭代，让进度条正确反映实际进度
                    for future in as_completed(futures):
                        pbar.update(1)
                        results.append(future.result())
            return results

        return wrapper

    return decorator


class DaemonThreadPoolExecutor(ThreadPoolExecutor):
    """
    A ThreadPoolExecutor whose worker threads are daemon threads.

    Why:
    - In this repo, we run synchronous network calls in `run_in_executor`.
    - When the outer coroutine times out/cancels, the underlying thread keeps running.
    - Non-daemon worker threads then block process shutdown (Python waits for them).

    Using daemon threads ensures a finished CLI process can exit cleanly even if
    some background executor work is still blocked in I/O.

    中文学习注释：
    解决一个具体而棘手的问题：CLI 程序无法干净退出。

    问题场景：
    1. ms-agent 用 run_in_executor 跑同步网络调用；
    2. 外层 coroutine 超时取消，但底层线程还在等 socket recv；
    3. Python 默认会等所有非 daemon 线程结束才退出 → 程序卡死。

    解决方案：
    把 worker 线程标记为 daemon，进程退出时操作系统会强制结束 daemon 线程。
    代价：线程内的代码可能被中途打断（不会执行 finally），但对超时场景这是可接受的。

    实现细节：
    复制 CPython 标准库的 _adjust_thread_count，在创建线程时加 t.daemon = True。
    必须从 stdlib 导入 _worker / _threads_queues 这些内部 helper 保持行为一致。
    """

    def _adjust_thread_count(self) -> None:  # pragma: no cover
        # Based on CPython ThreadPoolExecutor._adjust_thread_count, but mark
        # threads as daemon before starting.
        if self._idle_semaphore.acquire(timeout=0):
            return

        def weakref_cb(_, q=self._work_queue):
            q.put(None)

        num_threads = len(self._threads)
        if num_threads < self._max_workers:
            thread_name = '%s_%d' % (self._thread_name_prefix
                                     or self, num_threads)
            # Import internal helpers from stdlib to keep behavior consistent.
            # 中文学习注释：从 stdlib 导入 _worker 和 _threads_queues
            # 这些是 CPython 内部实现细节，直接用避免行为差异
            from concurrent.futures.thread import _worker, _threads_queues  # type: ignore

            t = threading.Thread(
                name=thread_name,
                target=_worker,
                args=(weakref.ref(self, weakref_cb), self._work_queue,
                      self._initializer, self._initargs),
            )
            # 关键差异：标记为 daemon 让进程退出时不被阻塞
            t.daemon = True
            t.start()
            self._threads.add(t)
            _threads_queues[t] = self._work_queue
