# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块提供 LLM 调用相关的通用装饰器：retry 和 async_retry。

为什么独立成模块：
- LLM API 调用经常会临时失败（网络抖动、限流、服务端 5xx），需要重试机制；
- 把"重试 + 退避 + 日志"封装成装饰器，让业务代码用 @retry 即可获得鲁棒性；
- 同步和异步分别提供：因为 async 函数不能直接用同步装饰器（会阻塞事件循环）。

架构意义：
- 在 utils 层提供基础设施，被 LLM 客户端、工具调用、HTTP 请求广泛使用；
- 与 tenacity 等第三方库相比：更轻量、定制性更强、与 ms-agent logger 集成更自然。
"""
import asyncio
import functools
import time
from typing import Any, AsyncGenerator, Callable, Tuple, Type, TypeVar, Union

from .logger import get_logger

logger = get_logger()

T = TypeVar('T')


def retry(max_attempts: int = 3,
          delay: float = 1.0,
          backoff_factor: float = 2.0,
          exceptions: Union[Type[Exception], Tuple[Type[Exception],
                                                   ...]] = Exception):
    """Retry doing something

    中文学习注释：
    同步重试装饰器工厂：把"暂时性失败的函数"包装成自动重试的版本。

    参数说明：
    - max_attempts=3：总尝试次数（含首次），3 是最常见的"重试还能容忍"上限；
    - delay=1.0：首次失败后等待秒数；
    - backoff_factor=2.0：每次失败后 delay 乘以此值（指数退避）；
    - exceptions=Exception：哪些异常触发重试（可指定元组只重试特定类型）。

    退避策略示例：
    delay=1, backoff=2 → 第1次失败等1s, 第2次等2s, 第3次等4s。
    指数退避避免高频重试加剧后端压力，是分布式系统标准做法。

    最终失败处理：
    全部尝试失败后抛出最后一次异常，让调用方决定如何处理（fail-fast）。
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:

        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> T:
            current_delay = delay
            last_exception = None

            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    import traceback
                    # 中文学习注释：每次失败都打 traceback，便于事后诊断
                    logger.warning(traceback.format_exc())
                    last_exception = e
                    if attempt < max_attempts:
                        # 还有重试机会：打 warning + 退避等待
                        logger.warning(
                            f'Attempt {attempt}/{max_attempts} fails: {func.__name__}. '
                            f'Exception message: {e}. Will retry in {current_delay:.2f} seconds.'
                        )
                        time.sleep(current_delay)
                        current_delay *= backoff_factor
                    else:
                        # 已达最大次数：升级为 error 日志便于告警
                        logger.error(
                            f'Attempt to call {func.__name__} over {max_attempts} times. '
                            f'The last exception message: {e}')
            # 中文学习注释：循环结束仍未成功 → 抛出最后一次异常
            raise last_exception

        return wrapper

    return decorator


def async_retry(max_attempts: int = 3,
                delay: float = 1.0,
                backoff_factor: float = 2.0,
                exceptions: Union[Type[Exception], Tuple[Type[Exception],
                                                         ...]] = Exception):
    """Retry doing something

    中文学习注释：
    异步重试装饰器，专门用于异步生成器（async generator with yield）。

    与 retry 的关键区别：
    - wrapper 是 async generator（用 yield 而非 return）；
    - 用 await asyncio.sleep 而非 time.sleep（避免阻塞事件循环）；
    - 重试发生在生成器迭代过程中：注意如果已 yield 部分数据再失败，重试会从头开始。

    适用场景：流式 LLM 调用（chat_stream）这种"持续吐 chunk"的场景。
    不适用普通 async function：那种应该用 asyncio + 自己的重试逻辑。

    重要陷阱：
    如果生成器已经 yield 了一些 chunk，然后中途失败重试，调用方会看到重复的 chunk。
    所以这个装饰器只适合"幂等的流式调用"，调用方需要自己去重或保证可重放。
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:

        @functools.wraps(func)
        async def wrapper(*args, **kwargs) -> AsyncGenerator[T, Any]:
            current_delay = delay
            last_exception = None

            for attempt in range(1, max_attempts + 1):
                try:
                    # async for 把内部生成器的每个 item 转发给调用方
                    async for item in func(*args, **kwargs):
                        yield item
                    return
                except exceptions as e:
                    import traceback
                    logger.warning(traceback.format_exc())
                    last_exception = e
                    if attempt < max_attempts:
                        logger.warning(
                            f'Attempt {attempt}/{max_attempts} fails: {func.__name__}. '
                            f'Exception message: {e}. Will retry in {current_delay:.2f} seconds.'
                        )
                        # 中文学习注释：必须用 asyncio.sleep 而非 time.sleep
                        # time.sleep 会阻塞整个事件循环，让其他协程也跟着卡
                        await asyncio.sleep(current_delay)
                        current_delay *= backoff_factor
                    else:
                        logger.error(
                            f'Attempt to call {func.__name__} over {max_attempts} times. '
                            f'The last exception message: {e}')
            raise last_exception

        return wrapper

    return decorator
