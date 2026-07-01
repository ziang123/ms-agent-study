# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块实现速率限制器，控制对外部 API（LLM、搜索引擎等）的请求频率，避免触发限流。

为什么独立成模块：
- 多个 ms-agent 子系统都需要限流（LLM 调用、搜索 API、数据源 API）；
- 集中实现避免每处独立维护"sleep + counter"；
- 支持多种策略（每秒最大请求数 / 最小间隔 / 最大并发），覆盖不同 API 的限流模式。

架构意义：
- 在 ms-agent 工具体系中位于：utils 层，被 LLM/Tools 等模块按需引用；
- 提供两个层次：
  - RateLimiter：基础速率限制，固定参数；
  - AdaptiveRateLimiter：自适应限流，根据成功率动态调整速率（API 友好）。

关键设计：
- async with 协议：让限流逻辑像锁一样自然嵌入异步代码；
- deque + maxlen：用环形缓冲跟踪最近 N 次请求时间，O(1) 增删；
- 双层锁（asyncio.Lock + Semaphore）：Lock 保护时间记录，Semaphore 控制并发数；
- AdaptiveRateLimiter 的 backoff/recovery：模仿 TCP 拥塞控制思想，动态适应 API 限流变化。
"""
import asyncio
import time
from collections import deque
from typing import Callable

from ms_agent.utils import get_logger

logger = get_logger()


class RateLimiter:
    """
    Supports the following rate limiting strategies:
    1. Maximum requests per second
    2. Minimum request interval
    3. Maximum concurrency
    Thread-safe, supports async operations.

    Args:
        max_requests_per_second: Maximum requests per second, default 2
        min_request_interval: Minimum request interval (seconds), default 0.5
        max_concurrent: Maximum concurrency, default 3

    Example:
        >>> limiter = RateLimiter(max_requests_per_second=2, min_request_interval=0.5)
        >>> async def fetch_data():
        ...     async with limiter:
        ...         result = await api_call()
        ...     return result

    中文学习注释：
    基础速率限制器：固定参数控制请求频率。

    设计要点：
    1. 三种策略组合（rps + interval + concurrency）：覆盖大多数限流需求；
    2. async with 上下文管理器：让用户代码可以"async with limiter: api_call()"自然嵌入；
    3. 异步原语（asyncio.Semaphore + asyncio.Lock）：与异步 IO 兼容，避免阻塞事件循环；
    4. deque(maxlen=N)：自动丢弃过期记录，无需手动管理容量。

    适用场景：
    - 已知 API 限流参数（如 OpenAI 100 req/s）：直接用 RateLimiter；
    - API 限流不明或动态变化：用 AdaptiveRateLimiter。
    """

    def __init__(
        self,
        max_requests_per_second: int = 2,
        min_request_interval: float = 0.5,
        max_concurrent: int = 1,
    ):
        self.max_requests_per_second = max_requests_per_second
        self.min_request_interval = min_request_interval
        self.max_concurrent = max_concurrent

        # Request time records (using deque for performance)
        # 中文学习注释：deque(maxlen) 自动丢弃旧记录，O(1) 操作；list 实现需要手动 pop(0) 是 O(n)。
        self._request_times = deque(maxlen=max_requests_per_second)
        self._last_request_time = 0.0

        # Concurrency control
        # 中文学习注释：Semaphore 控制并发数，Lock 保护时间记录的线程安全。
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._lock = asyncio.Lock()

        logger.info(
            f'RateLimiter initialized: {max_requests_per_second} req/s, '
            f'min_interval={min_request_interval}s, max_concurrent={max_concurrent}'
        )

    async def __aenter__(self):
        """Async context manager entry

        中文学习注释：
        进入限流上下文：先 acquire semaphore（控制并发），再等待速率窗口（控制 RPS）。
        顺序很重要：先并发控制可以让"超过并发数"的请求排队，避免瞬间冲击。
        """
        await self._semaphore.acquire()
        await self._wait_if_needed()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit

        中文学习注释：
        退出时释放 semaphore。返回 False 表示不吞异常（让调用方感知 API 失败）。
        """
        self._semaphore.release()
        return False

    async def _wait_if_needed(self):
        """Check and wait to satisfy rate limits

        中文学习注释：
        速率检查的核心实现，两阶段：
        1. 最小间隔检查：相邻请求间至少 min_request_interval 秒；
        2. 每秒请求数检查：1 秒窗口内不超过 max_requests_per_second。

        关键设计：
        - asyncio.sleep 而非 time.sleep：不阻塞事件循环；
        - 二次检查：sleep 后重新计算时间，避免依赖过期值；
        - +0.01 margin：避免浮点误差导致仍然触发限流。
        """
        now = time.time()

        # 1. Check minimum request interval
        if self._last_request_time > 0:
            elapsed = now - self._last_request_time
            if elapsed < self.min_request_interval:
                wait_time = self.min_request_interval - elapsed
                logger.debug(
                    f'Enforcing min interval: waiting {wait_time:.3f}s')
                await asyncio.sleep(wait_time)
                now = time.time()  # 重新取时间，避免后面的计算用过期值。

        # 2. Check requests per second limit
        async with self._lock:
            # Clean up expired request records (older than 1 second)
            # 中文学习注释：1 秒滑动窗口：清理 1 秒前的旧记录，只保留窗口内的请求。
            cutoff_time = now - 1.0
            while self._request_times and self._request_times[0] < cutoff_time:
                self._request_times.popleft()

            # If rate limit reached, wait until oldest request expires
            if len(self._request_times) >= self.max_requests_per_second:
                oldest_request = self._request_times[0]
                wait_time = 1.0 - (now
                                   - oldest_request) + 0.01  # Add 10ms margin
                if wait_time > 0:
                    logger.debug(
                        f'Rate limit reached ({self.max_requests_per_second} req/s): '
                        f'waiting {wait_time:.3f}s')
                    await asyncio.sleep(wait_time)
                    now = time.time()
                    # Clean up expired records
                    cutoff_time = now - 1.0
                    while self._request_times and self._request_times[
                            0] < cutoff_time:
                        self._request_times.popleft()

            # Record this request time
            self._request_times.append(now)
            self._last_request_time = now

    async def execute(self, func: Callable, *args, **kwargs):
        """
        Execute function call with rate limiting

        Args:
            func: Function to execute (can be sync or async)
            *args: Function arguments
            **kwargs: Function keyword arguments

        Returns:
            Function return value

        Example:
            >>> limiter = RateLimiter()
            >>> result = await limiter.execute(fetch_data, url='https://example.com')

        中文学习注释：
        便利方法：避免每次调用都写 async with。

        关键技巧：
        - asyncio.iscoroutinefunction：识别函数是否需要 await；
        - 同步函数走 run_in_executor：避免阻塞事件循环；
        - None executor：用默认 ThreadPoolExecutor，无需手动管理。
        """
        async with self:
            if asyncio.iscoroutinefunction(func):
                return await func(*args, **kwargs)
            else:
                # Execute sync function in thread pool
                loop = asyncio.get_event_loop()
                return await loop.run_in_executor(None, func, *args, **kwargs)

    def get_stats(self) -> dict:
        """
        Get rate limiter statistics

        Returns:
            Dictionary containing current state

        中文学习注释：
        返回当前限流器状态字典，用于监控/调试。

        _semaphore._value 访问私有属性：标准做法是用 sem.locked() 或自维护计数器，
        但 asyncio.Semaphore 没暴露剩余 slot 数，只能读 _value（实现细节，可能在 Python 升级后变）。
        """
        with self._lock:
            now = time.time()
            cutoff_time = now - 1.0
            recent_requests = sum(1 for t in self._request_times
                                  if t >= cutoff_time)

            return {
                'max_requests_per_second':
                self.max_requests_per_second,
                'min_request_interval':
                self.min_request_interval,
                'max_concurrent':
                self.max_concurrent,
                'recent_requests_count':
                recent_requests,
                'available_concurrent_slots':
                self._semaphore._value,
                'last_request_ago':
                now - self._last_request_time
                if self._last_request_time > 0 else None,
            }

    def reset(self):
        """Reset rate limiter state

        中文学习注释：清空所有时间记录，让限流器回到"刚初始化"状态。
        典型用法：测试场景 / 长时间空闲后重启服务。
        """
        with self._lock:
            self._request_times.clear()
            self._last_request_time = 0.0
            logger.info('RateLimiter reset')


class AdaptiveRateLimiter(RateLimiter):
    """
    Dynamically adjusts rate limits based on request success rate and error types.
    Automatically reduces request rate when rate limit errors are detected;
    Gradually recovers rate when requests are consistently successful.

    Args:
        initial_requests_per_second: Initial requests per second
        min_requests_per_second: Minimum requests per second
        max_requests_per_second: Maximum requests per second
        backoff_factor: Backoff factor during rate limiting (default 0.5, i.e., halve)
        recovery_factor: Recovery growth factor (default 1.2)
        error_threshold: Consecutive errors threshold to trigger rate reduction
        success_threshold: Consecutive successes threshold to trigger recovery

    中文学习注释：
    自适应速率限制器，模仿 TCP 拥塞控制（AIMD: Additive Increase / Multiplicative Decrease）。

    核心思想：
    1. 速率限流错误 → 立即减半（multiplicative decrease），快速避免 ban；
    2. 连续成功 N 次 → 缓慢增加（recovery_factor，默认 1.2x）；
    3. 连续非限流错误 N 次 → 也减半（保守策略，避免压垮 API）；
    4. 速率有上下限：min_rps <= current <= max_rps，防止失控。

    适用场景：
    - API 限流参数未文档化（试探性发现）；
    - 共享 API（限流额度被多端竞争）；
    - 时段性限流（如某些时段 API 更慢）。

    需要调用方主动调用 record_success / record_error 才能自适应：
    本类只提供"调整速率"的能力，不能自动检测错误（业务代码知道是不是限流错误）。
    """

    def __init__(
        self,
        initial_requests_per_second: int = 2,
        min_requests_per_second: int = 1,
        max_requests_per_second: int = 10,
        min_request_interval: float = 0.5,
        max_concurrent: int = 3,
        backoff_factor: float = 0.5,
        recovery_factor: float = 1.2,
        error_threshold: int = 3,
        success_threshold: int = 10,
    ):
        super().__init__(
            max_requests_per_second=initial_requests_per_second,
            min_request_interval=min_request_interval,
            max_concurrent=max_concurrent,
        )

        self._min_rps = min_requests_per_second
        self._max_rps = max_requests_per_second
        self._backoff_factor = backoff_factor
        self._recovery_factor = recovery_factor
        self._error_threshold = error_threshold
        self._success_threshold = success_threshold

        # 中文学习注释：连续成功/失败计数器，用于触发自适应调整。
        self._consecutive_errors = 0
        self._consecutive_successes = 0
        self._total_requests = 0
        self._total_errors = 0

        logger.info(
            f'AdaptiveRateLimiter initialized: {initial_requests_per_second} req/s '
            f'(range: {min_requests_per_second}-{max_requests_per_second})')

    def record_success(self):
        """Record successful request

        中文学习注释：
        记录成功，并在连续成功 N 次后尝试提升速率。

        关键设计：
        1. 任何成功都重置 consecutive_errors（避免之前的错误"记账"影响后续判断）；
        2. 达到 success_threshold 后才提升：避免每次成功都调整（抖动）；
        3. 提升后重置 successes 计数：要再积累 N 次才能继续提升（线性增长）。
        """
        with self._lock:
            self._total_requests += 1
            self._consecutive_successes += 1
            self._consecutive_errors = 0

            # Consecutive successes reached threshold, attempt to increase rate
            if self._consecutive_successes >= self._success_threshold:
                old_rps = self.max_requests_per_second
                new_rps = min(
                    round(old_rps * self._recovery_factor), self._max_rps)  # 用 round 避免转 int 时的截断。
                if new_rps > old_rps:
                    self.max_requests_per_second = new_rps
                    logger.info(
                        f'Rate limit increased: {old_rps} → {new_rps} req/s '
                        f'(after {self._consecutive_successes} successes)')
                self._consecutive_successes = 0

    def record_error(self, is_rate_limit_error: bool = False):
        """
        Record failed request

        Args:
            is_rate_limit_error: Whether this is a rate limit error

        中文学习注释：
        记录错误，按错误类型采取不同策略。

        策略对比：
        - 限流错误（is_rate_limit_error=True）：立即减半 + 增加 min_interval（更激进）；
        - 普通错误：累积到 threshold 才减半（更宽容）；
        - 这种区分是因为限流错误是"明确信号"，普通错误可能是网络抖动等噪音。

        min_interval 增加上限 2.0 秒：避免无限增大导致 API 调用变得异常缓慢。
        """
        with self._lock:
            self._total_requests += 1
            self._total_errors += 1
            self._consecutive_errors += 1
            self._consecutive_successes = 0

            # If rate limit error, immediately reduce rate
            if is_rate_limit_error:
                old_rps = self.max_requests_per_second
                new_rps = max(
                    int(old_rps * self._backoff_factor), self._min_rps)
                if new_rps < old_rps:
                    self.max_requests_per_second = new_rps
                    # Also increase minimum request interval
                    self.min_request_interval = min(
                        self.min_request_interval * 1.5, 2.0)  # 上限 2 秒：避免变得过慢。
                    logger.warning(
                        f'Rate limit error detected! Reducing rate: {old_rps} → {new_rps} req/s, '
                        f'min_interval → {self.min_request_interval:.2f}s')
                self._consecutive_errors = 0

            # Consecutive errors reached threshold, reduce rate
            elif self._consecutive_errors >= self._error_threshold:
                old_rps = self.max_requests_per_second
                new_rps = max(
                    int(old_rps * self._backoff_factor), self._min_rps)
                if new_rps < old_rps:
                    self.max_requests_per_second = new_rps
                    logger.warning(
                        f'Multiple errors detected! Reducing rate: {old_rps} → {new_rps} req/s '
                        f'(after {self._consecutive_errors} errors)')
                self._consecutive_errors = 0

    def get_stats(self) -> dict:
        """Get extended statistics

        中文学习注释：
        在父类 stats 基础上增加自适应专属指标（总请求/错误数、连续计数、当前速率）。
        super().get_stats 复用父类逻辑，避免重复访问 _request_times。
        """
        stats = super().get_stats()
        with self._lock:
            stats.update({
                'total_requests':
                self._total_requests,
                'total_errors':
                self._total_errors,
                'error_rate':
                self._total_errors / max(self._total_requests, 1),  # max 防除零。
                'consecutive_successes':
                self._consecutive_successes,
                'consecutive_errors':
                self._consecutive_errors,
                'current_requests_per_second':
                self.max_requests_per_second,
            })
        return stats
