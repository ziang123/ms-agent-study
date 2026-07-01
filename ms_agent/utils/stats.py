# Copyright (c) Alibaba, Inc. and its affiliates.
"""
中文学习注释（模块概览）：
本模块提供 agent 运行时的统计指标记录与汇总：token 用量、API 调用数、耗时。

为什么独立成模块：
- ms-agent 长时间运行时需要记录"用了多少 token / 调了多少次 API / 花了多长时间"；
- 跨多个 agent / workflow 的统计指标必须有统一格式（便于汇总和对比）；
- 把"加锁 / 写盘 / 时间格式化"集中处理，让业务代码只关心"提交统计记录"。

架构意义：
- 在 ms-agent 中是"运维与成本审计"的基础设施；
- 配合 LLMAgent 的 timing 装饰器：自动记录每次 step / iteration 的指标；
- 通过 asyncio.Lock 保证并发写入安全（多个 agent 可能同时写同一文件）。
"""
import asyncio
import os
import time
from datetime import datetime
from typing import Any, Dict, Iterable, Optional

import json
from ms_agent.llm.utils import Message

from .logger import get_logger

logger = get_logger()

# 文件路径 → asyncio.Lock 的注册表
# 中文学习注释：每个 stats 文件一把锁，避免多个 task 并发写同一文件破坏 JSON 完整性
# 不同文件之间无竞争，所以按路径分锁而非全局锁
_STATS_LOCKS: Dict[str, asyncio.Lock] = {}


def _get_lock(path: str) -> asyncio.Lock:
    """获取（必要时创建）某文件的 asyncio Lock。

    中文学习注释：
    懒创建：第一次访问某 path 时才建锁，避免预创建无意义的锁。
    用 get + None 检查而非 setdefault：因为创建 Lock 有开销（即使不用），按需创建更经济。
    """
    lock = _STATS_LOCKS.get(path)
    if lock is None:
        lock = asyncio.Lock()
        _STATS_LOCKS[path] = lock
    return lock


def get_stats_path(config: Any,
                   default_filename: str = 'workflow_stats.json') -> str:
    """根据 config 推断 stats 文件路径。

    中文学习注释：
    路径解析优先级：
    1. config.stats_file 是绝对路径 → 直接用；
    2. config.stats_file 是相对路径 → 拼到 output_dir 下；
    3. 没传 stats_file → 用 output_dir + default_filename。

    设计动机：用户既可全局指定单一 stats 文件（绝对路径），
    也可让每个 agent 在自己 output_dir 下独立记录（相对/默认）。
    """
    stats_file = getattr(config, 'stats_file', None)
    output_dir = getattr(config, 'output_dir', './output')
    if stats_file:
        if os.path.isabs(stats_file):
            return stats_file
        return os.path.join(output_dir, stats_file)
    return os.path.join(output_dir, default_filename)


def summarize_usage(messages: Optional[Iterable[Message]]) -> Dict[str, int]:
    """汇总消息列表中的 token 用量。

    中文学习注释：
    遍历所有 assistant 消息累加 token 字段。
    用 getattr(... , 0) or 0 双重兜底：字段不存在或值为 None 都当 0 处理。

    返回字段含义：
    - prompt_tokens：发给 LLM 的输入 token 数（含 system + history）；
    - completion_tokens：LLM 生成的输出 token 数；
    - total_tokens：两者之和（成本估算用）；
    - cached_tokens：命中 prompt cache 的 token 数（成本极低，统计用于评估缓存效果）；
    - cache_creation_input_tokens：写入 cache 的 token 数（一次性成本）；
    - api_calls：调用次数（含重试，用于估算 RPS）。

    只统计 assistant 角色：因为 user/system 消息没有 token 字段（那是 LLM 响应回带的统计）。
    """
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    cache_creation_input_tokens = 0
    api_calls = 0
    if messages:
        for msg in messages:
            if getattr(msg, 'role', None) != 'assistant':
                continue
            prompt_tokens += int(getattr(msg, 'prompt_tokens', 0) or 0)
            completion_tokens += int(getattr(msg, 'completion_tokens', 0) or 0)
            cached_tokens += int(getattr(msg, 'cached_tokens', 0) or 0)
            cache_creation_input_tokens += int(
                getattr(msg, 'cache_creation_input_tokens', 0) or 0)
            api_calls += int(getattr(msg, 'api_calls', 0) or 0)
    return {
        'prompt_tokens': prompt_tokens,
        'completion_tokens': completion_tokens,
        'total_tokens': prompt_tokens + completion_tokens,
        'cached_tokens': cached_tokens,
        'cache_creation_input_tokens': cache_creation_input_tokens,
        'api_calls': api_calls,
    }


async def append_stats(path: str, record: Dict[str, Any]) -> None:
    """以追加方式写入一条 stats 记录到 JSON 文件。

    中文学习注释：
    并发安全的文件追加：
    1. 拿文件级 Lock（避免并发写破坏 JSON）；
    2. 读现有数据 → 追加 → 写回（标准的 read-modify-write）；
    3. 损坏的 JSON 自动重置（前进胜过卡住）。

    自动加 created_at：让每条记录都有时间戳，便于按时间分析。

    为什么不直接用 NDJSON（每行一个 JSON）：
    - 标准 JSON 数组更易被各种工具消费（如 jq, pandas）；
    - 文件级锁保证写入原子性，性能可接受；
    - 出问题时人也能直接读 JSON 排查。

    ensure_ascii=True：让中文转成 \\uxxxx，跨系统兼容性更好（即使文件传到 Windows 默认编码也能读）。
    """
    if not path:
        return
    lock = _get_lock(path)
    async with lock:
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        data: list = []
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f) or []
            except Exception as exc:
                # 中文学习注释：JSON 损坏时自动重置而非崩溃，避免一次坏数据导致所有后续记录都失败
                logger.warning(
                    f'Failed to read stats file {path}, resetting: {exc}')
                data = []
        if not isinstance(data, list):
            data = []

        record.setdefault('created_at', datetime.utcnow().isoformat())
        data.append(record)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=True, indent=2)


def build_timing_record(
        *,
        event: str,
        agent_tag: Optional[str],
        agent_type: Optional[str],
        started_at: str,
        ended_at: str,
        duration_s: float,
        status: str,
        usage: Optional[Dict[str, int]] = None,
        extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """构造标准格式的 timing 记录。

    中文学习注释：
    强制 keyword-only 参数（用 *）：避免位置参数顺序错误。

    标准字段：
    - event：什么事件（'agent_step' / 'tool_call' / 'workflow_run' 等）；
    - agent_tag/type：关联的 agent 标识；
    - started_at/ended_at/duration_s：时间相关；
    - status：'success' / 'failed' / 'cancelled'；
    - usage：token 用量字典（可选）；
    - extra：业务自定义字段（任意）。

    duration_s 取 6 位小数：兼顾精度（微秒级）和文件大小。
    """
    record = {
        'event': event,
        'agent_tag': agent_tag,
        'agent_type': agent_type,
        'started_at': started_at,
        'ended_at': ended_at,
        'duration_s': round(duration_s, 6),
        'status': status,
        'usage': usage or {},
    }
    if extra:
        record.update(extra)
    return record


def now_iso() -> str:
    """返回当前 UTC 时间的 ISO8601 字符串。

    中文学习注释：用 utcnow 而非 now：避免不同时区机器统计无法对齐。
    ISO 格式跨语言通用，便于后续解析 / 排序。
    """
    return datetime.utcnow().isoformat()


def monotonic() -> float:
    """单调时钟，用于测量耗时（不受系统时间调整影响）。

    中文学习注释：
    time.monotonic 比 time.time 更适合算 duration：
    - time.time 可能被 NTP 调整或用户手动改；
    - monotonic 保证单调递增，适合 duration = end - start 的场景。
    """
    return time.monotonic()
