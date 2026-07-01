# Copyright (c) ModelScope Contributors. All rights reserved.
import logging
from typing import Any, Awaitable, Callable

from ms_agent.capabilities.descriptor import CapabilityDescriptor

logger = logging.getLogger(__name__)

Handler = Callable[..., Awaitable[dict[str, Any]]]


class CapabilityRegistry:
    """Central registry that maps capability descriptors to their handler functions.

    Capabilities are registered at three granularities (project / component / tool)
    and can be discovered by name, tag, or granularity.  ``invoke()`` dispatches to
    the handler, wrapping ms-agent internals behind a uniform async interface.

    中文学习注释：
    CapabilityRegistry 是 ms-agent "对外暴露能力" 的统一抽象层。
    它和 ToolManager 的差别在于：
    - ToolManager 是"对内供 LLM 使用"的工具索引；
    - CapabilityRegistry 是"对外打包成 MCP server / 第三方调用"的能力索引。

    数据组成：
    - _descriptors：能力的元信息（schema、tags、granularity）；
    - _handlers：能力的真实异步执行函数。
    两者按相同的 name 关联，便于通过 invoke(name, args) 调度。
    """

    def __init__(self) -> None:
        self._descriptors: dict[str, CapabilityDescriptor] = {}  # 注册表：name → CapabilityDescriptor。
        self._handlers: dict[str, Handler] = {}  # 处理函数表：name → async 函数；invoke 时按 name 查找。

    def register(self, descriptor: CapabilityDescriptor,
                 handler: Handler) -> None:
        """注册一个能力。

        中文学习注释：
        同名能力允许覆盖：仅记录 warning 但不抛错。
        典型用途：项目级 capability 加载晚于内置 capability，可通过覆盖进行扩展。
        """
        if descriptor.name in self._descriptors:
            logger.warning('Overwriting capability %s', descriptor.name)
        self._descriptors[descriptor.name] = descriptor
        self._handlers[descriptor.name] = handler

    def list_all(self) -> list[CapabilityDescriptor]:
        """列出全部能力描述符；常被 mcp_server.py 用来枚举要注册的 MCP 工具。"""
        return list(self._descriptors.values())

    def get(self, name: str) -> CapabilityDescriptor | None:
        """按名称查询单个 descriptor，未注册时返回 None。"""
        return self._descriptors.get(name)

    def discover(
        self,
        *,
        granularity: str | list[str] | None = None,
        tags: list[str] | None = None,
        query: str | None = None,
    ) -> list[CapabilityDescriptor]:
        """Filter capabilities by granularity, tags, or free-text query.

        中文学习注释：
        三种过滤维度可叠加：
        1. granularity：粒度（project / component / tool），用于按业务范围筛选；
        2. tags：标签，用于按主题（research / filesystem / web）筛选；
        3. query：模糊匹配能力名/描述/详情，便于自然语言搜索。
        """
        results = self.list_all()

        if granularity is not None:
            # 支持单值或列表，统一为列表后用集合判断。
            levels = [granularity] if isinstance(granularity,
                                                 str) else granularity
            results = [c for c in results if c.granularity in levels]

        if tags:
            # tags 取交集：能力的 tags 与查询 tags 至少有一个相同即命中。
            tag_set = set(tags)
            results = [c for c in results if tag_set & set(c.tags)]

        if query:
            # 模糊查询：名称、摘要、详细描述任一字段命中即可。
            q = query.lower()
            results = [
                c for c in results if q in c.name.lower()
                or q in c.summary.lower() or q in c.description.lower()
            ]

        return results

    async def invoke(self, name: str, args: dict[str, Any],
                     **kwargs: Any) -> dict[str, Any]:
        """Invoke a registered capability by name.

        中文学习注释：
        调度入口与降级策略：
        - 未注册：返回 {error: ...}，避免抛错；
        - 处理函数异常：捕获后返回 {error: str(e)}，并记录完整堆栈。

        这种"错误转字典"策略与 MCP server 的契约一致，
        因此 _build_handler 在 mcp_server.py 中可以直接 json.dumps 上报。
        """
        if name not in self._handlers:
            return {'error': f'Unknown capability: {name}'}
        handler = self._handlers[name]
        try:
            return await handler(args, **kwargs)
        except Exception as e:
            logger.exception('Capability %s failed', name)
            return {'error': str(e)}
