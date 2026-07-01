# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块是 web 搜索能力的"capability wrapper"，把 ms_agent.tools.search 下的多种引擎包装成统一的 Capability。

为什么独立成模块：
- ms-agent 的 tools 层是底层搜索实现（exa/serpapi/arxiv 等），capability 层是给 LLM 暴露的统一接口；
- 通过 CapabilityDescriptor 声明 input/output schema，让 LLM 通过工具调用直接使用搜索；
- 屏蔽各引擎的差异：fetch_content 等参数在所有引擎下行为一致。

架构意义：
- 在 ms-agent 的 capability 注册流程中被调用：register_all(registry) 把搜索能力挂入 LLM 的工具表；
- 通过模块级缓存 _engines 实现"按引擎类型懒加载 + 复用"，避免重复初始化；
- 桥接 sync 与 async：底层 SearchEngine.search 是同步的，用 run_in_executor 转 async，避免阻塞事件循环。
"""
import asyncio
import logging
from typing import Any

from ms_agent.capabilities.descriptor import CapabilityDescriptor
from ms_agent.capabilities.registry import CapabilityRegistry

logger = logging.getLogger(__name__)

# 模块级缓存：每个引擎类型只创建一次实例，跨多次调用复用
# 中文学习注释：避免每次搜索都重建引擎（典型引擎初始化要建 HTTP session、读环境变量等，开销不小）
_engines: dict[str, Any] = {}
# 内容抓取器（Jina Reader）的全局单例：同样为了避免重复初始化
_fetcher: Any = None


def _get_engine(engine_type: str) -> Any:
    """Return a cached :class:`SearchEngine` instance for *engine_type*.

    中文学习注释：
    懒加载模式：第一次访问某引擎类型时才 import + 实例化，后续命中缓存。
    把 import 放函数内是为了避免模块导入期触发 tools 层的连锁 import（潜在循环依赖与启动慢）。
    """
    if engine_type not in _engines:
        from ms_agent.tools.search.websearch_tool import get_search_engine
        _engines[engine_type] = get_search_engine(engine_type)
    return _engines[engine_type]


def _get_fetcher() -> Any:
    """Return a cached :class:`ContentFetcher` (Jina Reader).

    中文学习注释：
    Jina Reader 用于把 URL 转成纯文本（绕过 JS 渲染问题）。
    全局单例：fetcher 内部通常持有 HTTP client，复用减少连接开销。
    """
    global _fetcher
    if _fetcher is None:
        from ms_agent.tools.search.websearch_tool import get_content_fetcher
        _fetcher = get_content_fetcher('jina_reader')
    return _fetcher


# CapabilityDescriptor：向 LLM 暴露搜索能力的"招牌"（含名称、版本、参数 schema、输出 schema）
# 中文学习注释：
# - granularity='tool'：表示这是一个原子工具（区别于 'component' 这种聚合能力）；
# - input_schema 是 JSON Schema 格式：LLM 框架据此生成函数签名给模型；
# - tags 用于 capability 检索，支持模糊查询；
# - estimated_duration 让上层 UI 提示用户预期等待时间。
WEB_SEARCH_DESCRIPTOR = CapabilityDescriptor(
    name='web_search',
    version='0.1.0',
    granularity='tool',
    summary=('Search the web using multiple engines (exa, serpapi, arxiv) '
             'and optionally fetch full page content.'),
    description=(
        'Performs a web search and returns structured results including '
        'title, URL, and summary for each hit.  Supports exa, serpapi, '
        'and arxiv backends.  Set fetch_content=true to additionally '
        'retrieve and return page text (truncated to 10 000 chars).'),
    input_schema={
        'type': 'object',
        'properties': {
            'query': {
                'type': 'string',
                'description': 'The search query',
            },
            'num_results': {
                'type': 'integer',
                'description': 'Number of results to return (default: 5)',
                'default': 5,
            },
            'engine_type': {
                'type':
                'string',
                'description':
                ("Search engine to use: 'exa', 'serpapi', or 'arxiv' "
                 "(default: 'arxiv')"),
                'default':
                'arxiv',
            },
            'fetch_content': {
                'type':
                'boolean',
                'description':
                ('Whether to fetch full page content for each result '
                 '(default: false)'),
                'default':
                False,
            },
        },
        'required': ['query'],
    },
    output_schema={
        'type': 'object',
        'properties': {
            'status': {
                'type': 'string'
            },
            'query': {
                'type': 'string'
            },
            'engine': {
                'type': 'string'
            },
            'count': {
                'type': 'integer'
            },
            'results': {
                'type': 'array'
            },
        },
    },
    tags=['search', 'web', 'research'],
    estimated_duration='seconds',
)


async def _handle_web_search(args: dict[str, Any],
                             **kwargs: Any) -> dict[str, Any]:
    """Execute a web search and return structured results.

    中文学习注释：
    capability 处理函数：被注册到 CapabilityRegistry 后，由 LLM 工具调用框架在用户触发时调用。

    流程分解：
    1. 参数校验：query 必填，其余有默认值；
    2. 引擎初始化（带 try/except，失败不抛异常而是返回 error dict，避免破坏 LLM 调用循环）；
    3. 构造请求对象：用引擎类的 build_request_from_args（多态 + 类方法，避免硬编码字段）；
    4. 同步搜索 → 用 run_in_executor 转异步，避免阻塞事件循环；
    5. 结果归一化：把不同引擎的结果统一映射成 title/url/summary 三元组；
    6. 可选内容抓取：fetch_content=true 时用 Jina Reader 拉每个 URL 的全文（截断 10000 字防爆）。

    错误处理设计：
    - 全程 try/except 把异常包装为 error dict 返回，而非让异常抛到 LLM 循环；
    - 这是 capability 层的约定：LLM 工具调用应"总是返回结构化结果"，便于模型自我修正。
    """
    query = (args.get('query') or '').strip()
    if not query:
        # 早返回：query 为空直接报错，避免无意义的下游调用
        return {'error': 'query is required'}

    num_results: int = args.get('num_results', 5)
    engine_type: str = args.get('engine_type', 'arxiv')
    fetch_content: bool = args.get('fetch_content', False)

    # Initialise search engine
    # 引擎初始化失败常见原因：API key 缺失、网络不通；包装为 error 让 LLM 看见
    try:
        engine = _get_engine(engine_type)
    except Exception as exc:
        return {
            'error':
            f'Failed to initialise search engine {engine_type!r}: {exc}'
        }

    # Build request via the engine's class method
    # 中文学习注释：用 type(engine) 拿类对象再调类方法，避免在本函数硬编码每个引擎的请求字段
    engine_cls = type(engine)
    try:
        search_request = engine_cls.build_request_from_args(
            query=query,
            num_results=num_results,
        )
    except Exception as exc:
        return {'error': f'Failed to build search request: {exc}'}

    # SearchEngine.search() is synchronous -- run in executor
    # 关键设计：底层 search 是 sync 调用（HTTP request），不能阻塞 asyncio 事件循环
    # 用默认 executor（线程池）跑，对调用方表现为 async
    loop = asyncio.get_event_loop()
    try:
        search_result = await loop.run_in_executor(
            None,
            engine.search,
            search_request,
        )
    except Exception as exc:
        return {'error': f'Search failed: {exc}'}

    # Normalise results
    # 不同引擎返回字段不同，统一为 title/url/summary 三元组，避免 LLM 看到杂乱字段
    raw_list = search_result.to_list() if search_result else []
    results: list[dict[str, Any]] = []
    for item in raw_list[:num_results]:
        results.append({
            'title': item.get('title', ''),
            'url': item.get('url', ''),
            'summary': item.get('summary', ''),
        })

    # Optional content fetching
    # 中文学习注释：fetch_content 是高耗时选项（每个 URL 一次 HTTP 请求），仅在确实需要全文时启用
    if fetch_content and results:
        fetcher = _get_fetcher()
        for item in results:
            url = item.get('url')
            if not url:
                continue
            try:
                content, _meta = await loop.run_in_executor(
                    None,
                    fetcher.fetch,
                    url,
                )
                # 截断到 10000 字符：避免单条结果爆 LLM context；具体阈值是经验值
                item['content'] = content[:10000] if content else ''
            except Exception:
                # 某个 URL 抓取失败不影响整体结果，仅本条 content 置空
                item['content'] = ''

    return {
        'status': 'ok',
        'query': query,
        'engine': engine_type,
        'count': len(results),
        'results': results,
    }


def register_all(registry: CapabilityRegistry, config: Any = None) -> None:
    """Register web search capabilities into the registry.

    中文学习注释：
    capability 模块的标准入口：被 capability 加载流水线（capabilities/__init__）扫描调用。
    所有 capability wrapper 都遵循 register_all(registry, config) 签名，让加载器无需关心实现细节。
    """
    registry.register(WEB_SEARCH_DESCRIPTOR, _handle_web_search)
