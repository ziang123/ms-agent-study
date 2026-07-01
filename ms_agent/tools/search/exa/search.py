# flake8: noqa
"""
中文学习注释（模块概览）：
本模块封装 Exa.ai 搜索引擎的调用，是 SearchEngine 子系统的具体实现之一。

为什么独立成模块：
- Exa 提供基于神经搜索的语义检索（区别于 Google 关键词），适合"找语义相关而非字面匹配"；
- 把"API 调用 + 工具定义 + 请求构建"集中在 ExaSearch 类；
- 通过 SearchEngine 基类统一接口，让上层无需感知引擎差异。

架构意义：
- 在 tools/search/exa 子包中是核心调用类；
- 与 SchemaParser 配合：ExaSearchRequest/Result 处理数据契约，本模块处理 API 调用；
- get_tool_definition：把 Exa 暴露为 LLM 可调用 tool。
"""
import os
from typing import TYPE_CHECKING

from exa_py import Exa
from ms_agent.tools.search.exa.schema import ExaSearchRequest, ExaSearchResult
from ms_agent.tools.search.search_base import SearchEngine, SearchEngineType

if TYPE_CHECKING:
    from ms_agent.llm.utils import Tool


class ExaSearch(SearchEngine):
    """
    Search engine using Exa API.

    Best for: semantic understanding, finding similar content,
    recent web pages with date filtering.

    中文学习注释：
    Exa 是基于神经搜索的引擎，特别擅长：
    1. 语义理解：找"概念相似"而非"关键词匹配"的页面；
    2. 相似内容发现：给定一个 URL 找类似的；
    3. 时间筛选：按发布日期过滤。

    与 SerpApi（基于 Google）的区别：
    - SerpApi 是关键词匹配：直接转发到 Google；
    - Exa 是语义匹配：理解 query 含义后召回相关内容。

    选择策略：
    - 学术搜索 / 长尾问题 → Exa；
    - 通用 web 搜索 / 新闻 → SerpApi；
    - 学术论文 → arxiv。
    """

    engine_type = SearchEngineType.EXA

    def __init__(self, api_key: str = None):
        """初始化 Exa 客户端。

        中文学习注释：
        api_key 优先级：参数 > 环境变量 EXA_API_KEY；
        assert 早 fail：避免运行时调用才发现没 key。
        """

        api_key = api_key or os.getenv('EXA_API_KEY')
        assert api_key, 'EXA_API_KEY must be set either as an argument or as an environment variable'

        self.client = Exa(api_key=api_key)

    def search(self, search_request: ExaSearchRequest) -> ExaSearchResult:
        """
        Perform a search using the Exa API with the provided search request parameters.

        :param search_request: An instance of ExaSearchRequest containing search parameters.
        :return: An instance of ExaSearchResult containing the search results.

        中文学习注释：
        薄封装：调 Exa SDK 的 search_and_contents 拿带正文的搜索结果。

        异常包装：把 SDK 异常统一转 RuntimeError，让上层捕获时不必依赖 exa_py。
        from e 保留原始异常链，便于排查。
        """
        search_args: dict = search_request.to_dict()
        search_result: ExaSearchResult = ExaSearchResult(
            query=search_request.query,
            arguments=search_args,
        )
        try:
            search_result.response = self.client.search_and_contents(
                **search_args)
        except Exception as e:
            raise RuntimeError(f'Failed to perform search: {e}') from e

        return search_result

    @classmethod
    def get_tool_definition(cls, server_name: str = 'web_search') -> 'Tool':
        """Return the tool definition for Exa search engine.

        中文学习注释：
        把 Exa 搜索暴露为 LLM 可调用 tool 的 schema 定义。

        参数设计要点：
        - num_results：1-10 范围限制（Exa API 限制），避免 LLM 传超大值；
        - type=auto/neural/keyword：让 LLM 按场景选择搜索模式；
        - 时间过滤可选：YYYY-MM-DD 格式约束 LLM 输入。
        """
        from ms_agent.llm.utils import Tool
        return Tool(
            tool_name=cls.get_tool_name(),
            server_name=server_name,
            description=(
                'Search the web using Exa neural search engine. '
                'Best for: semantic understanding, finding relevant content, '
                'recent web pages with date filtering. '
                'Supports neural search (meaning-based) and keyword search.'),
            parameters={
                'type': 'object',
                'properties': {
                    'query': {
                        'type':
                        'string',
                        'description':
                        ('The search query. For neural search, use natural language '
                         'descriptions. For keyword search, use Google-style queries.'
                         ),
                    },
                    'num_results': {
                        'type':
                        'integer',
                        'minimum':
                        1,
                        'maximum':
                        10,
                        'description':
                        'Number of results to return. Default is 5.',
                    },
                    'type': {
                        'type':
                        'string',
                        'enum': ['auto', 'neural', 'keyword'],
                        'description':
                        ('Search type. "neural" for semantic similarity, '
                         '"keyword" for exact matching, "auto" to let Exa decide. '
                         'Default is "auto".'),
                    },
                    'start_published_date': {
                        'type':
                        'string',
                        'description':
                        ('Filter results published on/after this date. '
                         'Format: YYYY-MM-DD (e.g., "2024-01-01").'),
                    },
                    'end_published_date': {
                        'type':
                        'string',
                        'description':
                        ('Filter results published on/before this date. '
                         'Format: YYYY-MM-DD (e.g., "2024-12-31").'),
                    },
                },
                'required': ['query'],
            },
        )

    @classmethod
    def build_request_from_args(cls, **kwargs) -> ExaSearchRequest:
        """Build ExaSearchRequest from tool call arguments.

        中文学习注释：
        把 LLM 工具调用的 dict 参数转为 ExaSearchRequest 对象。

        text=False：不要求 Exa 返回页面正文（节省带宽，正文按需另取）。
        type 默认 auto：让 Exa 自己决定用 neural 还是 keyword。
        """
        return ExaSearchRequest(
            query=kwargs['query'],
            num_results=kwargs.get('num_results', 5),
            type=kwargs.get('type', 'auto'),
            text=False,
            start_published_date=kwargs.get('start_published_date'),
            end_published_date=kwargs.get('end_published_date'),
        )
