# flake8: noqa
"""
中文学习注释（模块概览）：
本模块是 SerpApi 搜索引擎的具体实现，是 ms-agent search 子系统中的一种引擎。

为什么独立成模块：
- SerpApi 是付费的搜索 API 聚合层，通过它可以同时访问 Google/Bing/Baidu 多家搜索；
- 把 SerpApi 特定的请求/响应格式封装在此，让上层 SearchEngine 接口保持引擎无关；
- 与 exa、arxiv 并列为不同搜索"流派"的实现：通用 web 搜索（serpapi）、AI 友好搜索（exa）、学术搜索（arxiv）。

架构意义：
- 在搜索流水线中位于：SearchEngine（抽象基类）→ SerpApiSearch（本模块实现）；
- 作为"通用 web 搜索"的代表，覆盖大多数实时信息查询场景；
- 通过 provider 参数支持多家搜索引擎，简化用户在不同地区/语言下的接入。
"""
import os
from typing import TYPE_CHECKING

from ms_agent.tools.search.search_base import SearchEngine, SearchEngineType
from ms_agent.tools.search.serpapi.schema import (SerpApiSearchRequest,
                                                  SerpApiSearchResult)

if TYPE_CHECKING:
    from ms_agent.llm.utils import Tool


class SerpApiSearch(SearchEngine):
    """
    Search engine using SerpApi service.

    Best for: general web search via Google/Bing/Baidu, current events,
    news, and real-time information.

    中文学习注释：
    SerpApiSearch 封装 SerpApi 第三方服务的访问。

    设计要点：
    1. 通过 provider 字段（google/baidu/bing）选择具体引擎，避免为每种引擎写独立类；
    2. API key 优先从参数获取，缺省时回退到环境变量 SERPAPI_API_KEY，方便部署；
    3. engine_type 类属性用于注册到 SearchEngine 工厂，实现"按名称选择引擎"的能力；
    4. 实现 SearchEngine 抽象接口（search、get_tool_definition、build_request_from_args），
       让 LLM 通过统一的 Tool 协议调用。
    """

    engine_type = SearchEngineType.SERPAPI

    def __init__(self, api_key: str = None, provider: str = None):

        api_key = api_key or os.getenv('SERPAPI_API_KEY')  # 参数优先，环境变量兜底，便于本地与 CI 双场景使用。
        assert api_key, 'SERPAPI_API_KEY must be set either as an argument or as an environment variable'

        self.provider = (provider or 'google').lower()  # 默认 google：覆盖最广，规范化为小写避免大小写匹配问题。
        self.client = self._get_search_client(
            provider=self.provider, api_key=api_key)  # 构造期就建立 client，避免每次 search 重复创建。

    def search(self,
               search_request: SerpApiSearchRequest) -> SerpApiSearchResult:
        """
        Perform a search using SerpApi and return the results.

        Args:
            search_request: A SearchRequest object containing search parameters

        Returns:
            SearchResult: The search results

        中文学习注释：
        本方法是搜索的核心入口，关键步骤：
        1. 把请求对象序列化为字典，更新到 client 的 params_dict（SerpApi SDK 的 inplace 机制）；
        2. get_dict() 同步发起 HTTP 请求并返回原始 JSON；
        3. 用 SerpApiSearchResult 包裹响应，保留原始 query 与 arguments 便于上游调试与缓存键计算；
        4. 任何异常包装为 RuntimeError 并附带原始异常作为 cause，避免裸异常向上传播。
        """
        search_args = search_request.to_dict()

        try:
            self.client.params_dict.update(search_args)  # 直接 update：SerpApi SDK 是有状态的，参数累积更新。
            response = self.client.get_dict()
            search_result = SerpApiSearchResult(
                provider=self.provider,
                query=search_request.query,
                arguments=search_args,
                response=response)
        except Exception as e:
            raise RuntimeError(f'Failed to perform search: {e}') from e  # from e 保留异常链，便于调试。

        return search_result

    @classmethod
    def get_tool_definition(cls, server_name: str = 'web_search') -> 'Tool':
        """Return the tool definition for SerpApi search engine.

        中文学习注释：
        生成给 LLM 的工具描述。这是 Function Calling 协议中"工具自描述"的关键：
        - description 用自然语言告诉 LLM"什么时候用这个工具"；
        - parameters 用 JSON Schema 定义参数形态，LLM 据此生成参数；
        - 描述中明确支持 Google 操作符（quotes、OR、-term、before/after），引导 LLM 写出更精确的查询。
        """
        from ms_agent.llm.utils import Tool
        return Tool(
            tool_name=cls.get_tool_name(),
            server_name=server_name,
            description=(
                'Search the web using Google/Bing/Baidu via SerpApi. '
                'Default provider is Google. '
                'Best for: general web search, current events, news, '
                'real-time information, and location-specific results. '
                'Supports Google search operators.'),
            parameters={
                'type': 'object',
                'properties': {
                    'query': {
                        'type':
                        'string',
                        'description':
                        ('Google-style search query. Use operators as needed: '
                         'quotes for exact phrases ("..."), OR, -term to exclude. '
                         'Date limits: before:YYYY-MM-DD, after:YYYY-MM-DD.'),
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
                    'location': {
                        'type':
                        'string',
                        'description':
                        ('Geographic location filter. Default is null'),
                    },
                },
                'required': ['query'],
            },
        )

    @classmethod
    def build_request_from_args(cls, **kwargs) -> SerpApiSearchRequest:
        """Build SerpApiSearchRequest from tool call arguments.

        中文学习注释：
        把 LLM 通过工具调用传来的散参数（dict）转换为强类型请求对象。
        这一步是"协议边界"：dict 入，类型化对象出，后续代码就可以在类型检查保护下编写。
        """
        return SerpApiSearchRequest(
            query=kwargs['query'],  # query 必填，没有就直接 KeyError，及早暴露问题。
            num_results=kwargs.get('num_results', 5),  # 默认 5 条：平衡上下文成本与覆盖度。
            location=kwargs.get('location'),
        )

    @staticmethod
    def _get_search_client(provider: str = None, api_key: str = None):
        """
        Get a search client based on the provider.

        Args:
            api_key: The API key for SerpApi
            provider: The search provider to use ('google', 'baidu', 'bing')

        Returns:
            A SerpApi instance for the specified provider

        Raises:
            ValueError: If an unsupported provider is specified

        中文学习注释：
        延迟导入 + 工厂模式：
        - 在函数体内 import：避免在模块顶层引入 serpapi 依赖（可选依赖，未安装也能 import 本模块）；
        - 按 provider 字符串分发到不同的 client 类，是简单的工厂模式实现；
        - 不支持的 provider 显式抛 ValueError，比静默失败更好。
        """
        from serpapi import BaiduSearch, BingSearch, GoogleSearch

        if provider == 'google':
            return GoogleSearch(params_dict={'api_key': api_key})
        elif provider == 'baidu':
            return BaiduSearch(params_dict={'api_key': api_key})
        elif provider == 'bing':
            return BingSearch(params_dict={'api_key': api_key})
        else:
            raise ValueError(
                f"Unsupported search provider: {provider}. Supported providers are: 'google', 'baidu', 'bing'"
            )
