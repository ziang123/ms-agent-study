# flake8: noqa
"""
中文学习注释（模块概览）：
本模块定义 SerpApi 搜索引擎的请求与响应数据模型。

为什么独立成模块：
- 把 SerpApi 特有的字段（如 location、organic_results）封装在专用 schema；
- 与统一基类 SearchRequest/SearchResult 配合，让上层代码不关心引擎差异；
- 便于按 provider（google/bing/baidu）做不同的结果解析。

架构意义：
- 在 tools/search/serpapi 子包中是数据契约；
- _process_results 把 SerpApi 原生格式归一化为 BaseResult，让下游 RAG 流程统一处理。
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ms_agent.tools.search.search_base import (BaseResult, SearchRequest,
                                               SearchResponse, SearchResult)


class SerpApiSearchRequest(SearchRequest):
    """
    A class representing a search request to SerpApi.

    中文学习注释：
    继承基类 SearchRequest，加上 SerpApi 特有的 location 字段。
    location 用于地理位置相关搜索（如"找附近餐厅"），格式 "City,State"。
    """

    def __init__(self,
                 query: str,
                 num_results: Optional[int] = 5,
                 location: Optional[str] = None,
                 **kwargs: Any):
        """
        Initialize SerpApiSearchRequest with search parameters.

        Args:
            query: The search query string
            num_results: Number of results to return, default is 5
            location: Search location, e.g., 'Austin,Texas'
        """
        super().__init__(query=query, num_results=num_results, **kwargs)
        self.location = location

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert the request parameters to a dictionary.

        Returns:
            Dict[str, Any]: The parameters as a dictionary

        中文学习注释：
        转成 SerpApi 期望的参数名（q/num/location）。
        SerpApi 用 q（不是 query）、num（不是 num_results），所以这里做映射。
        """
        return {
            'q': self.query,
            'num': self.num_results,
            'location': self.location
        }


class SerpApiSearchResult(SearchResult):
    """SerpApi search result implementation.

    中文学习注释：
    SerpApi 的结果包装：把原始 organic_results 归一化为 BaseResult 列表。

    字段含义：
    - provider：底层搜索提供商（google/bing/baidu），决定如何解析；
    - response：归一化后的 SearchResponse（基类字段）。

    设计取舍：
    - 仅在构造期归一化一次（self.response = self._process_results()），后续访问零开销；
    - 不支持的 provider 抛 NotImplementedError，让上层显式处理。
    """

    def __init__(self,
                 provider: str,
                 query: str,
                 arguments: Dict[str, Any] = None,
                 response: Dict[str, Any] = None):
        """
        Initialize SerpApiSearchResult.

        Args:
            provider: The search provider used for the search
            query: The original search query string
            arguments: The arguments used for the search
            response: The raw results returned by the search
        """
        self.provider = provider
        super().__init__(query, arguments, response)
        # 中文学习注释：构造期立即归一化，避免每次访问都重新解析
        self.response = self._process_results()

    def _process_results(self) -> SearchResponse:
        """
        Process the raw results into a standardized format.

        Returns:
            SearchResponse: Processed search results

        中文学习注释：
        归一化逻辑：
        1. 检查 organic_results 是否存在；
        2. 按 provider 选择解析方式（目前 google/bing/baidu 三家共用同一格式）；
        3. 把每条结果映射为 BaseResult（统一字段：url/id/title/highlights/...）；
        4. 不支持的 provider 抛 NotImplementedError。

        为什么用 print 而非 logger：
        历史代码遗留，未来可改为 logger 统一处理；目前不影响功能。
        """
        if not self.response or not self.response.get('organic_results'):
            print('***Warning: No search results found.')
            return SearchResponse(results=[])

        processed = []
        if self.provider.lower() in ['google', 'bing', 'baidu']:
            # Extract organic results
            # 中文学习注释：organic_results 是 SerpApi 的标准字段，三家提供商都遵循
            organic_results: List[Dict[str, Any]] = self.response.get(
                'organic_results', [])
            for res in organic_results:
                processed.append(
                    BaseResult(
                        url=res.get('link'),
                        id=res.get('link'),  # 用 link 同时作为 id：SerpApi 没单独 id 字段
                        title=res.get('title'),
                        highlights=res.get('snippet_highlighted_words'),
                        highlight_scores=None,
                        summary=None,
                        markdown=None))
        else:
            raise NotImplementedError(
                f"Provider '{self.provider}' is not supported yet.")

        return SearchResponse(results=processed)
