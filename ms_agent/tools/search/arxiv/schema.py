# flake8: noqa
"""
中文学习注释（模块概览）：
本模块定义 ArXiv 搜索引擎的请求/响应数据结构，是 arxiv 引擎与上层之间的协议层。

为什么独立成模块：
- ArXiv 是学术论文专用搜索源，与通用 web 搜索差异显著（基于元数据匹配，无全文索引）；
- 需要专门的字段（categories、date_from/to、SortCriterion 等）反映学术搜索的特点；
- 把"字符串排序参数 → arxiv SDK 枚举"的转换集中在此，避免上层重复处理。

架构意义：
- 与 ExaSearchRequest/SerpApiSearchRequest 并列，构成"按引擎分目录"的 schema 组织模式；
- 继承 SearchRequest/SearchResult 实现统一接口，但保留 ArXiv 特有的数据展示（authors、categories、arxiv_id）；
- 当结果为空时，给出明确的提示——告诉用户 arxiv 不擅长某些查询，建议切换到 Exa/SerpApi。
"""
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Optional

import arxiv
import json
from arxiv import SortCriterion, SortOrder
from ms_agent.tools.search.search_base import (BaseResult, SearchRequest,
                                               SearchResponse, SearchResult)
from ms_agent.utils.logger import get_logger

logger = get_logger()


class ArxivSearchRequest(SearchRequest):
    """
    A class representing a search request to ArXiv.

    中文学习注释：
    ArXiv 搜索请求的实现，特色字段：
    1. sort_strategy：相关性 / 最近更新 / 提交时间——学术搜索常需按时间排序找最新论文；
    2. sort_order：升降序；
    3. categories：学科过滤（如 cs.AI、cs.LG），让搜索范围更精准；
    4. date_from/to：日期过滤（客户端实现，arxiv API 本身不支持）。

    设计要点：
    - 字符串与枚举互转：sort_strategy_map 让上层可以传 'relevance' 字符串，避免依赖 arxiv 枚举；
    - to_dict 返回的 key 用 max_results 而非 num_results：匹配 arxiv SDK 的参数名约定。
    """

    def __init__(self,
                 query: str = None,
                 num_results: Optional[int] = 10,
                 sort_strategy: SortCriterion = SortCriterion.Relevance,
                 sort_order: SortOrder = SortOrder.Descending,
                 categories: Optional[List[str]] = None,
                 date_from: Optional[str] = None,
                 date_to: Optional[str] = None,
                 **kwargs: Any):
        """
        Initialize ArxivSearchRequest with search parameters.

        Args:
            query: The search query string
            num_results: Number of results to return, default is 10
            sort_strategy: The strategy to sort results, default is relevance
            sort_order: The order of sorting, default is descending
            categories: Optional arXiv category filter list (e.g., ["cs.AI", "cs.LG"])
            date_from: Optional start date (YYYY-MM-DD), applied client-side
            date_to: Optional end date (YYYY-MM-DD), applied client-side
        """
        super().__init__(query=query, num_results=num_results, **kwargs)
        self.sort_strategy = sort_strategy
        self.sort_order = sort_order
        self.categories = categories
        self.date_from = date_from
        self.date_to = date_to
        # 字符串 → 枚举映射：让 LLM 工具调用可以传字符串而非依赖 arxiv 枚举值
        self.sort_strategy_map = {
            'relevance': SortCriterion.Relevance,
            'lastUpdatedDate': SortCriterion.LastUpdatedDate,
            'submittedDate': SortCriterion.SubmittedDate
        }
        self.sort_order_map = {
            'descending': SortOrder.Descending,
            'ascending': SortOrder.Ascending
        }

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert the request parameters to a dictionary.

        Returns:
            Dict[str, Any]: The parameters as a dictionary

        中文学习注释：
        惰性转换：只在 to_dict 时把字符串转成枚举（如果传入的是字符串）。
        这样允许上层灵活传字符串或枚举，避免在 __init__ 时强制转换。

        副作用：会修改 self.sort_strategy/self.sort_order——这是有意为之，避免重复转换；
        但调用方需注意 to_dict 不是纯函数。
        """
        if isinstance(self.sort_strategy, str) and self.sort_strategy_map.get(
                self.sort_strategy):
            self.sort_strategy = self.sort_strategy_map[self.sort_strategy]
        if isinstance(self.sort_order, str) and self.sort_order_map.get(
                self.sort_order):
            self.sort_order = self.sort_order_map[self.sort_order]

        return {
            'query': self.query,
            'max_results': self.num_results,  # arxiv SDK 用 max_results；这里把 num_results 改名以匹配。
            'sort_by': self.sort_strategy,
            'sort_order': self.sort_order
        }

    def to_json(self) -> Dict[str, Any]:
        """
        Convert the request parameters to a JSON string.

        Returns:
            Dict[str, Any]: The parameters as a JSON string

        中文学习注释：
        重写 to_json：基类版本用 to_dict 然后 json.dumps，但这里枚举不能直接序列化，
        所以手动取 .value 转字符串（如 SortCriterion.Relevance → 'relevance'）。
        """
        return json.dumps(
            {
                'query': self.query,
                'max_results': self.num_results,
                'sort_strategy': self.sort_strategy.value,
                'sort_order': self.sort_order.value
            },
            ensure_ascii=False)


class ArxivSearchResult(SearchResult):
    """ArXiv search result implementation.

    中文学习注释：
    ArXiv 搜索结果的封装，特色处理：
    1. raw_response：保留 arxiv SDK 的原始结果（生成器或列表），便于 to_list 时取额外字段；
    2. _process_results：把 arxiv.Result 转换为 BaseResult 列表，对接基类协议；
    3. _process_arguments：把含枚举的 arguments 序列化为 JSON 友好的形式（便于落盘）；
    4. to_list 重写：在基类字段之外补充学术专属字段（authors、categories、arxiv_id）。

    设计权衡：
    - 同时维护 raw_response 和 response：response 是标准化的 BaseResult 列表，raw_response 保留全部信息；
    - 这样既能与基类协议兼容（response.results），又能在 to_list 时输出更丰富的字段。
    """

    def __init__(self,
                 query: str,
                 arguments: Dict[str, Any] = None,
                 response: List['arxiv.Result'] = None):
        """
        Initialize ArxivSearchResult.

        Args:
            query: The original search query string
            arguments: The arguments used for the search
            response: The raw results returned by the search
        """
        super().__init__(query, arguments, response)
        self.raw_response = response  # 保留原始 arxiv.Result 列表，便于 to_list 时取扩展字段。
        self.arguments = self._process_arguments()  # 处理枚举参数，确保 arguments 可以 JSON 序列化。
        self.response = self._process_results()  # 转为标准 BaseResult 列表。

    def _process_results(self) -> SearchResponse:
        """
        Process the raw results into a standardized format.

        Returns:
            SearchResponse: Processed search results

        中文学习注释：
        把 arxiv.Result 列表转换为 BaseResult 列表的核心处理。

        关键步骤：
        1. 生成器→列表转换：arxiv SDK 返回生成器，多次遍历需要先物化为列表；
        2. 空结果给出友好提示：建议用户切换到 Exa/SerpApi（arxiv 元数据匹配能力有限）；
        3. url 字段优先用 pdf_url，回退到 entry_id；id 用 entry_id；
        4. highlights/markdown 设为 None：arxiv 不提供高亮和 Markdown 全文。
        """
        if isinstance(self.raw_response, Generator):
            self.raw_response = list(self.raw_response)  # 物化生成器：多次访问 raw_response 都需要列表语义。
        if self.raw_response is None:
            self.raw_response = []

        if not self.raw_response:
            # 空结果时输出提示：教育用户 arxiv 的局限性
            print(
                '***Warning: No search results found. This may happen because '
                'Arxiv\'s search functionality relies on precise metadata matching (e.g., title, '
                'author, abstract keywords) rather than the full-text indexing and complex '
                'ranking algorithms used by search engines like Google, or the semantic search '
                'capabilities of some neural search engines. The search query rewritten by the '
                'model may not align perfectly with Arxiv\'s metadata-driven engine. For a more '
                'robust and stable search experience, consider configuring an advanced search '
                'provider (such as Exa, SerpApi, etc.) in the `conf.yaml` file.'
            )
            return SearchResponse(results=[])

        processed = []
        for res in self.raw_response:
            if not isinstance(res, arxiv.Result):
                print(
                    f'***Warning: Result {res} is not an instance of arxiv.Result.'
                )
                continue  # 防御非预期类型：可能是用户从其他来源混入的数据，跳过避免 AttributeError。

            processed.append(
                BaseResult(
                    url=getattr(res, 'pdf_url', None)
                    or getattr(res, 'entry_id', None),  # PDF 链接更直接，回退到 entry_id 保证总有 URL。
                    id=getattr(res, 'entry_id', None),
                    title=getattr(res, 'title', None),
                    highlights=None,
                    highlight_scores=None,
                    summary=getattr(res, 'summary', None),
                    markdown=None))

        return SearchResponse(results=processed)

    def _process_arguments(self) -> Dict[str, Any]:
        """Process the search arguments to be JSON serializable.

        中文学习注释：
        把含枚举的 arguments 转换为 JSON 友好形式。

        多分支处理：
        - 枚举对象：取 .value；
        - 字符串：直接用（认为已是合法值）；
        - 其他类型：用默认值兜底（防御性编程）。

        条件性写入可选字段（date_from/date_to/categories）：
        - 仅在原始 arguments 显式包含时才写入输出，保持"用户没传则不出现"的语义；
        - 比统一设默认值更准确，便于后续判断"用户是否真的指定了过滤条件"。
        """
        sort_strategy = self.arguments.get('sort_strategy', None)
        if sort_strategy is None:
            sort_strategy = self.arguments.get('sort_by',
                                               SortCriterion.Relevance)  # 兼容 sort_by 别名。
        sort_order = self.arguments.get('sort_order', SortOrder.Descending)

        if isinstance(sort_strategy, SortCriterion):
            sort_strategy_val = sort_strategy.value
        elif isinstance(sort_strategy, str):
            sort_strategy_val = sort_strategy
        else:
            sort_strategy_val = SortCriterion.Relevance.value

        if isinstance(sort_order, SortOrder):
            sort_order_val = sort_order.value
        elif isinstance(sort_order, str):
            sort_order_val = sort_order
        else:
            sort_order_val = SortOrder.Descending.value

        out = {
            'query': self.query,
            'max_results': self.arguments.get('max_results', None),
            'sort_strategy': sort_strategy_val,
            'sort_order': sort_order_val,
        }

        # Only include optional filters if they were explicitly provided
        # 中文学习注释：用 'in' 而非 .get()：明确区分"未传"与"显式传 None"，保留语义信号。
        if 'date_from' in self.arguments:
            out['date_from'] = self.arguments.get('date_from', None)
        if 'date_to' in self.arguments:
            out['date_to'] = self.arguments.get('date_to', None)
        if 'categories' in self.arguments:
            out['categories'] = self.arguments.get('categories', None)

        return out

    def to_list(self) -> List[Dict[str, Any]]:
        """
        Convert the search results to a list of dictionaries.

        This overrides the base implementation to include arXiv-specific metadata
        (published_date/authors/categories/resource_uri) similar to arxiv-mcp-server.

        中文学习注释：
        重写基类 to_list，输出更丰富的学术字段：
        - published_date：发表日期（学术界很关心时效）；
        - authors：作者列表（用于引用、检索、关系图）；
        - categories：学科分类；
        - arxiv_id：短 ID（如 2505.17342），便于人类引用；
        - resource_uri：构造 arxiv:// URI，便于 MCP 风格的资源标识。

        为什么不用 BaseResult：
        BaseResult 字段固定，加学术字段会污染基础类。
        重写 to_list 让 ArXiv 自定义输出格式，与基类解耦。
        """
        if not self.raw_response:
            logger.info('***Warning: No search results found.')
            return []

        if not self.query:
            print('***Warning: No query provided for search results.')
            return []

        res_list: List[Dict[str, Any]] = []
        for res in self.raw_response:
            short_id = getattr(res, 'get_short_id', None)
            short_id = short_id() if callable(short_id) else None  # get_short_id 是方法不是属性，需要调用。

            published = getattr(res, 'published', None)
            published_date = published.isoformat() if published else ''  # datetime → ISO 字符串，便于序列化。

            authors = getattr(res, 'authors', None)
            if authors:
                authors = [getattr(a, 'name', str(a)) for a in authors]  # author 对象 → 名字字符串。
            else:
                authors = []

            categories = getattr(res, 'categories', None) or []  # categories 缺失时给空列表，避免 None 进入 dict。

            res_list.append({
                'url': (getattr(res, 'pdf_url', None)
                        or getattr(res, 'entry_id', None) or ''),
                'id':
                getattr(res, 'entry_id', None) or '',
                'title':
                getattr(res, 'title', None) or '',
                'published_date':
                published_date,
                'summary':
                getattr(res, 'summary', None) or '',
                'highlights':
                None,
                'highlight_scores':
                None,
                'markdown':
                None,
                'authors':
                authors,
                'categories':
                categories,
                'arxiv_id':
                short_id or '',
                'resource_uri':
                f'arxiv://{short_id}' if short_id else '',  # 构造 MCP 风格资源 URI，便于 LLM 引用。
            })

        return res_list
