# flake8: noqa
"""
中文学习注释（模块概览）：
本模块是 ArXiv 搜索引擎的具体实现，实现 SearchEngine 接口。

为什么独立成模块：
- ArXiv 是学术论文专用搜索源，与通用 web 搜索差异显著（基于元数据匹配，无全文索引）；
- 提供学术领域特有的过滤能力：分类（categories）、日期范围、字段前缀（ti:/au:/abs:）；
- 把 arxiv SDK 的具体调用封装在此，对上层暴露统一接口。

架构意义：
- 在搜索流水线中位于：SearchEngine（抽象基类）→ ArxivSearch（本模块）；
- 与 ExaSearch、SerpApiSearch 并列，分别覆盖学术、AI 友好、通用三类搜索；
- 默认引擎：当用户没配置 API key 时，ArxivSearch 作为兜底（无需 key，开箱可用）。

关键设计：
- 客户端日期过滤：arxiv API 不支持原生日期过滤，本模块在拉取后客户端剪裁；
- 多取多筛策略：当有日期过滤时多取一些（+10）再筛选，避免过滤后数量不足；
- ARXIV_DESCRIPTION 是巨大的 prompt：教 LLM 如何写出高质量的 arxiv 查询。
"""
import os
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import arxiv
from arxiv import SortCriterion, SortOrder
from ms_agent.tools.search.arxiv.schema import (ArxivSearchRequest,
                                                ArxivSearchResult)
from ms_agent.tools.search.search_base import SearchEngine, SearchEngineType
from ms_agent.utils.logger import get_logger

if TYPE_CHECKING:
    from ms_agent.llm.utils import Tool

logger = get_logger()

# Valid arXiv category prefixes (mirrors arxiv-mcp-server validation)
# 中文学习注释：
# arXiv 顶层学科前缀白名单。任何 categories 列表中前缀不在此集合的会被视为无效。
# 设计原因：用户/LLM 可能拼错（如 "cs.AI" 写成 "csAI"），白名单校验可早期拦截错误，避免无效查询浪费 API 调用。
VALID_CATEGORY_PREFIXES = {
    'cs',
    'econ',
    'eess',
    'math',
    'physics',
    'q-bio',
    'q-fin',
    'stat',
    'astro-ph',
    'cond-mat',
    'gr-qc',
    'hep-ex',
    'hep-lat',
    'hep-ph',
    'hep-th',
    'math-ph',
    'nlin',
    'nucl-ex',
    'nucl-th',
    'quant-ph',
}


def _validate_categories(categories):
    """Validate that all provided categories look like arXiv categories.

    中文学习注释：
    校验 categories 列表的每个元素：
    1. 非空字符串；
    2. 拆分点号取前缀，前缀必须在白名单中。

    返回 True/False 让调用方决定如何处理无效输入（通常是 warning + 忽略）。
    """
    if not categories:
        return True
    for category in categories:
        if not category:
            return False
        prefix = category.split('.', 1)[0] if '.' in category else category  # 'cs.AI' → 'cs'
        if prefix not in VALID_CATEGORY_PREFIXES:
            return False
    return True


# 中文学习注释：
# 这段长 description 是 LLM 工具调用时看到的"工具说明书"。
# 写得这么详细的原因：
# 1. arXiv 查询语法对 LLM 来说不直观，需要明确示例；
# 2. 给出"反模式"（如避免长关键词列表），让 LLM 学会写精简查询；
# 3. 列出热门 categories，便于 LLM 直接选用而非猜测；
# 4. EXAMPLES 部分提供"输入 → 输出"模板，是少样本学习的关键。
ARXIV_DESCRIPTION = """
Search for papers on arXiv with advanced filtering and query optimization.

QUERY CONSTRUCTION GUIDELINES:
- Use QUOTED PHRASES for exact matches: "multi-agent systems", "neural networks", "machine learning"
- Combine related concepts with OR: "AI agents" OR "software agents" OR "intelligent agents"
- Use field-specific searches for precision:
  - ti:"exact title phrase" - search in titles only
  - au:"author name" - search by author
  - abs:"keyword" - search in abstracts only
- Use ANDNOT to exclude unwanted results: "machine learning" ANDNOT "survey"
- For best results, use 2-4 core concepts rather than long keyword lists

ADVANCED SEARCH PATTERNS:
- Field + phrase: ti:"transformer architecture" for papers with exact title phrase
- Multiple fields: au:"Smith" AND ti:"quantum" for author Smith's quantum papers
- Exclusions: "deep learning" ANDNOT ("survey" OR "review") to exclude survey papers
- Broad + narrow: "artificial intelligence" AND (robotics OR "computer vision")

CATEGORY FILTERING (highly recommended for relevance):
- cs.AI: Artificial Intelligence
- cs.MA: Multi-Agent Systems
- cs.LG: Machine Learning
- cs.CL: Computation and Language (NLP)
- cs.CV: Computer Vision
- cs.RO: Robotics
- cs.HC: Human-Computer Interaction
- cs.CR: Cryptography and Security
- cs.DB: Databases

EXAMPLES OF EFFECTIVE QUERIES:
- ti:"reinforcement learning" with categories: ["cs.LG", "cs.AI"] - for RL papers by title
- au:"Hinton" AND "deep learning" with categories: ["cs.LG"] - for Hinton's deep learning work
- "multi-agent" ANDNOT "survey" with categories: ["cs.MA"] - exclude survey papers
- abs:"transformer" AND ti:"attention" with categories: ["cs.CL"] - attention papers with transformer abstracts

DATE FILTERING: Use YYYY-MM-DD format for historical research:
- date_to: "2015-12-31" - for foundational/classic work (pre-2016)
- date_from: "2020-01-01" - for recent developments (post-2020)
- Both together for specific time periods

RESULT QUALITY: Results sorted by RELEVANCE (most relevant papers first), not just newest papers.
This ensures you get the most pertinent results regardless of publication date.

TIPS FOR FOUNDATIONAL RESEARCH:
- Use date_to: "2010-12-31" to find classic papers on BDI, SOAR, ACT-R
- Combine with field searches: ti:"BDI" AND abs:"belief desire intention"
- Try author searches: au:"Rao" AND "BDI" for Anand Rao's foundational BDI work
"""


class ArxivSearch(SearchEngine):
    """
    Search engine using arXiv API.

    Best for: scientific literature, research papers, preprints.
    Supports sorting by relevance, submission date, or last update.

    中文学习注释：
    ArXiv 搜索引擎实现。

    设计要点：
    1. 无需 API key：arxiv API 是开放的，开箱可用，作为框架默认引擎；
    2. arxiv.Client 持久化在实例上：复用底层连接池，减少建连开销；
    3. search 方法实现客户端日期过滤逻辑（API 不原生支持）；
    4. categories 过滤通过修改 query 字符串实现（拼接 cat:cs.AI OR cat:cs.LG）。
    """

    engine_type = SearchEngineType.ARXIV

    def __init__(self):
        self.client = arxiv.Client()  # 单例 client：复用 HTTP 连接，避免每次 search 重建。

    def search(self, search_request: ArxivSearchRequest) -> ArxivSearchResult:
        """Perform a search using arxiv and return the results.

        中文学习注释：
        核心搜索逻辑，关键步骤：
        1. 解析日期参数为 datetime（带 UTC 时区，避免比较时混淆时区）；
        2. 如果有日期过滤，多请求一些结果（+10）作为缓冲，避免客户端过滤后不够数；
        3. 流式遍历 API 结果，按日期客户端过滤；
        4. 达到 num_results 提前 break，节省后续 API 拉取；
        5. 把 extra_args（date/categories）合并进 arguments 用于溯源。
        """
        search_args: dict = search_request.to_dict()

        try:

            def _parse_yyyy_mm_dd(s: str, *, end_of_day: bool) -> datetime:
                """中文学习注释：
                日期字符串 → UTC datetime 转换。

                end_of_day=True 时把 23:59:59.999999 设为该日终点，
                这样过滤"<= date_to"时能包含当天的所有论文（不会因毫秒差异漏掉）。
                """
                dt = datetime.strptime(s, '%Y-%m-%d')
                if end_of_day:
                    dt = dt + timedelta(days=1) - timedelta(microseconds=1)  # 日末：次日 00:00 - 1 微秒。
                return dt.replace(tzinfo=timezone.utc)  # 统一 UTC 时区，避免裸 datetime 比较时报错。

            date_from_dt = None
            date_to_dt = None
            if getattr(search_request, 'date_from', None):
                date_from_dt = _parse_yyyy_mm_dd(
                    search_request.date_from, end_of_day=False)
            if getattr(search_request, 'date_to', None):
                date_to_dt = _parse_yyyy_mm_dd(
                    search_request.date_to, end_of_day=True)

            if date_from_dt or date_to_dt:
                desired = int(search_request.num_results or 10)
                # 中文学习注释：多请求 10 条作为客户端过滤后的缓冲，但不超过 50 防止过度浪费。
                search_args['max_results'] = min(
                    max(desired + 10, desired), 50)

            response = []
            for paper in self.client.results(
                    search=arxiv.Search(**search_args)):
                if date_from_dt or date_to_dt:
                    paper_date = getattr(paper, 'published', None)
                    if paper_date is None:
                        continue
                    if not getattr(paper_date, 'tzinfo', None):
                        paper_date = paper_date.replace(tzinfo=timezone.utc)  # 给裸 datetime 打 UTC 时区。
                    if date_from_dt and paper_date < date_from_dt:
                        continue
                    if date_to_dt and paper_date > date_to_dt:
                        continue

                response.append(paper)
                if len(response) >= int(search_request.num_results or 10):
                    break  # 提前结束：达到 num_results 就停止，避免拉取不必要的数据。

            extra_args = {}
            if getattr(search_request, 'date_from', None):
                extra_args['date_from'] = search_request.date_from
            if getattr(search_request, 'date_to', None):
                extra_args['date_to'] = search_request.date_to
            if getattr(search_request, 'categories', None):
                extra_args['categories'] = search_request.categories

            search_result = ArxivSearchResult(
                query=search_request.query,
                arguments={
                    **search_args,
                    **extra_args,  # 合并 extra_args：让 ArxivSearchResult 知道完整的查询条件。
                },
                response=response)
        except Exception as e:
            raise RuntimeError(f'Failed to perform search: {e}') from e

        return search_result

    @classmethod
    def get_tool_definition(cls, server_name: str = 'web_search') -> 'Tool':
        """Return the tool definition for arXiv search engine.

        中文学习注释：
        重写基类 get_tool_definition，提供 arxiv 特有的丰富参数：
        - date_from/date_to：日期过滤；
        - categories：学科过滤（强烈推荐，能显著提升相关性）；
        - sort_by/sort_order：排序方式。

        description 用 ARXIV_DESCRIPTION 长字符串：
        - 包含使用指南、示例、热门 categories 列表，让 LLM 学会用 arxiv 高级语法；
        - 这是"提示工程"在工具定义层面的应用——好的 description 能显著提升搜索质量。
        """
        from ms_agent.llm.utils import Tool
        return Tool(
            tool_name=cls.get_tool_name(),
            server_name=server_name,
            description=ARXIV_DESCRIPTION.strip(),
            parameters={
                'type': 'object',
                'properties': {
                    'query': {
                        'type':
                        'string',
                        'description':
                        ('Search query using quoted phrases for exact matches '
                         '(e.g., \'"machine learning" OR "deep learning"\') or '
                         'specific technical terms. Avoid overly broad or generic terms.'
                         ),
                    },
                    'num_results': {
                        'type':
                        'integer',
                        'minimum':
                        1,
                        'maximum':
                        15,
                        'description':
                        ('Maximum number of results to return. Default is 5.'
                         'Use 5-15 for comprehensive searches.'),
                    },
                    'date_from': {
                        'type':
                        'string',
                        'description':
                        ('Start date for papers (YYYY-MM-DD format). '
                         'Use to find recent work, e.g., "2023-01-01".'),
                    },
                    'date_to': {
                        'type':
                        'string',
                        'description':
                        ('End date for papers (YYYY-MM-DD format). '
                         'Use with date_from for historical windows, e.g., "2020-12-31".'
                         ),
                    },
                    'categories': {
                        'type':
                        'array',
                        'items': {
                            'type': 'string'
                        },
                        'description':
                        ('Strongly recommended: arXiv categories to focus search '
                         '(e.g., ["cs.AI", "cs.MA"] for agent research, ["cs.LG"] for ML, '
                         '["cs.CL"] for NLP, ["cs.CV"] for computer vision). '
                         'Greatly improves relevance.'),
                    },
                    'sort_by': {
                        'type':
                        'string',
                        'enum':
                        ['relevance', 'submittedDate', 'lastUpdatedDate'],
                        'description':
                        ('How to sort results. "relevance" for best match, '
                         '"submittedDate" for newest submissions, '
                         '"lastUpdatedDate" for recently updated. Default is "relevance".'
                         ),
                    },
                    'sort_order': {
                        'type': 'string',
                        'enum': ['descending', 'ascending'],
                        'description': 'Sort order. Default is "descending".',
                    },
                },
                'required': ['query'],  # 仅 query 必填：其他参数都有合理默认值。
            },
        )

    @classmethod
    def build_request_from_args(cls, **kwargs) -> ArxivSearchRequest:
        """Build ArxivSearchRequest from tool call arguments.

        中文学习注释：
        把 LLM 工具调用的散参数转换为强类型 ArxivSearchRequest。

        关键处理：
        1. 校验 categories：无效则警告 + 忽略（不让坏 categories 阻塞整个查询）；
        2. 把 categories 拼入 query 字符串（arxiv API 用 cat:xxx OR cat:yyy 表达多分类）；
        3. 字符串 sort_by/sort_order → 枚举：让 LLM 可以传字符串而不需要 import 枚举。
        """
        num_results = kwargs.get('num_results', 5)

        categories = kwargs.get('categories') or None
        if categories:
            categories = [str(c).strip() for c in categories if str(c).strip()]  # 清洗：转字符串 + 去空格 + 去空。
            if not _validate_categories(categories):
                logger.warning(
                    f"Invalid arXiv categories provided: {kwargs.get('categories')}. "
                    'Ignoring categories filter.')
                categories = None  # 失败时降级为不过滤，保证查询仍能运行。

        # Build final query by AND-ing base query with category filter (OR across categories)
        # 中文学习注释：
        # arxiv 没有原生 categories 参数，必须把分类拼入 query 字符串。
        # 多分类用 OR 连接（cat:cs.AI OR cat:cs.LG），整体作为子查询与 base_query 用空格（隐式 AND）拼接。
        base_query = (kwargs.get('query') or '').strip()
        query_parts = []
        if base_query:
            query_parts.append(f'({base_query})')
        if categories:
            category_filter = ' OR '.join(f'cat:{cat}' for cat in categories)
            query_parts.append(f'({category_filter})')
        final_query = ' '.join(query_parts) if query_parts else base_query
        logger.info(f'Final query: {final_query}')

        # Map string sort_by to SortCriterion
        # 中文学习注释：字符串 → arxiv SDK 枚举的映射表，集中管理避免散落。
        sort_by_map = {
            'relevance': SortCriterion.Relevance,
            'submittedDate': SortCriterion.SubmittedDate,
            'lastUpdatedDate': SortCriterion.LastUpdatedDate,
        }
        sort_order_map = {
            'descending': SortOrder.Descending,
            'ascending': SortOrder.Ascending,
        }

        sort_by = kwargs.get('sort_by', 'relevance')
        sort_order = kwargs.get('sort_order', 'descending')

        return ArxivSearchRequest(
            query=final_query,
            num_results=num_results,
            sort_strategy=sort_by_map.get(sort_by, SortCriterion.Relevance),  # .get + 默认值：无效字符串时降级为 Relevance。
            sort_order=sort_order_map.get(sort_order, SortOrder.Descending),
            categories=categories,
            date_from=kwargs.get('date_from'),
            date_to=kwargs.get('date_to'),
        )
