# flake8: noqa
"""
中文学习注释（模块概览）：
本模块定义搜索引擎的"协议骨架"：抽象基类与共享数据结构。

为什么独立成模块：
- 把所有搜索引擎共享的接口（search、get_tool_definition、build_request_from_args）集中定义；
- 提供 BaseResult 等通用数据类，让不同引擎的结果可以转成统一格式（便于跨引擎对比/合并）；
- 通过 SearchEngineType 枚举枚举支持的引擎，避免散落的字符串字面量。

架构意义：
- 在搜索子系统中是"接口层"：ExaSearch / SerpApiSearch / ArxivSearch 都继承 SearchEngine；
- 用泛型 Generic[T] 让 SearchResponse 可以容纳不同引擎特定的结果类型，保留类型信息；
- LLM 工具协议的对接点：get_tool_definition 把搜索引擎封装为 LLM 可调用的 Tool。
"""
import enum
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Generic, List, Optional, TypeVar

import json

if TYPE_CHECKING:
    from ms_agent.llm.utils import Tool  # 仅类型注解使用，避免循环导入与启动时的非必要依赖。

T = TypeVar('T')  # 泛型类型变量：让 SearchResponse 容纳不同引擎的具体 Result 类型。


class SearchEngineType(enum.Enum):
    """中文学习注释：
    引擎类型枚举。用 enum 而非纯字符串：
    1. IDE 自动补全 + 拼写检查；
    2. 集中维护"支持哪些引擎"，新增引擎时只改一处；
    3. 与 ENGINE_TOOL_NAMES 配合，实现引擎名 → 工具名的映射。
    """
    EXA = 'exa'
    SERPAPI = 'serpapi'
    ARXIV = 'arxiv'


# Mapping from engine type to tool name
# 中文学习注释：
# 引擎名 → LLM 工具名的映射表。这里把"内部引擎名"和"对外工具名"解耦，
# 让我们可以重命名工具名而不影响内部代码（例如 LLM prompt 里习惯叫 web_search 而非 exa）。
ENGINE_TOOL_NAMES: Dict[str, str] = {
    'exa': 'exa_search',
    'serpapi': 'serpapi_search',
    'arxiv': 'arxiv_search',
}


@dataclass
class BaseResult:
    """A class representing the base fields of a search result.

    Attributes:
        url (str): The URL of the search result.
        id (str): The temporary ID for the document.
        title (str): The title of the search result.
        highlights (Optional[List[str]]): Highlights from the search result.
        highlight_scores (Optional[List[float]]): Scores for the highlights.
        summary (Optional[str]): A summary of the search result.
        markdown (Optional[str]): Markdown content of the search result.

    中文学习注释：
    搜索结果的"通用字段集"，所有引擎转成此结构后即可统一处理（合并、去重、排序）。

    字段含义：
    - url：结果链接（用于人类点击或下游 fetch 全文）；
    - id：内部 ID（去重的关键，通常用 url 或哈希）；
    - title：标题（向 LLM 展示的最重要字段）；
    - highlights/highlight_scores：高亮片段及其相关性分数（部分引擎提供）；
    - summary：内容摘要（节省 LLM 上下文）；
    - markdown：完整内容（按需加载，避免上下文爆炸）。

    所有字段均 Optional：不同引擎覆盖不同字段子集，统一基类不强求全填。
    """

    url: Optional[str] = None
    id: Optional[str] = None
    title: Optional[str] = None
    highlights: Optional[List[str]] = None
    highlight_scores: Optional[List[float]] = None
    summary: Optional[str] = None
    markdown: Optional[str] = None


@dataclass
class SearchResponse(Generic[T]):
    """Base class for search responses.

    中文学习注释：
    用泛型 Generic[T] 包裹 results 列表：
    - 让 SearchResponse[ExaResult] 与 SearchResponse[ArxivResult] 在类型层面区分；
    - 调用方拿到 response.results[0] 时 IDE 能推导出具体类型。
    """

    # A list of search results.
    results: List[T]


class SearchRequest(ABC):
    """Abstract base class for search requests.

    中文学习注释：
    搜索请求的抽象基类。

    设计要点：
    1. 强制 query 与 num_results 为基础字段（所有引擎都需要）；
    2. **kwargs 收集引擎特定参数，存到 _kwargs，子类自行解析；
    3. to_dict 抽象方法：序列化交给子类（不同引擎参数名/格式不同）；
    4. to_json 是基于 to_dict 的便利方法，子类通常无需重写。
    """

    def __init__(self,
                 query: str,
                 num_results: Optional[int] = 10,
                 **kwargs: Any):
        """
        Initialize SearchRequest with search parameters.

        Args:
            query: The search query string
            num_results: Number of results to return, default is 10
        """
        self.query = query
        self.num_results = num_results
        self._kwargs = kwargs  # 私有约定：下划线前缀提示子类不要直接读 _kwargs，应通过自己的字段。

    @abstractmethod
    def to_dict(self) -> Dict[str, Any]:
        """Convert the request parameters to a dictionary."""
        pass

    def to_json(self) -> str:
        """
        Convert the request parameters to a JSON string.

        Returns:
            str: The parameters as a JSON string

        中文学习注释：ensure_ascii=False 保留中文原字符，便于日志可读。
        """
        return json.dumps(self.to_dict(), ensure_ascii=False)


class SearchResult(ABC):
    """Base class for search results.

    中文学习注释：
    搜索结果的抽象基类，对应 SearchRequest。

    保留的三个字段是"溯源三元组"：
    - query：用户原始查询（可能与 arguments['query'] 不同，因为可能被改写）；
    - arguments：实际发给 API 的参数；
    - response：API 原始响应。

    保留全部三者便于：1）调试追溯；2）作为缓存键；3）离线重放。
    """

    def __init__(self,
                 query: str,
                 arguments: Optional[Dict[str, Any]] = None,
                 response: Any = None):
        """
        Initialize SearchResult.

        Args:
            query: The original search query string
            arguments: The arguments used for the search
            response: The raw results returned by the search
        """
        self.query = query
        self.arguments = arguments
        self.response = response

    @abstractmethod
    def _process_results(self) -> SearchResponse:
        """
        Process the raw results into a standardized format.

        Returns:
            SearchResponse: Processed search results

        中文学习注释：
        子类实现：把引擎特定 response 转换为标准 SearchResponse[BaseResult]。
        下划线前缀表明这是供内部使用的处理钩子，外部应调用 to_list/response 等公开方法。
        """
        pass

    def to_list(self) -> List[Dict[str, Any]]:
        """
        Convert the search results to a list of dictionaries.

        中文学习注释：
        把 BaseResult 列表转为简单 dict 列表的通用实现。
        子类通常不需要重写——只要 _process_results 返回标准 SearchResponse 即可。

        防御性检查：response 缺失或 query 缺失都返回空列表，避免下游 NPE。
        """

        if not self.response or not self.response.results:
            print('***Warning: No search results found.')
            return []

        if not self.query:
            print('***Warning: No query provided for search results.')
            return []

        res_list: List[Dict[str, Any]] = []
        for res in self.response.results:
            res_list.append({
                'url': res.url,
                'id': res.id,
                'title': res.title,
                'highlights': res.highlights,
                'highlight_scores': res.highlight_scores,
                'summary': res.summary,
                'markdown': res.markdown,
            })

        return res_list

    @staticmethod
    def load_from_disk(file_path: str) -> List[Dict[str, Any]]:
        """Load search results from a JSON file.

        中文学习注释：
        从磁盘加载搜索结果（用于缓存复用、离线分析）。
        文件不存在时返回空列表而非抛异常：让上游可以"无缓存就重新搜索"，简化使用。
        """
        if not os.path.exists(file_path):
            return []

        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f'Search results loaded from {file_path}')

        return data


class SearchEngine(ABC):
    """Abstract base class for search engines.

    Subclasses should implement:
    - search(): Perform the actual search
    - get_tool_definition(): Return tool definition for agent use
    - build_request_from_args(): Build request from tool call arguments

    中文学习注释：
    搜索引擎的抽象基类，定义"接入 LLM 工具调用"所需的三件套。

    设计要点：
    1. engine_type 类属性：子类必须设置，用于工厂查找和工具名映射；
    2. search 是核心方法：接受请求，返回结果；
    3. get_tool_definition 让搜索引擎"自描述"为 LLM 可识别的工具——LLM 通过这个描述决定何时调用；
    4. build_request_from_args：LLM 调用时传来的散参数转成强类型请求对象。

    模板方法 vs 钩子方法：
    - search/build_request_from_args：纯抽象，子类必须实现；
    - get_tool_name：默认实现根据 engine_type 查映射，子类一般不重写；
    - get_tool_definition：基类提供通用版本，子类应该重写以提供引擎特定的描述和参数。
    """

    # Must be set by subclass
    engine_type: SearchEngineType = None

    @abstractmethod
    def search(self, search_request: SearchRequest) -> SearchResult:
        """Perform a search and return results."""
        pass

    @classmethod
    def get_tool_name(cls) -> str:
        """Get the tool name for this engine.

        中文学习注释：
        通过 engine_type 查 ENGINE_TOOL_NAMES 得到工具名。
        如果子类没设 engine_type 直接抛 NotImplementedError——比静默用 'web_search' 更早暴露 bug。
        """
        if cls.engine_type is None:
            raise NotImplementedError('engine_type must be set by subclass')
        return ENGINE_TOOL_NAMES.get(cls.engine_type.value, 'web_search')

    @classmethod
    def get_tool_definition(cls, server_name: str = 'web_search') -> 'Tool':
        """
        Return the tool definition for this search engine.

        Subclasses should override this to provide engine-specific
        descriptions and parameters.

        Args:
            server_name: The server name for the tool

        Returns:
            Tool definition dict

        中文学习注释：
        提供基础版工具定义。子类应重写以：
        - 描述本引擎特长（"擅长学术论文搜索"等）；
        - 暴露引擎特定参数（如 Exa 的 type、SerpApi 的 location）；
        - 调整 num_results 上下限（不同引擎成本不同）。

        如果子类不重写，至少能拿到一个能用但泛化的工具定义。
        """
        from ms_agent.llm.utils import Tool
        return Tool(
            tool_name=cls.get_tool_name(),
            server_name=server_name,
            description='Search the web for information.',
            parameters={
                'type': 'object',
                'properties': {
                    'query': {
                        'type': 'string',
                        'description': 'The search query.',
                    },
                    'num_results': {
                        'type': 'integer',
                        'minimum': 1,
                        'maximum': 10,
                        'description': 'Number of results to return.',
                    },
                },
                'required': ['query'],  # 仅 query 必填，num_results 可选（有默认值）。
            },
        )

    @classmethod
    def build_request_from_args(cls, **kwargs) -> SearchRequest:
        """
        Build a search request from tool call arguments.
        Subclasses should override this to handle engine-specific parameters.

        Args:
            **kwargs: Tool call arguments

        Returns:
            SearchRequest instance

        中文学习注释：
        基类不提供默认实现，强制子类必须自行处理参数转换。
        因为不同引擎的参数差异太大，无法在基类合理默认。
        """
        raise NotImplementedError(
            f'{cls.__name__} must implement build_request_from_args')
