# flake8: noqa
"""
中文学习注释（模块概览）：
本模块定义 Exa 搜索引擎的请求/响应数据结构，是 Exa 引擎与上层代码之间的"协议层"。

为什么独立成模块：
- schema 与 search 分离：让请求/响应类型可被多处引用（如类型注解、序列化、测试），不依赖具体实现；
- 集中管理 Exa 特有字段（type=neural/auto/keyword、date filters 等），降低使用门槛；
- 提供 to_dict/to_json/load_from_disk 等便利方法，方便缓存与离线分析。

架构意义：
- 搭配 ExaSearch 使用：构造 ExaSearchRequest → ExaSearch.search() → 得到 ExaSearchResult；
- to_list 方法把 SDK 返回的复杂对象规范化为简单 dict 列表，便于序列化和向 LLM 展示。
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import json
from exa_py.api import SearchResponse


@dataclass
class ExaSearchRequest:
    """
    中文学习注释：
    Exa 搜索请求的强类型描述。用 dataclass 而非 dict：
    1. IDE/类型检查器可校验字段名与类型，避免拼写错误；
    2. 默认值集中管理，调用方只需指定关心的字段；
    3. to_dict/to_json 提供清晰的序列化路径，便于落盘和日志记录。

    字段含义：
    - query：搜索关键词（必填）；
    - text：是否包含正文内容（开关大段文本是否进入响应，影响成本和上下文消耗）；
    - type：'auto'（智能选择）/'neural'（语义检索）/'keyword'（关键词检索）；
    - num_results：返回数量，默认 5（平衡覆盖与成本）；
    - start/end_published_date：发布日期过滤；
    - start/end_crawl_date：爬取日期过滤；
    - research_goal：临时字段，用于记录"这次搜索为什么发起"，不会传给 Exa API。
    """

    # The search query string
    query: str

    # Include text content in the search results or not
    text: Optional[bool] = True

    # Type of search to perform, can be 'auto', 'neural', or 'keyword'
    type: Optional[str] = 'auto'

    # Number of results to return, default is 25
    num_results: Optional[int] = 5

    # Date filters for search results, formatted as 'YYYY-MM-DD'
    start_published_date: Optional[str] = None
    end_published_date: Optional[str] = None

    # Date filters for crawl data, formatted as 'YYYY-MM-DD'
    start_crawl_date: Optional[str] = None
    end_crawl_date: Optional[str] = None

    # temporary field for research goal
    research_goal: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert the request parameters to a dictionary.

        中文学习注释：
        手写字段列表而非用 dataclasses.asdict()，原因：
        - 显式排除 research_goal（仅内部使用，不该传给 Exa API）；
        - 字段顺序可控，便于人类阅读日志。
        """
        return {
            'query': self.query,
            'text': self.text,
            'type': self.type,
            'num_results': self.num_results,
            'start_published_date': self.start_published_date,
            'end_published_date': self.end_published_date,
            'start_crawl_date': self.start_crawl_date,
            'end_crawl_date': self.end_crawl_date
        }

    def to_json(self) -> str:
        """
        Convert the request parameters to a JSON string.

        中文学习注释：
        ensure_ascii=False 是关键：避免中文 query 被转义成 \uXXXX，提升日志可读性。
        """
        return json.dumps(self.to_dict(), ensure_ascii=False)


@dataclass
class ExaSearchResult:
    """
    中文学习注释：
    Exa 搜索结果的封装，保留三类数据便于追溯：
    - query：原始查询字符串（不一定等于 arguments['query']，因为可能被改写）；
    - arguments：完整的请求参数（用作缓存键，便于复现搜索）；
    - response：Exa SDK 的原始 SearchResponse 对象（保留所有字段，按需消费）。

    设计要点：
    - to_list 提供一种"裁剪后的 dict 列表"视图，过滤掉大字段（text/markdown）以控制上下文成本；
    - 注释中保留示例响应结构，方便维护者理解 SDK 返回。
    """

    # The original search query string
    query: str

    # Optional arguments for the search request
    arguments: Dict[str, Any] = field(default_factory=dict)

    # The response from the Exa search API
    # SearchResponse(results=[Result(url='https://arxiv.org/abs/2505.02686', id='https://arxiv.org/abs/2505.02686', title='Sailing A...search_type='neural', auto_date=None, cost_dollars=CostDollars(total=0.03, search={'neural': 0.005}, contents={'text': 0.025}))
    response: SearchResponse = None

    def to_list(self):
        """
        Convert the search results to a list of dictionaries.

        中文学习注释：
        把 SDK 复杂对象规范化为简单 dict 列表的关键转换。

        设计要点：
        1. 双重防御性检查：response 缺失或 query 缺失都返回空列表（用 print 而非 logger 是历史代码风格，待统一）；
        2. 字段裁剪：注释掉的 text/highlights/markdown 是大字段，开启后会显著增加上下文成本；
        3. 用 getattr 访问字段而非属性访问：兼容 SDK 不同版本可能缺失某些字段。
        """
        if not self.response or not self.response.results:
            print('***Warning: No search results found.')
            return []

        if not self.query:
            print('***Warning: No query provided for search results.')
            return []

        res_list: List[Any] = []
        for res in self.response.results:
            res_list.append({
                'url':
                getattr(res, 'url', ''),
                'id':
                getattr(res, 'id', ''),
                'title':
                getattr(res, 'title'),  # title 故意不带默认值：缺 title 时让 None 暴露问题。
                'published_date':
                getattr(res, 'published_date', ''),
                'summary':
                getattr(res, 'summary', ''),
                # 以下字段按需开启：上下文成本较高，默认裁剪
                # 'text': getattr(res, 'text', ''),
                # 'highlights': getattr(res, 'highlights', ''),
                # 'highlight_scores': getattr(res, 'highlight_scores', ''),
                # 'markdown': getattr(res, 'markdown', ''),
            })

        return res_list

    @staticmethod
    def load_from_disk(file_path: str) -> List[Dict[str, Any]]:
        """
        Load search results from a local file.

        Example:
        [
            {
              "query": "Survey of Agent RL in last 3 months",
              "arguments": {
                "query": "Survey of Agent RL in last 3 months",
                "text": true,
                "type": "auto",
                "num_results": 25,
                "start_published_date": "2025-05-01",
                "end_published_date": "2025-05-29",
                "start_crawl_date": "2025-01-01",
                "end_crawl_date": "2025-05-29"
              },
              "results": [
                {
                  "url": "https://arxiv.org/abs/2505.17342",
                  "id": "https://arxiv.org/abs/2505.17342",
                  "title": "A Survey of Safe Reinforcement Learning and Constrained MDPs: A Technical Survey on Single-Agent and Multi-Agent Safety",
                  "highlights": null,
                  "highlight_scores": null,
                  "summary": null,
                  "markdown": null,
                },
                ]
            },
        ]

        中文学习注释：
        从本地 JSON 文件加载历史搜索结果，用于：
        1. 离线复现/调试：避免重复调用 API 浪费 quota；
        2. 数据集构建：把搜索结果作为训练/评估数据。
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f'Search results loaded from {file_path}')

        return data


def dump_batch_search_results(results: List[ExaSearchResult],
                              file_path: str) -> None:
    """
    Dump a batch of search results to a local file.

    中文学习注释：
    批量序列化函数，与 load_from_disk 配对使用形成完整的持久化方案。

    设计要点：
    - 用 to_list() 而非直接 dump response：response 包含 SDK 对象不能直接 JSON 化；
    - indent=2：可读性优先于文件大小（搜索结果通常不大）；
    - ensure_ascii=False：中文内容直接保存原字符，便于人工查看。
    """
    out_list: List[Dict[str, Any]] = []
    for res in results:
        out_list.append({
            'query': res.query,
            'arguments': res.arguments,
            'results': res.to_list(),
        })

    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(out_list, f, ensure_ascii=False, indent=2)

    print(f'Batched search results dumped to {file_path}')
