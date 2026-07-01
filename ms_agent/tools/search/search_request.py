# flake8: noqa
# yapf: disable
"""
中文学习注释（模块概览）：
本模块是"搜索请求生成器"，负责把用户自然语言查询改写为各引擎特定格式的搜索请求。

为什么独立成模块：
- 不同搜索引擎对查询语法要求差异很大：Exa 偏 keyword 风格、Arxiv 用学术语法、SerpApi 用 Google 风格；
- 让 LLM 帮我们改写查询：通过 JSON Schema + Prompt 让 LLM 输出符合特定引擎要求的请求；
- 集中管理改写规则与示例：把"每种引擎的改写策略"封装在各自的 Generator 里，便于维护。

架构意义：
- 在搜索流水线中位于：用户查询 → SearchRequestGenerator（本模块）→ LLM 改写 → SearchRequest → SearchEngine；
- 体现了"AI for AI"的设计：用 LLM 来准备 LLM 工具调用的输入，提升搜索质量；
- get_search_request_generator 是工厂函数，根据 engine_type 选择对应生成器。
"""
from datetime import datetime
from typing import Any, Dict

from ms_agent.tools.search.arxiv.schema import ArxivSearchRequest
from ms_agent.tools.search.exa import ExaSearchRequest
from ms_agent.tools.search.search_base import SearchEngineType, SearchRequest
from ms_agent.tools.search.serpapi.schema import SerpApiSearchRequest


class SearchRequestGenerator:
    """Base class for search request generators

    中文学习注释：
    生成器抽象基类，定义改写流程的"模板方法"：
    1. get_args_template：返回参数 JSON 模板字符串（用于 prompt 中举例）；
    2. get_json_schema：返回 LLM 输出约束 schema（让 LLM 必须输出合法 JSON）；
    3. get_rewrite_prompt：返回改写任务的 prompt（指导 LLM 如何改写）；
    4. create_request：把 LLM 返回的 dict 转换为强类型 SearchRequest。

    设计要点：
    - 把"如何让 LLM 生成搜索请求"的全部逻辑封装在一个类里；
    - 每种引擎一个子类，便于针对性优化 prompt 和 schema。
    """

    def __init__(self, user_prompt: str, **kwargs: Any):
        self.user_prompt = user_prompt  # 用户原始查询，会被 prompt 模板引用。
        self._kwargs = kwargs

    def get_args_template(self) -> str:
        raise NotImplementedError

    def get_json_schema(self,
                        num_queries: int,
                        is_strict: bool = True) -> Dict[str, Any]:
        raise NotImplementedError

    def get_rewrite_prompt(self) -> str:
        raise NotImplementedError

    def create_request(self, search_request_d: Dict[str,
                                                    Any]) -> SearchRequest:
        raise NotImplementedError


class ExaSearchRequestGenerator(SearchRequestGenerator):
    """中文学习注释：
    Exa 引擎的请求生成器。Exa 同时支持 keyword 与 neural 两种搜索模式，
    schema 中明确指导 LLM"优先用 keyword 风格"，因为它更可控、覆盖率更稳定。

    设计要点：
    - query 直接复用用户原始输入（与 SerpApi/ArXiv 不同，那两个会重写）；
    - 让 LLM 主要决定 num_results 与日期过滤范围；
    - 当前日期注入 prompt：让 LLM 知道"今天"，便于推断"最近"等模糊时间词。
    """

    def get_args_template(self) -> str:
        return (
            '{"query": "xxx", "num_results": 20, '
            '"start_published_date": "2025-01-01", "end_published_date": "2025-05-30"}'
        )

    def get_json_schema(self,
                        num_queries: int,
                        is_strict: bool = True) -> Dict[str, Any]:
        return {
            'name': 'search_requests',
            'strict': is_strict,
            'schema': {
                'type': 'array',
                'items': {
                    'type': 'object',
                    'properties': {
                        'query': {
                            'type': 'string',
                            'description':  (
                                'Write a **Google-style keyword query** optimized for Exa\'s keyword search. '
                                'Prefer precise boolean/keyword operators over natural language. Follow these rules:\n'
                                '1) Use exact-match quotes for key phrases (e.g., "contrastive learning"). '
                                'Note that Chinese phrases do not require quotation marks.\n'
                                '2) Combine terms with AND/OR and exclude noise with -term (e.g., LLM AND retrieval -advertisement).\n'
                                '3) Keep it concise and deterministic; avoid chatty prose.\n'
                                '4) If the research goal clearly needs semantic recall (synonyms/long queries), you MAY '
                                'append a short natural-language tail AFTER the keyword core.\n\n'
                                '5) Do not apply domain scoping (e.g., site:) or '
                                'advanced operator filters (e.g., intitle:, filetype:). Prefer simpler, recall-oriented keyword formulations.\n'
                                'Examples:\n'
                                '- "retrieval augmented generation" AND evaluation\n'
                                '- (toolformer OR "function calling") -marketing\n'
                                '- graph neural networks AND (molecular OR materials)\n'
                                '- (RAG OR "retrieval augmented generation") evaluation compare benchmarks and datasets\n'
                                '- 大模型 AND (函数调用 OR 工具调用) -广告\n'
                                '- 医疗人工智能 AND (监管 OR 合规) 风险\n\n'
                                'Notes: Exa supports both keyword and neural search; this schema **prefers keyword**. '
                                'Respect any provided date filters.')
                        },
                        'type': {
                            'type': 'string',
                            'enum': ['keyword', 'neural'],
                            'description': (
                                'Search mode hint. Default is "keyword" (Google-style lexical match). '
                                'Use "neural" only if semantic recall is essential (e.g., long, fuzzy queries).')
                        },
                        'num_results': {
                            'type': 'integer',
                            'description': 'The number of results to return (1-25). '
                                           'Choose a value appropriate to the query complexity (e.g., 10)',
                        },
                        'start_published_date': {
                            'type': 'string',
                            'description': 'ISO date (YYYY-MM-DD). Only return results '
                                           'published on/after this date.',
                        },
                        'end_published_date': {
                            'type': 'string',
                            'description': 'ISO date (YYYY-MM-DD). Only return results '
                                           'published on/before this date.',
                        },
                        'research_goal': {
                            'type': 'string',
                            'description': 'The goal of the research and additional research directions'
                        }
                    },
                    'required': ['query', 'num_results', 'research_goal']
                },
                'description': f'List of Exa-style queries, max of {num_queries}'
            }
        }

    def get_rewrite_prompt(self) -> str:
        return (
            f'生成search request，具体要求为： '
            f'\n1. 必须符合以下arguments格式：{self.get_args_template()}'
            f'\n2. 其中，query参数的值直接使用用户原始输入，即：{self.user_prompt}'
            f'\n3. 参数需要符合搜索引擎的要求，num_results需要根据实际问题的复杂程度来估算，最大25，最小1,对于复杂的问题，num_results的值需要尽量大；'
            f'\n4. start_published_date和end_published_date需要根据实际问题的时间范围来估算，默认均为None。'
            f'当前日期为：{datetime.now().strftime("%Y-%m-%d")}')

    def create_request(self, search_request_d: Dict[str,
                                                    Any]) -> ExaSearchRequest:
        return ExaSearchRequest(**search_request_d)


class SerpApiSearchRequestGenerator(SearchRequestGenerator):
    """中文学习注释：
    SerpApi 的请求生成器。SerpApi 是 Google 风格搜索，
    LLM 需要把中文查询翻译为英文 + 加 Google 操作符（quotes、OR、-）。

    与 Exa 的关键差异：
    - Exa：query 直接用原始输入；
    - SerpApi：要求 LLM 主动翻译/精简为 Google 风格关键词查询。
    """

    def get_args_template(self) -> str:
        return '{"query": "xxx", "num_results": 20, "location": null}'

    def get_json_schema(self,
                        num_queries: int,
                        is_strict: bool = True) -> Dict[str, Any]:
        return {
            'name': 'search_requests',
            'strict': is_strict,
            'schema': {
                'type': 'array',
                'items': {
                    'type': 'object',
                    'properties': {
                        'query': {
                            'type': 'string',
                            'description': (
                                'Google-style search query. Use operators as needed: '
                                'quotes for exact phrases ("..."), OR, "-" to exclude terms '
                                '(Note that Chinese phrases do not require quotation marks).\n'
                                'Date limits supported via before:YYYY-MM-DD and after:YYYY-MM-DD. '
                                'Unless absolutely required for the search objective, do not apply '
                                'domain scoping (e.g., site:) or advanced operator filters (e.g., '
                                'intitle:, filetype:). Prefer simpler, recall-oriented keyword formulations.')
                        },
                        'num_results': {
                            'type': 'integer',
                            'description': 'The number of results to return (1-25). '
                                           'Choose a value appropriate to the query complexity (e.g., 10)',
                        },
                        'location': {
                            'type': 'string',
                            'description': 'The location to search for the query, default is null',
                        },
                        'research_goal': {
                            'type': 'string',
                            'description': 'The goal of the research and additional research directions'
                        }
                    },
                    'required': ['query', 'num_results', 'research_goal']
                },
                'description': f'List of SERP queries, max of {num_queries}'
            }
        }

    def get_rewrite_prompt(self) -> str:
        return (
            f'生成search request，具体要求为： '
            f'\n1. 必须符合以下arguments格式：{self.get_args_template()}'
            f'\n2. 其中，query参数的值通过分析用户原始输入中的有效问题部分生成，即{self.user_prompt}，要求为精简的Google风格关键词查询，'
            f'例如，用户输入"请帮我查找2023年发表的关于大语言模型在医疗领域应用的最新研究"，则query参数的值应为"large language model medical applications 2023"；'
            f'\n3. 参数需要符合搜索引擎的要求，num_results需要根据实际问题的复杂程度来估算，最大25，最小1；'
            f'\n4. location参数用于指定搜索位置，如"Austin,Texas"，如不需要特定位置可设为null')

    def create_request(
            self, search_request_d: Dict[str, Any]) -> SerpApiSearchRequest:
        return SerpApiSearchRequest(**search_request_d)


class ArxivSearchRequestGenerator(SearchRequestGenerator):
    """中文学习注释：
    ArXiv 的请求生成器，用 arXiv 高级搜索语法。

    ArXiv 特殊性：
    - 仅支持英文（学术界以英文为主）；
    - 用 field prefix（all:/ti:/au:/abs:）和布尔运算符；
    - 不支持模糊语义检索，必须精确匹配元数据。

    所以 prompt 比另两个引擎更细致：分三步指导 LLM 完成翻译 + 语法构建 + 生成请求。
    这种"分步引导"模式比一次性给所有要求更适合复杂任务，让 LLM 按步骤思考。
    """

    def get_args_template(self) -> str:
        return '{"query": "xxx", "num_results": 20}'

    def get_json_schema(self,
                        num_queries: int,
                        is_strict: bool = True) -> Dict[str, Any]:
        return {
            'name': 'search_requests',
            'strict': is_strict,
            'schema': {
                'type': 'array',
                'items': {
                    'type': 'object',
                    'properties': {
                        'query': {
                            'type': 'string',
                            'description': (
                                'An English arXiv advanced search string: core scholarly concepts from the user\'s natural-language '
                                'input have been translated into standard English terms; use field prefixes (all:, ti:, au:, abs:) '
                                'and Boolean operators AND/OR/ANDNOT appropriately; wrap multi-word terms in double quotes to form '
                                'exact phrases; keep the query concise, executable, and precise to maximize relevant recall while '
                                'minimizing noise. Example: all:("large language model" AND retrieval) ANDNOT ti:survey')
                        },
                        'num_results': {
                            'type': 'integer',
                            'description': 'The number of results to return (1-25). '
                                           'Choose a value appropriate to the query complexity (e.g., 10)',
                        },
                        'sort_strategy': {
                            'type': 'string',
                            'description': 'The sort strategy to use for the query, '
                                           'chose from "relevance", "lastUpdatedDate", "submittedDate"',
                        },
                        'sort_order': {
                            'type': 'string',
                            'description': 'The sort order to use for the query, chose from "descending" or "ascending"',
                        },
                        'research_goal': {
                            'type': 'string',
                            'description': 'The goal of the research and additional research directions'
                        }
                    },
                    'required': ['query', 'num_results', 'research_goal']
                },
                'description': f'List of ArXiv-style queries, max of {num_queries}'
            }
        }

    def get_rewrite_prompt(self) -> str:
        return (
            f'你是一位顶尖的学术研究助手，精通arXiv搜索引擎的高级语法。'
            f'\n你的任务是将用户的中文日常语言查询，转换成一个为arXiv API准备的、结构化、精确且高效的英文搜索请求。请严格遵循以下步骤和原则：'
            f'\n第一步：**核心概念提炼与翻译**'
            f'\n1. **识别核心概念**：分析用户的原始输入: "{self.user_prompt}"，找出其中关键的学术概念、技术术语或研究方向。'
            f'\n2. **转换为英文术语**：将这些中文核心概念准确地翻译成标准的英文术语。例如，"大语言模型"应转换为"large language model"。'
            f'\n第二步：**构建高效的arXiv查询语句**'
            f'\n运用arXiv的高级搜索语法来组合英文术语，以实现最大程度的精确召回，同时避免返回不相关的结果。关键语法包括：'
            f'\n1. **字段前缀 (Field Prefixes)**：在每个关键词前加 `all:`，或按需使用 `ti:` (标题), `au:` (作者), `abs:` (摘要) 来限定搜索范围'
            f'\n2. **布尔运算符 (Boolean Operators)**：使用 `AND`, `OR`, `ANDNOT` 来构建逻辑关系。`AND` 用于缩小范围，`OR` 用于扩大范围。'
            f'\n3. **精确短语 (Exact Phrases)**：将由多个单词组成的术语放入双引号 `""` 中。'
            f'\n4. **简洁性**：查询语句应简洁有力，避免使用过于复杂的语法组合导致无法召回。'
            f'\n第三步：**生成最终请求**'
            f'\n现在，基于以上所有原则和范例，为用户的原始输入"{self.user_prompt}"生成最终的搜索请求。'
            f'\n1. 将你构建的、最优的英文查询语句填入query参数。'
            f'\n2. num_results参数的值必须在1到25之间，请选择一个适合问题复杂程度的值，比如10。'
            f'\n3. 必须符合以下arguments格式: {self.get_args_template()}')

    def create_request(self,
                       search_request_d: Dict[str, Any]) -> ArxivSearchRequest:
        return ArxivSearchRequest(**search_request_d)


def get_search_request_generator(engine_type: SearchEngineType,
                                 user_prompt: str) -> SearchRequestGenerator:
    """
    Get the corresponding search request generator

    Args:
        engine_type (SearchEngineType): The type of search engine
        user_prompt (str): User prompt text

    Returns:
        SearchRequestGenerator: Instance of a search request generator

    Raises:
        ValueError: When an unsupported search engine type is provided

    中文学习注释：
    工厂函数：按引擎类型分发到具体生成器。

    显式 ValueError 而非默认值：未知引擎应该早暴露问题，避免悄悄回退掩盖配置错误。
    """
    if engine_type == SearchEngineType.EXA:
        return ExaSearchRequestGenerator(user_prompt)
    elif engine_type == SearchEngineType.SERPAPI:
        return SerpApiSearchRequestGenerator(user_prompt)
    elif engine_type == SearchEngineType.ARXIV:
        return ArxivSearchRequestGenerator(user_prompt)
    else:
        raise ValueError(f'Unsupported search engine type: {engine_type}')
