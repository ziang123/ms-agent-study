# flake8: noqa
"""
中文学习注释（模块概览）：
本模块是 arxiv 搜索引擎的入口，封装 arXiv 学术论文检索能力。

为什么独立成子包：
- 学术研究场景需要专门的论文检索（不能用通用 web 搜索）；
- arXiv 提供免费的论文元数据 API，覆盖物理 / 数学 / 计算机科学等领域；
- 与 exa（神经搜索）、serpapi（通用 web）形成互补，支持"按场景选引擎"。
"""
from ms_agent.tools.search.arxiv.schema import (ArxivSearchRequest,
                                                ArxivSearchResult)
from ms_agent.tools.search.arxiv.search import ArxivSearch
