# flake8: noqa
"""
中文学习注释（模块概览）：
本模块是 Exa 搜索引擎的入口，封装 Exa.ai 搜索 API。

为什么独立成子包：
- Exa 是基于神经搜索的引擎，对语义理解优于传统关键词引擎；
- 适合需要"找出语义相关而非字面匹配"的场景（如学术 / 长尾问题）；
- 与 arxiv（学术）、serpapi（通用 web）形成互补。
"""
from ms_agent.tools.search.exa.schema import ExaSearchRequest, ExaSearchResult
from ms_agent.tools.search.exa.search import ExaSearch
