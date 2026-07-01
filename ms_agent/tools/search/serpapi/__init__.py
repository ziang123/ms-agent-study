# flake8: noqa
"""
中文学习注释（模块概览）：
本模块是 SerpApi 搜索引擎的入口，封装 SerpApi 提供的多搜索引擎聚合能力。

为什么独立成子包：
- SerpApi 提供 Google / Bing / DuckDuckGo 等主流搜索的统一 API；
- 比直接抓 Google 更稳定（处理 JS 渲染、反爬虫）；
- 适合"通用 web 搜索 + 真实搜索引擎结果"的场景。
"""
from ms_agent.tools.search.serpapi.schema import (SerpApiSearchRequest,
                                                  SerpApiSearchResult)
from ms_agent.tools.search.serpapi.search import SerpApiSearch
