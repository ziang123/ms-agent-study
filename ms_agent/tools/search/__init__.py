"""
中文学习注释（模块概览）：
本模块是搜索引擎子工具集的入口，统一管理多个搜索后端（exa / serpapi / arxiv 等）。

为什么独立成子包：
- 不同业务场景需要不同搜索引擎（学术用 arxiv、通用 web 用 exa/serpapi）；
- 把每种引擎封装成统一接口（继承自 search_base.SearchEngine），上层透明切换；
- 集中提供 search_request_generator 让 LLM 自动改写用户 prompt 为引擎友好的 query。

架构意义：
- 在 ms-agent 中是"信息获取"的核心层，深度研究、问答、引用都依赖它；
- 与 capabilities/wrappers/web_search 配合：tools 层是底层实现，capabilities 层是 LLM 工具暴露。

子模块组织：
- search_base：抽象基类与统一 SearchResult 数据模型；
- search_request：请求生成器（让 LLM 自动改写 query）；
- exa/serpapi/arxiv：各引擎的具体实现；
- websearch_tool / content_optimizer：聚合工具与结果优化。
"""
