# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本目录是 capability 系统的"实现包装层"（wrappers），每个 wrapper 文件对应一类能力：

- filesystem.py：文件系统能力（read_file / write_file / replace_file_contents 等）；
- lsp_code_server.py：LSP 代码服务（语义符号搜索、跳转、引用查找等）；
- deep_research.py：深度研究 workflow 包装；
- web_search.py：网页搜索能力；
- agent_delegate.py：把 Agent/Workflow 本身包装成可调用能力（嵌套 agent 能力）。

为什么独立成模块：
- 把"能力的具体实现"集中在 wrappers 目录，便于按功能维度浏览；
- 每个 wrapper 自带 register_all 函数，与 registry 解耦；
- 新增能力只需新增一个 wrapper 文件 + 在 capabilities/__init__.py 的 create_registry 中追加一行。

架构意义：
- 是 capability 系统的"实现层"，被 capabilities/__init__.py:create_registry 统一注册；
- 每个 wrapper 是 thin layer：把已有的 tools/workflow/agent 包装成 CapabilityDescriptor 元数据 + invoke 入口。

设计模式：
- Adapter Pattern：把异构的内部能力适配成统一的 capability 接口；
- Registry Pattern：通过 register_all 注册到中央 registry。
"""
