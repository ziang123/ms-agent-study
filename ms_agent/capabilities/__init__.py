# Copyright (c) ModelScope Contributors. All rights reserved.
"""ms-agent Capability Gateway.

Provides a unified abstraction layer that packages ms-agent's internal
capabilities (projects, components, and atomic tools) into a registry
accessible via Python API, MCP Server, or Skill-based discovery.

Quick start::

    from ms_agent.capabilities import create_registry

    registry = create_registry()

    # Discover capabilities
    caps = registry.discover(tags=["research"])

    # Invoke a capability
    result = await registry.invoke("replace_file_contents", {
        "path": "main.py",
        "source": "old_text",
        "target": "new_text",
    })

中文学习注释（模块概览）：
本模块是 capability 系统的"对外门面"，把内部能力（filesystem / lsp_code_server / deep_research / web_search / agent_delegate）
统一注册到 CapabilityRegistry，对外暴露三大入口：
    - CapabilityDescriptor：能力的元数据描述（id/name/parameters/tags）；
    - CapabilityRegistry：能力注册中心（discover/invoke/get 等查询入口）；
    - create_registry：工厂方法，一次性把所有内置 wrapper 注册到 registry。

为什么独立成模块：
- 把"框架内部能力"和"对 LLM 暴露的工具"解耦：用户用 capabilities 不需要关心 ToolManager；
- 提供统一接口（Python API / MCP Server / Skill discovery）；
- 延迟导入：wrapper 模块按需加载，避免启动时间过长（如 LSP 等重型依赖）。

架构意义：
- capability 系统位于 ms-agent 的"能力层"，介于 tools/（具体实现）与 LLM agent（消费方）之间；
- 通过 capability 抽象，可以把同一能力同时暴露为：Python 函数 / MCP server tool / skill；
- 是"一次实现，多端复用"的关键基础设施。
"""

from __future__ import annotations
from typing import Any

from ms_agent.capabilities.descriptor import CapabilityDescriptor
from ms_agent.capabilities.registry import CapabilityRegistry


def create_registry(config: Any = None) -> CapabilityRegistry:
    """Create a :class:`CapabilityRegistry` with all built-in capabilities.

    Each wrapper module under ``ms_agent.capabilities.wrappers`` registers
    its capabilities into the shared registry.  Wrapper imports are deferred
    so that heavyweight dependencies (e.g. LSP servers) are only loaded when
    their capabilities are actually invoked.

    中文学习注释：
    工厂方法：创建一个新的 CapabilityRegistry 并把所有内置能力注册进去。

    关键设计：
    1. 延迟导入 wrappers：在函数内 import，避免模块加载时拉入重型依赖；
    2. 顺序注册：filesystem → lsp → deep_research → web_search → agent_delegate；
       注册顺序影响 list_capabilities 返回的默认顺序；
    3. 每个 wrapper 自带 register_all 方法，封装"我有哪些能力"的注册逻辑。

    config 参数：传给 wrapper 的可选配置（如 LSP server 路径、搜索 API key 等），
    某些 wrapper 可能根据 config 决定是否注册某些能力。
    """
    registry = CapabilityRegistry()

    # 延迟导入：只有调用 create_registry 时才真正加载 wrappers，节省启动时间
    from ms_agent.capabilities.wrappers import (
        agent_delegate,
        deep_research,
        filesystem,
        lsp_code_server,
        web_search,
    )

    # 各 wrapper 自管理"我有哪些能力"，集中通过 register_all 注册到 registry
    filesystem.register_all(registry, config)
    lsp_code_server.register_all(registry, config)
    deep_research.register_all(registry, config)
    web_search.register_all(registry, config)
    agent_delegate.register_all(registry, config)

    return registry


# __all__ 显式列出对外可见的对象：让 `from xxx import *` 行为可控
__all__ = [
    'CapabilityDescriptor',
    'CapabilityRegistry',
    'create_registry',
]
