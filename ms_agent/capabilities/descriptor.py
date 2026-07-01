# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块定义 capability 系统的核心数据结构 CapabilityDescriptor，
描述"任意一个 ms-agent 能力"的元数据。

为什么独立成模块：
- 元数据定义只有数据结构，无业务逻辑，独立成模块便于被多个使用方导入；
- 不依赖任何重型组件，import 开销极低；
- 是 capability 系统的"协议级"定义，所有 wrapper / registry / MCP server 都以它为契约。

架构意义：
- CapabilityDescriptor 是 capability 系统的"DTO"（Data Transfer Object）；
- 通过统一的 descriptor，能力可以被以多种方式发现和调用：
    - Python API：registry.invoke(name, args)
    - MCP Server：to_mcp_tool() 转 MCP 协议
    - Skill：Skill 系统可以读取 descriptor 自动生成 prompt 描述
- 三种粒度（project/component/tool）允许同一框架内表达"端到端工作流"和"原子工具"。
"""
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class CapabilityDescriptor:
    """Uniform descriptor for any ms-agent capability at any granularity.

    Three granularity levels:
      - project:   Full workflow (e.g. deep_research end-to-end)
      - component: Standalone subsystem (e.g. LSPCodeServer, EvidenceStore)
      - tool:      Atomic operation (e.g. replace_file_contents)

    中文学习注释：
    任意 ms-agent 能力的统一描述符，支持三种粒度：

    粒度划分（granularity）：
    - project：端到端 workflow（如完整的 deep_research 研究流程）；
    - component：独立子系统（如 LSPCodeServer、EvidenceStore）；
    - tool：原子操作（如 replace_file_contents）。
    这种分层让 LLM/UI/MCP 客户端可以选择不同抽象级别的能力来调用。

    字段含义：
    - name / version：能力的唯一标识与版本（用于兼容性检查）；
    - summary / description：summary 给 LLM 当 prompt，description 给开发者看；
    - input_schema / output_schema：JSON Schema 描述参数和返回值结构；
    - tags：分类标签（如 'research'/'code'/'web'），便于 discover 时过滤；
    - estimated_duration：预估耗时（seconds/minutes/hours），LLM 据此决定是否拆分；
    - parent / sub_capabilities：层级关系，支持 project → component → tool 的树形组织；
    - requires：依赖的环境要求（如 'lsp_server', 'api_key' 等）。
    """

    name: str
    version: str
    granularity: Literal['project', 'component', 'tool']

    summary: str
    description: str

    input_schema: dict
    output_schema: dict = field(default_factory=dict)

    tags: list[str] = field(default_factory=list)
    # estimated_duration：让上层规划器能据此决定是否需要拆分长任务、是否给用户进度提示
    estimated_duration: Literal['seconds', 'minutes', 'hours'] = 'seconds'

    # 层级关系：parent 指向所属 project/component；sub_capabilities 列出子能力
    # 用于实现 capability 树状导航（如 deep_research → research_workflow → web_search → fetch_url）
    parent: str | None = None
    sub_capabilities: list[str] = field(default_factory=list)

    # requires：环境依赖（如 LSP server、API key、特定 Python 包），
    # registry 调度时可据此提前校验并给出清晰错误
    requires: dict = field(default_factory=dict)

    def to_mcp_tool(self) -> dict:
        """Convert to MCP Tool schema dict.

        中文学习注释：
        把 capability descriptor 转换为 MCP（Model Context Protocol）协议的 tool 描述。

        MCP Tool 标准字段：
        - name：工具名（必须唯一）；
        - description：工具描述，会被 LLM 读取以决定何时调用；
        - inputSchema：参数 JSON Schema。

        注意：用 summary 而非 description 作为 MCP description，
        因为 summary 更紧凑，适合放进 LLM 的 system prompt（节省 token）。
        """
        return {
            'name': self.name,
            'description': self.summary,
            'inputSchema': self.input_schema,
        }
