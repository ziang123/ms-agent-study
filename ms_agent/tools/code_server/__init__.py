"""
中文学习注释（模块概览）：
本模块是 code_server 子工具集的入口，提供基于 LSP 协议的代码诊断能力。

为什么独立成子包：
- LLM 写代码后需要静态检查（类型错误、import 缺失、语法问题）；
- 通过 LSPCodeServer 统一封装多种语言的 LSP 后端（typescript / pyright / jdtls）；
- 让"写代码 → 诊断 → 修错"形成闭环，无需依赖 IDE。

架构意义：
- 在 ms-agent 中是"代码生成可靠性"的关键基础设施；
- 与 capabilities/wrappers/lsp_code_server 配合：tools 层是底层实现，capabilities 层是 LLM 工具暴露。
"""
from .lsp_code_server import LSPCodeServer

__all__ = ['LSPCodeServer']
