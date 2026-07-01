"""
中文学习注释（模块概览）：
本模块是 code 子工具集的入口，封装"代码执行"能力（含沙箱与本地两种模式）。

为什么独立成子包：
- LLM 写完代码需要执行验证（计算结果、画图、跑测试）；
- 沙箱模式（CodeExecutionTool）：用 Docker / 远程沙箱执行，安全隔离；
- 本地模式（LocalCodeExecutionTool）：直接在本机执行，速度快但有风险；
- SandboxManagerFactory：根据 config 选择合适的沙箱后端。

架构意义：
- 在 ms-agent 中是"代码生成可执行性"的核心；
- 与 code_server（LSP 诊断）配合：诊断验证语法，执行验证逻辑；
- 默认推荐沙箱模式，避免 LLM 生成的代码污染主机环境。
"""
from .code_executor import CodeExecutionTool
from .local_code_executor import LocalCodeExecutionTool
from .sandbox_manager import SandboxManagerFactory
