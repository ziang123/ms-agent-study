"""
中文学习注释（包概览）：
本包封装代码沙箱（Sandbox）能力，让 Agent 能在受控环境中执行不可信代码。

为什么独立成包：
- 沙箱属于"高风险代码执行"领域，需要独立隔离的实现；
- 当前包含 EnclaveSandbox（基于 enclave 技术的安全沙箱）；
- 未来可能扩展更多沙箱实现（Docker/Firecracker 等），共享同一接口。

架构意义：
- 是 ms-agent code_agent 与 code_executor 的"安全底座"；
- 通过沙箱隔离用户代码与主进程，防止恶意 / bug 代码影响 Agent 主流程；
- 与 trust_remote_code 的安全闸门搭配使用，构成多层防御。
"""
from .sandbox import EnclaveSandbox

# __all__：仅暴露 EnclaveSandbox，其他实现细节保持内部
__all__ = ['EnclaveSandbox']
