# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块预留为 Claude provider 的独立实现位置（与 anthropic_llm.py 区分）。

当前状态：
- 仅有占位 TODO，未实际实现；
- 实际的 Anthropic Claude 调用已经在 anthropic_llm.py 中通过 Anthropic 类实现；
- 该文件保留是为了未来如果需要单独抽象 Claude 高阶能力（如 prompt caching/streaming reasoning 等独立细节），
  可以在此扩展，避免污染主 anthropic_llm.py。

架构意义：
- 占位文件：体现了"按 provider 拆分"的目录组织策略；
- 真正的 Claude 实现请参见 ms_agent/llm/anthropic_llm.py。
"""
# TODO
