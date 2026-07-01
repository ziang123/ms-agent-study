# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（包概览）：
本包封装"prompt 文件解析与应用"能力，让用户可以把 system/user prompt 写在外部文件中。

为什么独立成包：
- prompt 文件管理是独立关注点：与 Agent / LLM 业务流程解耦；
- 支持 yaml/markdown 等多种格式；
- 让 prompt 工程化：可以在 git 中版本管理 prompt 文件。

公共 API：
- apply_prompt_files：把外部 prompt 文件应用到 config；
- resolve_prompt_file：解析单个 prompt 文件路径与内容。

架构意义：
- 让 prompt 与代码分离，便于非技术人员（产品/运营）独立编辑 prompt；
- 是"prompt 即配置"思想的具体实现。
"""
from .file_resolver import apply_prompt_files, resolve_prompt_file
