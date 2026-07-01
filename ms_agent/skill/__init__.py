# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块是 ms-agent skill 系统的"对外门面"，把 skill 子系统的所有公共 API 集中导出。

skill 系统是什么：
- skill = 一个目录（含 SKILL.md 元数据 + 脚本/资源），把"专业能力"打包成可复用单元；
- 例如：一个 "data_analysis" skill 可能包含 SKILL.md（描述）+ analyze.py（脚本）+ template.md（模板）；
- LLM 通过 skill 系统可以"发现 → 查看 → 调用"这些能力。

为什么独立成模块：
- skill 子系统由 7 个组件组成（schema/sources/loader/catalog/prompt_injector/skill_tools），需要门面统一暴露；
- 让上层（LLMAgent）只需 `from ms_agent.skill import SkillCatalog, ...` 即可使用；
- 方便后续重构：内部模块拆分不影响外部 import 路径。

架构组件（按调用链顺序）：
1. SkillSchema/SkillFile：单个 skill 的元数据数据结构（描述/参数/版本等）；
2. SkillSource：skill 来源描述（本地路径/ModelScope repo/HTTP URL 等）；
3. SkillLoader：从 source 加载 skill 文件并解析为 SkillSchema；
4. SkillCatalog：所有 skill 的中央索引（id → SkillSchema 映射），支持白名单/黑名单过滤；
5. SkillPromptInjector：把 catalog 转成 system prompt 片段，告诉 LLM"有哪些 skill 可用"；
6. SkillToolSet：把 skill 包装成 LLM 可调用的工具（skills_list / skill_view / skill_manage）；

完整链路：sources → loader → catalog → injector + toolset → 注入到 LLMAgent。
"""
from .catalog import SkillCatalog
from .loader import SkillLoader, load_skills
from .prompt_injector import SkillPromptInjector
from .schema import SkillFile, SkillSchema, SkillSchemaParser
from .skill_tools import SkillToolSet
from .sources import SkillSource, SkillSourceType, parse_skill_source

# __all__：显式列出对外公共 API，避免 import * 拉入内部实现细节
__all__ = [
    'SkillSchema',
    'SkillSchemaParser',
    'SkillFile',
    'SkillLoader',
    'load_skills',
    'SkillSource',
    'SkillSourceType',
    'parse_skill_source',
    'SkillCatalog',
    'SkillPromptInjector',
    'SkillToolSet',
]
