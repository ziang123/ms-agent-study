# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块把 Skills 子系统"工具化"——让 LLM 能通过标准 tool 调用浏览/查看/管理 skill。

为什么独立成模块：
- LLM 可访问的"工具"是 ms-agent 的核心抽象（tools/base.py 定义 ToolBase）；
- 把 skill 索引/详情/管理转化为标准 tool，避免引入新协议，与 MCP 工具、文件工具共享同一执行栈；
- 与 SkillPromptInjector 配合实现"摘要先行 + 按需取详情"的渐进式策略：
  · system prompt 中只有摘要列表；
  · 模型用 skills_list/skill_view 主动取详情，避免 token 浪费。

架构意义：
- 在 Skills 子系统中提供 LLM 可调用的入口（与 PromptInjector 提供 prompt 注入互补）；
- 安全设计：skill_manage 默认关闭，避免被 prompt injection 滥用做删除操作；
- 路径越权防护：skill_view 读子文件时严格限定在 skill 根目录内。

关键设计：
- 三工具按"低风险 → 高风险"渐进暴露：list（只读）→ view（读详情）→ manage（写操作）；
- manage 仅作用于 USER_SKILLS_DIR/custom，不允许动内置 skill；
- _check_requirements：自动检测环境变量缺失，让模型在执行 skill 前自检准入条件。
"""
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

from ms_agent.tools.base import ToolBase
from ms_agent.utils.logger import get_logger

from .catalog import USER_SKILLS_DIR
from .schema import SkillSchemaParser

logger = get_logger()


class SkillToolSet(ToolBase):
    """Exposes skill discovery and management as standard tools
    registered through ToolManager.

    Provided tools:
      - skills_list:  browse available skills
      - skill_view:   read full skill content or attached files
      - skill_manage: create / edit / delete skills (optional)

    SkillToolSet 是把 Skills 子系统"工具化"的关键组件。
    它继承 ToolBase，因此可以被 ToolManager 当成普通工具集合处理：
    1. 通过 _get_tools_inner 暴露三个工具的 JSON Schema；
    2. 通过 call_tool 路由到具体处理函数；
    3. 与 MCP 工具、文件工具共享统一并发限流、超时控制。

    架构意义：
    - 把 skill 索引 / 详情 / 管理转化为 LLM 可调用的标准 tool，避免引入新协议；
    - 与 SkillPromptInjector 配合实现"摘要先行 + 按需取详情"的渐进式策略；
    - skill_manage 默认关闭，避免被 prompt injection 滥用做删除操作。

    中文学习注释：
    继承 ToolBase 是关键设计：让 SkillToolSet 与 MCP 工具、文件工具共享同一注册流程。
    LLMAgent 不需要为 skill 单独写支持，只需把 SkillToolSet 当成普通 ToolBase 加入 ToolManager。

    字段含义：
    - TOOL_SERVER_NAME = "skills"：命名空间，最终工具名形如 "skills---skills_list"；
    - _catalog：所有数据来自 SkillCatalog，本类只做协议转换；
    - _enable_manage：安全开关，控制是否暴露写操作工具。
    """

    TOOL_SERVER_NAME = "skills"  # 命名空间名称：ToolManager 会把工具名拼成 "skills---skills_list" 等形式。

    def __init__(self, config, catalog, *, enable_manage: bool = False):
        super().__init__(config)
        self._catalog = catalog  # 工具数据来源：所有查询/写入都走 SkillCatalog。
        self._enable_manage = enable_manage  # 安全开关：默认 False，仅显式启用后才暴露 skill_manage。

    async def connect(self) -> None:
        """ToolBase 协议要求的连接钩子。

        中文学习注释：
        SkillToolSet 不需要 IO 连接（不像 MCP 工具要 spawn 子进程），所以保持空实现；
        Catalog 已在外部初始化，无需在这里再做。
        ToolManager 会按协议调 connect，空实现也得保留。
        """
        pass

    async def cleanup(self) -> None:
        """ToolBase 协议要求的清理钩子，无需释放资源。

        中文学习注释：与 connect 对称，无资源可清理，但协议要求实现。
        """
        pass

    # ------------------------------------------------------------------ #
    #  Tool schema
    # ------------------------------------------------------------------ #

    async def _get_tools_inner(self) -> Dict[str, Any]:
        """构造 Skills 子系统暴露给 LLM 的工具 schema 列表。

    
        三个工具按照"低风险 → 高风险"渐进暴露：
        1. skills_list：只读浏览，可按 tag 过滤；
        2. skill_view：读取详情，需要 skill_id；
        3. skill_manage：写操作（create/edit/delete），仅在 enable_manage=True 时暴露。

        所有 schema 都使用 OpenAI/JSON Schema 标准结构，Tool Manager 会把它们一视同仁地注册到 _tool_index。
        """
        tools = []

        tools.append({
            "tool_name": "skills_list",
            "description": (
                "List all available skills with their names and descriptions. "
                "Use this to discover what skills are available before viewing "
                "their full content."),
            "parameters": {
                "type": "object",
                "properties": {
                    "tag": {
                        "type": "string",
                        "description":
                            "Optional tag to filter skills by category",
                    }
                },
            },
        })  # 工具一：让模型主动浏览 skill 列表，避免 system prompt 中摘要被截断时仍可获得完整索引。

        tools.append({
            "tool_name": "skill_view",
            "description": (
                "View the full content of a skill, including its instructions, "
                "available scripts, references, and resources. "
                "You can also view a specific file within the skill directory. "
                "After reading a skill, follow its instructions using your "
                "available tools."),
            "parameters": {
                "type": "object",
                "properties": {
                    "skill_id": {
                        "type": "string",
                        "description": "The skill identifier",
                    },
                    "file_path": {
                        "type": "string",
                        "description": (
                            "Optional: relative path to a specific file "
                            "within the skill directory (e.g. "
                            "'scripts/search.py'). If omitted, returns "
                            "the main SKILL.md content."),
                    },
                },
                "required": ["skill_id"],
            },
        })  # 工具二：渐进式取详情；不传 file_path 时返回 SKILL.md 主体，传入 file_path 时按相对路径取目录内文件。

        if self._enable_manage:
            # 仅在启用 manage 模式时暴露增删改工具，避免默认配置被滥用。
            tools.append({
                "tool_name": "skill_manage",
                "description": (
                    "Create, edit, or delete a skill. Use this to save "
                    "reusable procedures that you learn during "
                    "conversations."),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["create", "edit", "delete"],
                            "description": "The action to perform",
                        },
                        "skill_id": {
                            "type": "string",
                            "description":
                                "Skill identifier (hyphen-case)",
                        },
                        "content": {
                            "type": "string",
                            "description": (
                                "For create/edit: full SKILL.md content "
                                "including YAML frontmatter"),
                        },
                    },
                    "required": ["action", "skill_id"],
                },
            })

        return {self.TOOL_SERVER_NAME: tools}  # 返回结构遵循 ToolBase 约定：{server_name: tool_list}。

    # ------------------------------------------------------------------ #
    #  Dispatch
    # ------------------------------------------------------------------ #

    async def call_tool(self, server_name: str, *, tool_name: str,
                        tool_args: dict) -> str:
        """ToolBase 的执行入口：把 (server, tool, args) 路由到具体处理函数。

    
        分发逻辑刻意按工具名硬编码，便于阅读与权限审计。
        skill_manage 必须同时满足 self._enable_manage 才会被分发。
        """
        if tool_name == "skills_list":
            return self._handle_skills_list(tool_args)
        elif tool_name == "skill_view":
            return self._handle_skill_view(tool_args)
        elif tool_name == "skill_manage" and self._enable_manage:
            return self._handle_skill_manage(tool_args)
        raise ValueError(f"Unknown skill tool: {tool_name}")

    # ------------------------------------------------------------------ #
    #  skills_list
    # ------------------------------------------------------------------ #

    def _handle_skills_list(self, args: dict) -> str:
        """skills_list 工具的实现。

    
        与 SkillPromptInjector 中的摘要类似，但提供机器可读 JSON 给模型，
        让模型在不依赖 system prompt 摘要的情况下也能列出 skill。
        tag 过滤实现简单：对每个 skill 的 tags 列表做包含判断即可。
        """
        tag_filter = args.get("tag")
        skills = self._catalog.get_enabled_skills()

        if tag_filter:
            # 按 tag 过滤：只保留 tags 字段中包含目标 tag 的 skill。
            skills = {
                sid: s for sid, s in skills.items()
                if tag_filter in (s.tags or [])
            }

        if not skills:
            return "No skills available."

        result = []
        for sid, skill in sorted(skills.items()):
            entry = {
                "skill_id": sid,
                "name": skill.name,
                "description": skill.description,
                "version": skill.version,
                "tags": skill.tags or [],
                "has_scripts": len(skill.scripts) > 0,
                "has_references": len(skill.references) > 0,
            }  # 暴露轻量元数据：足够 LLM 决策是否进一步 skill_view，又不会一次性塞太多内容。
            result.append(entry)

        return json.dumps(
            {"skills": result, "total": len(result)},
            ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------ #
    #  skill_view
    # ------------------------------------------------------------------ #

    def _handle_skill_view(self, args: dict) -> str:
        """skill_view 工具的实现。

        分两种返回形态：
        1. 不传 file_path：返回 SKILL.md 主体 + 子文件清单 + 依赖检查；
        2. 传入 file_path：单文件读取，受路径越权防护保护。

        子文件清单只列名字，不含完整内容，避免一次性把 skill 全部资源读入上下文。
        """
        skill_id = args.get("skill_id", "")
        file_path = args.get("file_path")

        skill = self._catalog.get_skill(skill_id)
        if not skill:
            return json.dumps({"error": f"Skill '{skill_id}' not found"})

        if file_path:
            # 子文件读取分支：进入 _read_skill_file 进行越权检查与读取。
            return self._read_skill_file(skill, file_path)

        result: Dict[str, Any] = {
            "skill_id": skill.skill_id,
            "name": skill.name,
            "description": skill.description,
            "skill_dir": str(skill.skill_path),
            "content": skill.content,
            "linked_files": {
                "scripts": [s.name for s in skill.scripts],
                "references": [r.name for r in skill.references],
                "resources": [
                    r.name for r in skill.resources
                    if r.name not in ("SKILL.md", "LICENSE.txt")
                ],
            },
        }  # 主体响应：SKILL.md 全文 + 文件清单（按 scripts/references/resources 分类）。

        # 附带依赖检查结果（缺少的环境变量、需要的工具列表等），帮助模型主动识别准入条件。
        dep_status = self._check_requirements(skill)
        if dep_status:
            result["requirements_status"] = dep_status

        return json.dumps(result, ensure_ascii=False, indent=2)

    def _read_skill_file(self, skill, file_path: str) -> str:
        """Read a file inside the skill directory with traversal protection.

        路径越权防护是 skill_view 的安全核心：
        1. resolve() 解析符号链接和相对路径；
        2. 与 skill 根目录比较前缀，禁止跳出 skill 目录；
        3. 只用 startswith 判断是基于 resolve 之后路径已经规范化的事实；如果换平台需考虑 case-sensitivity。
        """
        target = (skill.skill_path / file_path).resolve()
        skill_root = skill.skill_path.resolve()

        if not str(target).startswith(str(skill_root)):
            return json.dumps({"error": "Path traversal not allowed"})

        if not target.exists():
            return json.dumps({"error": f"File not found: {file_path}"})

        try:
            content = target.read_text(encoding="utf-8")
            return json.dumps(
                {"file_path": file_path, "content": content},
                ensure_ascii=False)
        except Exception as e:
            return json.dumps({"error": f"Failed to read file: {e}"})

    def _check_requirements(self, skill) -> Optional[dict]:
        """读取 frontmatter.requires 并报告环境变量/工具依赖状态。

    
        ms-agent 约定 skill frontmatter 可包含：
            requires:
              env: [API_KEY1, API_KEY2]
              tools: [file_system, code_executor]

        本方法把"缺失环境变量"与"需要的工具列表"组装成 status 字段返回，
        让模型在执行 skill 前自检准入条件，避免运行时异常。
        """
        frontmatter = SkillSchemaParser.parse_yaml_frontmatter(skill.content)
        if not frontmatter:
            return None

        requires = frontmatter.get("requires", {})
        if not requires:
            return None

        status: Dict[str, Any] = {}
        required_env = requires.get("env", [])
        if required_env:
            missing = [v for v in required_env if v not in os.environ]
            if missing:
                status["missing_env_vars"] = missing

        required_tools = requires.get("tools", [])
        if required_tools:
            status["required_tools"] = required_tools

        return status if status else None

    # ------------------------------------------------------------------ #
    #  skill_manage
    # ------------------------------------------------------------------ #

    def _handle_skill_manage(self, args: dict) -> str:
        """skill_manage 工具的实现：分发 create / edit / delete 三种动作。

    
        管理操作仅作用于用户自定义目录（USER_SKILLS_DIR/custom），
        不允许操作内置 skill，避免破坏框架自带能力。
        """
        action = args.get("action", "")
        skill_id = args.get("skill_id", "")

        if action == "create":
            return self._create_skill(skill_id, args.get("content", ""))
        elif action == "edit":
            return self._edit_skill(skill_id, args.get("content", ""))
        elif action == "delete":
            return self._delete_skill(skill_id)
        return json.dumps({"error": f"Unknown action: {action}"})

    def _create_skill(self, skill_id: str, content: str) -> str:
        """创建 skill：在 custom 目录新建子目录并写入 SKILL.md。"""
        custom_dir = self._get_custom_skills_dir()
        skill_dir = custom_dir / skill_id

        if skill_dir.exists():
            return json.dumps(
                {"error": f"Skill '{skill_id}' already exists"})

        # 校验 frontmatter 必须存在 name + description，否则后续 SkillSchema 构造会失败。
        frontmatter = SkillSchemaParser.parse_yaml_frontmatter(content)
        if (not frontmatter or "name" not in frontmatter
                or "description" not in frontmatter):
            return json.dumps({
                "error":
                    "Invalid SKILL.md: must have YAML frontmatter "
                    "with 'name' and 'description'"
            })

        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")

        # 创建后立即注入 Catalog，让本次会话即可使用。
        skill = self._catalog.add_skill(str(skill_dir))
        if skill:
            return json.dumps({
                "success": True,
                "skill_id": skill.skill_id,
                "message": f"Skill '{skill.name}' created successfully",
            })
        return json.dumps({"error": "Failed to load created skill"})

    def _edit_skill(self, skill_id: str, content: str) -> str:
        """编辑 skill：覆盖 SKILL.md 并触发热重载。"""
        skill = self._catalog.get_skill(skill_id)
        if not skill:
            return json.dumps(
                {"error": f"Skill '{skill_id}' not found"})

        frontmatter = SkillSchemaParser.parse_yaml_frontmatter(content)
        if (not frontmatter or "name" not in frontmatter
                or "description" not in frontmatter):
            return json.dumps({
                "error":
                    "Invalid content: must have YAML frontmatter "
                    "with 'name' and 'description'"
            })

        skill_md_path = skill.skill_path / "SKILL.md"
        skill_md_path.write_text(content, encoding="utf-8")

        # 重新解析当前 skill 目录，更新 Catalog 中的对象。
        reloaded = self._catalog.reload_skill(skill_id)
        if reloaded:
            return json.dumps({
                "success": True,
                "message": f"Skill '{skill_id}' updated successfully",
            })
        return json.dumps({"error": "Failed to reload updated skill"})

    def _delete_skill(self, skill_id: str) -> str:
        """删除 skill：仅允许操作 custom 目录中的 skill。"""
        skill = self._catalog.get_skill(skill_id)
        if not skill:
            return json.dumps(
                {"error": f"Skill '{skill_id}' not found"})

        custom_dir = self._get_custom_skills_dir().resolve()
        if not str(skill.skill_path.resolve()).startswith(str(custom_dir)):
            # 安全约束：禁止删除内置 / hub 安装的 skill，避免破坏依赖。
            return json.dumps(
                {"error": "Can only delete custom skills"})

        shutil.rmtree(skill.skill_path)
        self._catalog.remove_skill(skill_id)

        return json.dumps({
            "success": True,
            "message": f"Skill '{skill_id}' deleted successfully",
        })

    def _get_custom_skills_dir(self) -> Path:
        """获取（必要时创建）用户自定义 skills 目录。"""
        base = USER_SKILLS_DIR / "custom"
        base.mkdir(parents=True, exist_ok=True)
        return base
