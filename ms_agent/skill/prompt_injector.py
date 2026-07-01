# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块负责把 Skills 子系统的状态"翻译"成 system prompt 文本，注入给 LLM。

为什么独立成模块：
- skill 的元信息存在 SkillCatalog 中，但 LLM 看不到 dict —— 需要一个"渲染器"把 Catalog 状态转 markdown；
- 把"how to render skill prompt"与"how to manage skills"解耦，未来可改提示词风格而不动 Catalog；
- 集中处理 always-skill（永久注入全文）vs summary（按需 skill_view 拉取详情）两种注入策略。

架构意义：
- 在 LLMAgent 构造 system prompt 时被调用，是 Skills 子系统对外的最重要接口之一；
- progressive disclosure 思想：默认只暴露 skill 摘要，避免 token 浪费，详情按需拉取；
- 与 skill_tools.py 配合：本模块注入"我有这些 skill 可用"，skill_tools 提供 skill_view 工具让 LLM 拉详情。
"""
import re


class SkillPromptInjector:
    """Builds the skill section to inject into the system prompt.

    SkillPromptInjector 是 Skills 子系统与 LLMAgent 的衔接层。
    它读取 Catalog 中已加载的 skill，构造一段 markdown 文本，注入到 system prompt 末尾。

    设计哲学：
    - 摘要先行（progressive disclosure）：默认只让模型看到 skill 的 name/description，详情靠 skill_view 工具按需取；
    - always 类 skill 全文注入：当一个 skill 被声明为 always:true 时直接把 SKILL.md 内容附加到 system prompt，作为永久行为约束。

    # 可用技能
您可以使用各种专业技能来扩展您的能力。
每项技能都包含一系列指令和资源，用于处理特定任务。
**如何使用技能：**
1. 查看下方的技能概要，找到您需要的技能。
2. 调用 `skill_view(skill_id)` 函数查看技能的完整说明。
3. 使用您可用的工具（例如代码执行、文件操作、网络搜索等）按照技能说明进行操作。
4. 除非您确实需要技能的指导，否则请勿调用 `skill_view` 函数。

    本类是无状态的"渲染器"：每次调用 build_skill_prompt_section 都从 Catalog 读取最新状态，
    不缓存中间结果。这样 skill 增删改后下次拼装 prompt 时立即生效。

    两段式 prompt 结构：
    - Active Skills 段：always-active skill 的全文（去 frontmatter）；模型必读必遵；
    - Available Skills 段：所有启用 skill 的摘要 bullet 列表；模型按需 skill_view。

    为什么不全文注入所有 skill：
    - skill 多时全部注入会撑爆 context；
    - LLM 一次任务通常只用 1-2 个 skill，详情按需取更划算；
    - 这种 progressive disclosure 是 Anthropic Skills 协议推荐做法。
    """

    # 摘要段标题：告诉 LLM"这里有 skill 可用 + 怎么用"
    SKILL_SECTION_HEADER = """# Available Skills

You have access to specialized skills that extend your capabilities.
Each skill is a set of instructions and resources for handling specific tasks.

**How to use skills:**
1. Review the skill summaries below to find relevant skills.
2. Call `skill_view(skill_id)` to read the full instructions of a skill.
3. Follow the skill's instructions using your available tools (code execution, file operations, web search, etc.).
4. Do NOT call `skill_view` unless you actually need the skill's guidance.
"""  # 上方常量是注入到 system prompt 的"使用说明"，告诉模型如何与 skills 子系统协作。

    # always-active skill 段标题：明确告诉 LLM"这些是永久指令，必须遵守"
    ALWAYS_SKILLS_HEADER = (
        "# Active Skills\n\n"
        "The following skills are always active. Follow their instructions.\n")  # always 类 skill 段落的标题文本。

    def __init__(self, catalog):
        # 保存 SkillCatalog 引用，所有数据来自 Catalog 的实时状态。
        # 中文学习注释：依赖注入而非全局变量，便于测试时传入 mock catalog。
        self._catalog = catalog

    def build_skill_prompt_section(self) -> str:
        """Build the skill section for system prompt injection.

        Returns empty string when no skills are available.

        组装顺序：
        1. always-active skills：全文（去 frontmatter）注入，模型必读必遵；
        2. 全部启用 skill 的摘要 bullet 列表：作为索引让模型选择性 skill_view。

        当没有任何启用 skill 时返回空串，避免在 system prompt 中加入空段落。

        中文学习注释：
        本方法是模块对外的核心接口，被 LLMAgent 在拼 system prompt 时调用。
        返回空串而非 None 是关键设计：上层可直接 `system_prompt += build_skill_prompt_section()`
        无需判空，简化调用方代码。
        """
        parts = []

        # Part 1: always-active skills (full body injection)
        # always 段落的核心思路：把 skill 当成永久"补充指令"，与系统提示词共同生效。
        always_skills = self._catalog.get_always_skills()
        if always_skills:
            parts.append(self.ALWAYS_SKILLS_HEADER)
            for sid, skill in always_skills.items():
                # 去掉 SKILL.md 的 frontmatter（YAML 元信息），只注入正文
                content = self._strip_frontmatter(skill.content)
                parts.append(f"## {skill.name}\n\n{content}\n")

        # Part 2: summary index of all enabled skills
        # 摘要索引段落：触发 progressive disclosure，模型可主动 skill_view 取详情。
        summary = self._catalog.get_skills_summary()
        if summary:
            parts.append(self.SKILL_SECTION_HEADER)
            parts.append(summary)
            parts.append("")

        return "\n".join(parts)

    @staticmethod
    def _strip_frontmatter(content: str) -> str:
        """Remove YAML frontmatter from markdown content.

        always 类 skill 注入时只需要正文，frontmatter 是 Catalog 元信息载体，对模型无用且会引起 prompt 污染，
        因此用与 SkillSchemaParser 一致的正则去除。

        中文学习注释：
        正则解释：
        - ^---\\s*\\n：匹配开头的 --- 行（YAML frontmatter 起始）；
        - .*?：非贪婪匹配 frontmatter 内容；
        - \\n---\\s*\\n：匹配结尾的 --- 行；
        - re.DOTALL 让 . 匹配换行，配合非贪婪只去除第一段 frontmatter。

        为什么 staticmethod：纯字符串处理，不依赖 self，标静态便于单测和复用。
        """
        return re.sub(
            r'^---\s*\n.*?\n---\s*\n', '', content,
            flags=re.DOTALL).strip()
