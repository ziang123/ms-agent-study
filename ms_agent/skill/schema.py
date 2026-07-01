# Copyright (c) ModelScope Contributors. All rights reserved.
"""
Skill Directory Schema
Defines the data structure and validation logic for Agent Skills.
Each Skill is represented as a self-contained directory with metadata.

中文学习注释（模块概览）：
本文件是 Skills 子系统的"数据模型层"。
它不负责执行 skill，也不负责检索 skill，而是定义：
1. 一个 skill 目录应该长什么样；
2. 如何从 `SKILL.md` 的 YAML frontmatter 中抽取 name/description/version 等元信息；
3. 如何把目录中的脚本、参考文档、资源文件分类成结构化对象。

为什么独立成模块：
- 数据结构定义没有外部依赖（仅 yaml/dataclass），是其他 skill 模块的最底层；
- 解析逻辑集中在 SkillSchemaParser，让 Loader/Catalog 不必关心 SKILL.md 解析细节；
- 三层数据结构（SkillFile → SkillSchema → SkillSchemaParser）职责清晰。

架构意义：
- SkillSchema 是后续 SkillLoader、SkillCatalog、SkillToolSet 的共同数据契约。
- 只要目录能被解析成 SkillSchema，就能被注册、注入 prompt、通过 skill_view 暴露给模型。
- 这体现了 Anthropic Agent Skills 协议的核心思想：skill 是一个自包含目录，而不是单个函数。
"""
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from ms_agent.utils.logger import logger

SUPPORTED_SCRIPT_EXT = ('.py', '.sh', '.js')  # 可执行脚本类型：SkillToolSet 会把这些文件归为 scripts，提示模型可按需读取/执行。
SUPPORTED_READ_EXT = ('.md', '.txt', '.py', '.json', '.yaml', '.yml', '.sh',
                      '.js', '.html', '.xml')  # 可读资源类型白名单，表达 skill 目录可承载的教学/配置/脚本文件范围。


@dataclass
class SkillFile:
    """
    Represents a file within a Skill directory.

    Attributes:
        name: File name (e.g., "SKILL.md", "script.py")
        type: File extension/type (e.g., ".md", ".py", ".js")
        path: Relative path within Skill directory
        required: Whether this file is required

    SkillFile 是 skill 目录中文件级别的元数据封装。
    它不读取文件内容，只记录文件名、扩展名、路径和是否必需。

    架构意义：
    SkillSchema 会把所有 SkillFile 分成 files/scripts/references/resources 四类，
    让 skill_view 能告诉模型：这个 skill 有哪些脚本、参考文档和附加资源。
    """
    name: str
    type: str
    path: Path
    required: bool = False

    def __post_init__(self):
        """
        Validate file attributes after initialization.
        Raises:
            ValueError: If file attributes are invalid

        dataclass 的 __post_init__ 在对象创建后自动执行，适合放最基础的不变量检查。
        这里确保 name/type 非空，避免后续按扩展名分类或展示文件名时出现异常。
        """
        if not self.name:
            raise ValueError('File name cannot be empty')
        if not self.type:
            raise ValueError('File type cannot be empty')

    def to_dict(self):
        """
        Convert SkillFile to dictionary representation.

        Returns:
            Dictionary containing file information
        """
        return {
            'name': self.name,
            'type': self.type,
            'path': str(self.path),
            'required': self.required
        }


@dataclass
class SkillSchema:
    """
    Complete schema for a Skill directory.

    Attributes:
        skill_id: Unique identifier for the Skill
        name: Skill name (max 64 characters)
        description: Skill description (max 1024 characters)
        content: Content of SKILL.md file
        files: List of files in the Skill directory
        skill_path: Absolute path to current skill directory
        version: Skill version (format: v0.1.2, default: latest)
        author: Skill author (optional)
        tags: List of tags for categorization (optional)
        scripts: List of script files (optional)
        references: List of reference documents (optional)

     
    SkillSchema 是一个 skill 被框架识别后的完整内存表示。
    它把 `SKILL.md` 的语义信息（name/description/version/tags）与目录文件信息（scripts/references/resources）合并到一个对象中。

    字段分层：
    - skill_id/name/description/version/tags：用于检索、摘要展示、prompt 注入；
    - content：SKILL.md 原文，用于 skill_view 展示完整指令；
    - files/scripts/references/resources：用于告诉模型可进一步读取哪些材料；
    - skill_path：真实目录路径，用于后续安全读取子文件。

    架构意义：
    SkillCatalog 只存 SkillSchema，不存分散的文件路径和元数据，简化了全局注册和覆盖逻辑。
    """
    skill_id: str  # skill 的唯一 ID，当前由目录名生成，是 Catalog 覆盖与查询的主键。
    name: str  # 面向用户/模型展示的名称，来自 SKILL.md frontmatter。
    description: str  # skill 摘要描述，会被注入 system prompt，直接影响模型是否选择该 skill。
    content: str  # SKILL.md 全文，skill_view 不指定 file_path 时返回它。
    files: List[SkillFile]  # skill 目录下所有未忽略文件的总清单。
    version: str = 'latest'  # 版本号默认 latest；loader 内部可组成 skill_id@version 复合键。
    author: Optional[str] = None  # 可选作者信息，仅用于元数据展示。
    tags: List[str] = field(default_factory=list)  # 分类标签，skills_list 支持按 tag 过滤。
    scripts: List[SkillFile] = field(default_factory=list)  # 可执行脚本文件集合，例如 .py/.sh/.js。
    references: List[SkillFile] = field(default_factory=list)  # 参考文档集合，通常是除 SKILL.md 外的 .md 文件。
    resources: List[SkillFile] = field(default_factory=list)  # 非脚本/非参考文档的附加资源。
    skill_path: Path = field(default_factory=lambda: Path.cwd().resolve())  # skill 根目录绝对路径，后续文件读取以它为安全边界。

    def __post_init__(self):
        """
        Validate schema after initialization.

        Raises:
            ValueError: If schema is invalid

        构造期校验确保最低可用性，避免 Catalog 后续遇到半残的 SkillSchema。
        重点检查：
        - skill_id 不为空（覆盖逻辑依赖它做主键）；
        - name/description 长度上限，防止注入 prompt 时膨胀；
        - 必须包含 SKILL.md，因为它是 skill 协议的核心约定。
        """
        if not self.skill_id:
            raise ValueError('Skill ID cannot be empty')
        if not self.name or len(self.name) > 64:
            raise ValueError('Skill name must be 1-64 characters')
        if not self.description or len(self.description) > 1024:
            raise ValueError('Skill description must be 1-1024 characters')
        if not self.files:
            raise ValueError('Skill must contain at least one file')

        # 必须存在 SKILL.md：它既是 frontmatter 来源，也是 skill_view 默认返回的主体内容。
        has_skill_md = any(f.name == 'SKILL.md' for f in self.files)
        if not has_skill_md:
            raise ValueError('Skill must contain SKILL.md file')

    def validate(self) -> bool:
        """
        Validate the complete Skill schema.

        Returns:
            True if valid, False otherwise
        """
        try:
            # Check directory exists
            if not self.skill_path.exists():
                return False

            # Check all required files exist
            for file in self.files:
                if file.required:
                    file_path = self.skill_path / file.path
                    if not file_path.exists():
                        return False

            # Validate metadata constraints
            if len(self.name) > 64 or len(self.description) > 1024:
                return False

            return True

        except Exception as e:
            logger.error(
                f'Skill validation failed with an unexpected error: {e}')
            return False

    def get_file_by_name(self, name: str) -> Optional[SkillFile]:
        """
        Get a file from the Skill by name.

        Args:
            name: File name to search for

        Returns:
            SkillFile if found, None otherwise
        """
        for file in self.files:
            if file.name == name:
                return file
        return None

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert schema to dictionary representation.

        Returns:
            Dictionary containing all schema information
        """
        return {
            'skill_id':
            self.skill_id,
            'name':
            self.name,
            'description':
            self.description,
            'version':
            self.version,
            'author':
            self.author,
            'tags':
            self.tags,
            'skill_path':
            str(self.skill_path),
            'files': [{
                'name': f.name,
                'type': f.type,
                'path': f.path,
                'required': f.required
            } for f in self.files],
            'scripts':
            self.scripts,
            'references':
            self.references,
            'resources':
            self.resources,
        }


class SkillSchemaParser:
    """
    Parser for extracting and validating Skill schemas from directories.

     
    SkillSchemaParser 是从磁盘目录到 SkillSchema 的转换器。
    它负责把文件系统中的 skill 目录解析为结构化对象，核心流程是：
    1. 找到 `SKILL.md`；
    2. 解析 YAML frontmatter；
    3. 遍历目录文件；
    4. 按扩展名分类为 scripts/references/resources；
    5. 构造 SkillSchema。

    设计意义：
    解析逻辑集中在这里，SkillLoader/Catalog 不需要了解目录细节，只负责加载和注册。
    """

    @staticmethod
    def parse_yaml_frontmatter(content: str) -> Optional[Dict[str, Any]]:
        """
        Parse YAML frontmatter from markdown content.

        Args:
            content: Markdown file content

        Returns:
            Dictionary of frontmatter data, or None if not found

         
        SKILL.md 顶部按 Anthropic Skills 协议放置 YAML frontmatter，例如：

            ---
            name: my-skill
            description: 用于...
            version: v0.1.0
            tags: [doc, generation]
            ---

        这里通过正则匹配三短横线包裹的段落并使用 yaml.safe_load 解析，是绕过完整 markdown 解析器的轻量做法。
        如果 YAML 异常或缺失，返回 None，让上层决定是否跳过该 skill。
        """
        pattern = r'^---\s*\n(.*?)\n---\s*\n'  # 匹配开头的 frontmatter 块；DOTALL 让 .* 跨行。
        match = re.match(pattern, content, re.DOTALL)

        if match:
            yaml_content = match.group(1)
            try:
                return yaml.safe_load(yaml_content)  # safe_load 拒绝任意 Python 对象构造，避免 yaml 反序列化攻击。
            except yaml.YAMLError:
                return None
        return None

    @staticmethod
    def is_ignored_path(p: Path) -> bool:
        """
        Determine if a path should be ignored based on its name or suffix.

        Args:
            p: Path to check

        Returns:
            True if path should be ignored, False otherwise
        """
        ignored_names = {
            '.DS_Store', '__pycache__', '.git', '.gitignore', '.pytest_cache',
            '.mypy_cache'
        }
        ignored_suffixes = {'.pyc', '.pyo'}

        return (p.name in ignored_names) or (p.suffix in ignored_suffixes)

    @staticmethod
    def parse_skill_directory(directory_path: Path) -> Optional[SkillSchema]:
        """
        Parse a Skill directory and create a SkillSchema.

        Args:
            directory_path: Path to Skill directory

        Returns:
            SkillSchema if valid, None otherwise

         
        这是 SkillCatalog 加载流程的关键解析点。
        步骤：
        1. 校验目录存在并且是目录；
        2. 读取 SKILL.md 内容；
        3. 解析 frontmatter 元信息；
        4. 遍历整个目录，把每个文件包装成 SkillFile 并按扩展名分桶；
        5. 用 frontmatter + 文件清单构造 SkillSchema。

        约定：
        - 缺少 SKILL.md 或 frontmatter 中没有 name/description 都会返回 None；
        - 隐藏目录、缓存目录、字节码文件会被 is_ignored_path 跳过；
        - skill_id 直接使用目录名，简单且天然唯一。
        """
        if not directory_path.exists() or not directory_path.is_dir():
            return None

        skill_md_path = directory_path / 'SKILL.md'  # SKILL.md 是 skill 协议的强制入口文件。
        if not skill_md_path.exists():
            return None

        with open(skill_md_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # 解析顶部 YAML frontmatter，提取 name/description/version/tags 等元数据。
        frontmatter = SkillSchemaParser.parse_yaml_frontmatter(content)
        if not frontmatter or 'name' not in frontmatter or 'description' not in frontmatter:
            return None

        # skill_id 由目录名得到：天然按目录组织、人类可读，且 Catalog 覆盖逻辑可直接以它为主键。
        skill_id = directory_path.name

        files = []
        scripts = []
        references = []
        resources = []

        for file_path in directory_path.rglob('*'):  # 递归遍历目录，支持嵌套子目录组织 skill 资源。
            if file_path.is_file():
                if SkillSchemaParser.is_ignored_path(file_path):
                    continue  # 忽略 .git/__pycache__/.DS_Store 等噪声文件。

                file_type = file_path.suffix if file_path.suffix else '.unknown'

                skill_file = SkillFile(
                    name=file_path.name,
                    type=file_type,
                    path=file_path,
                    required=(file_path.name == 'SKILL.md'))  # 只把 SKILL.md 标记为必需，其余文件视场景而定。
                files.append(skill_file)

                # 按扩展名将文件分桶到 scripts / references / resources，便于后续 skill_view 区分展示。
                if skill_file.type in SUPPORTED_SCRIPT_EXT:
                    scripts.append(skill_file)
                elif skill_file.type in ['.md'
                                         ] and skill_file.name != 'SKILL.md':
                    references.append(skill_file)
                else:
                    resources.append(skill_file)

        return SkillSchema(
            skill_id=skill_id,
            name=frontmatter['name'],
            description=frontmatter['description'],
            content=content,
            version=frontmatter.get('version', 'latest'),
            files=files,
            skill_path=directory_path.resolve(),  # 保留绝对路径，作为后续读取子文件时的安全根目录。
            author=frontmatter.get('author'),
            tags=frontmatter.get('tags', []),
            scripts=scripts,
            references=references,
            resources=resources,
        )

    @staticmethod
    def validate_skill_schema(schema: SkillSchema) -> List[str]:
        """
        Validate a Skill schema and return list of errors.

        Args:
            schema: SkillSchema to validate

        Returns:
            List of error messages (empty if valid)
        """
        errors = []

        # Check skill_id
        if not schema.skill_id:
            errors.append('Skill ID is required')

        # Check name length
        if len(schema.name) > 64:
            errors.append('Skill name exceeds 64 characters')

        # Check description length
        if len(schema.description) > 1024:
            errors.append('Skill description exceeds 1024 characters')

        # Check SKILL.md exists
        has_skill_md = any(f.name == 'SKILL.md' for f in schema.files)
        if not has_skill_md:
            errors.append('SKILL.md is required')

        # Check directory exists
        if not schema.skill_path.exists():
            errors.append(f'Directory does not exist: {schema.skill_path}')

        return errors


