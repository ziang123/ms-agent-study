# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块是 skill 系统的"加载层"，介于 SkillSchemaParser（解析单目录）与 SkillCatalog（注册中心）之间。

为什么独立成模块：
- 把"批量加载 + 输入归一化 + 错误容忍"逻辑集中在 SkillLoader，避免 Catalog 处理路径细节；
- 同时支持单 skill 加载和 skills 集合扫描（自动识别"目录是单 skill 还是集合根"）；
- 提供独立的 load_skills 便利函数，让用户无需创建 Loader 即可一行加载。

架构意义：
- 在 skill 加载流水线中位于：sources（来源解析）→ Loader（本模块）→ Catalog（注册）；
- 职责单一：只负责"输入路径列表 → SkillSchema 字典"的转换；
- 通过容错策略（单 skill 解析失败仅 warning）保证整体加载流程的健壮性。
"""
import os
from pathlib import Path
from typing import Dict, List, Optional, Union

from ms_agent.utils.logger import logger

from .schema import SkillSchema, SkillSchemaParser


class SkillLoader:
    """
    Skill loader for loading and managing skills.

    Attributes:
        loaded_skills: Dictionary of loaded skill schemas
        parser: Skill schema parser instance

    中文学习注释：
    SkillLoader 是 SkillCatalog 与 SkillSchemaParser 之间的桥梁。
    它接受多种入参形态（单目录 / 目录列表 / 已构造的 SkillSchema 列表），统一返回 `skill_id@version → SkillSchema` 字典。

    架构意义：
    Catalog 不直接处理路径细节，所有"如何把目录变成 SkillSchema"的工作都收敛在这里。

    设计要点：
    - 内部维护 loaded_skills 累积状态：支持增量加载和后续 list_skills/reload_skill；
    - 错误容忍：单个 skill 加载失败不影响其他 skill；
    - 自动识别"目录是单 skill（含 SKILL.md）还是 skills 集合根"，简化用户使用。
    """

    def __init__(self):
        self.loaded_skills: Dict[str, SkillSchema] = {}  # 累积所有加载过的 skill，主键为 skill_id@version。
        self.parser = SkillSchemaParser()  # 解析器实例：把目录解析为 SkillSchema 的核心组件。

    def load_skills(
        self, skills: Union[str, List[str], List[SkillSchema]]
    ) -> Dict[str, SkillSchema]:
        """
        Load agent skills from various sources.

        Args:
            skills: Single skill directory,
                the root path of skill directories, list of skill directories, list of SkillSchema,
                or skill IDs on the ModelScope hub.

        Returns:
            Dictionary mapping skill_id@version to SkillSchema objects

        中文学习注释：
        加载入口同时兼容三种形态：
        1. 字符串：一个目录或目录集合根；
        2. 字符串列表：多个目录；
        3. SkillSchema 列表：已经构造好的 skill 对象。

        关键判断：
        - 如果路径本身是 skill 目录（包含 SKILL.md），按单个 skill 解析；
        - 如果路径是 skill 集合根目录，扫描其中每个子目录。

        容错策略：
        - 路径不存在仅 warning，不抛异常；
        - 解析失败（坏 SKILL.md）仅 warning，不影响其他 skill；
        - 这种"宽松加载"是大型 skills 库的实用选择。
        """
        all_skills = {}

        if not skills:
            logger.warning('No skills provided to load.')
            return all_skills

        # 入参类型归一化：把字符串、列表、SkillSchema 列表都转换为可迭代列表。
        if isinstance(skills, str):
            skill_list = [skills]
        elif all(isinstance(s, str) for s in skills) or all(
                isinstance(s, SkillSchema) for s in skills):
            skill_list = skills
        else:
            raise ValueError('Invalid skills input type.')

        for skill in skill_list:
            if isinstance(skill, SkillSchema):
                # 已经是 SkillSchema 对象时跳过解析，直接登记。常见于上游已自定义构造 skill 的场景。
                skill_key = self._get_skill_key(skill=skill)
                all_skills[skill_key] = skill
                logger.info(
                    f'Loaded skill from SkillSchema object: {skill_key}')
                continue

            skill_dir: Path = Path(skill)

            if not skill_dir.exists():
                # 容错：路径不存在不报错，仅警告并跳过，避免一处缺失导致整次加载失败。
                logger.warning(f'Path does not exist: {skill_dir} - Skipping.')
                continue

            if self._is_skill_directory(skill_dir):
                # 当前路径本身是 skill 目录：直接解析为单 skill。
                skill_schema = self._load_single_skill(skill_dir=skill_dir)
                if skill_schema:
                    skill_key = f'{skill_schema.skill_id}@{skill_schema.version}'
                    all_skills[skill_key] = skill_schema
            else:
                # 当前路径是 skill 集合根目录：扫描所有子目录，识别每个合法 skill。
                skill_schema_dict: Dict[
                    str, SkillSchema] = self._scan_and_load_skills(skill_dir)
                all_skills.update(skill_schema_dict)

        # 维护 Loader 自身的累积状态，方便 reload_skill / list_skills 使用。
        self.loaded_skills.update(all_skills)

        return all_skills

    def _is_skill_directory(self, path: Path) -> bool:
        """
        Check if a directory is a valid skill directory.

        Args:
            path: Path to check

        Returns:
            True if directory contains SKILL.md file

        中文学习注释：
        识别一个目录是否是 skill 目录的最小标准：包含 SKILL.md 文件。
        与 SkillSchemaParser 解析约定一致，避免扫描错乱。

        简单规则的优势：
        - 性能：仅一次文件 stat，无需读取文件内容；
        - 正确性：SKILL.md 是 skill 协议必备文件，缺失即非 skill；
        - 可预期：用户只需保证目录有 SKILL.md，无需了解其他细节。
        """
        skill_md = path / 'SKILL.md'
        return skill_md.exists() and skill_md.is_file()

    def _load_single_skill(self, skill_dir: Path) -> Optional[SkillSchema]:
        """
        Load a single skill from directory.

        Args:
            skill_dir: Path to skill directory

        Returns:
            SkillSchema object if successful, None otherwise

        中文学习注释：
        单 skill 加载流程：解析 → 校验 → 返回。
        校验失败时只记录 warning，不直接抛错，是为了让一个坏 skill 不影响其它 skill 的加载。

        异常隔离：
        try/except 包裹整个流程，未知异常也只 logger.error，不让 skill 集合加载因单点失败而中断。
        """
        try:
            skill_schema = self.parser.parse_skill_directory(skill_dir)

            if not skill_schema:
                logger.error(f'Failed to parse skill: {skill_dir}')
                return None

            validation_errors = self.parser.validate_skill_schema(skill_schema)
            if validation_errors:
                logger.warning(f'Skill validation warnings ({skill_dir}):')
                for error in validation_errors:
                    logger.warning(f'  - {error}')

            return skill_schema

        except Exception as e:
            logger.error(f'Error loading skill ({skill_dir}): {str(e)}')
            return None

    def _scan_and_load_skills(self, base_path: Path) -> Dict[str, SkillSchema]:
        """
        Scan directory and load all skills found.

        Args:
            base_path: Base directory to scan

        Returns:
            Dictionary mapping skill_id@version to SkillSchema objects

        中文学习注释：
        遍历集合根目录的一级子目录，对每个 skill 目录调用 _load_single_skill。
        采用一级扫描（不递归到孙目录）是为了：
        1. 避免误把 skill 内部资源目录当作另一个 skill；
        2. 加载性能可控；
        3. 与 Anthropic Skills 协议中"扁平 skills 集合"的目录约定保持一致。

        集合目录约定：
        skills/
        ├── skill_a/SKILL.md
        ├── skill_b/SKILL.md
        └── skill_c/SKILL.md
        """
        skills = {}

        if not base_path.is_dir():
            logger.warning(f'Not a valid directory: {base_path}')
            return skills

        for item in base_path.iterdir():
            if item.is_dir() and self._is_skill_directory(item):
                skill = self._load_single_skill(item)
                if skill:
                    skill_key = self._get_skill_key(skill=skill)
                    skills[skill_key] = skill

        return skills

    @staticmethod
    def _get_skill_key(skill: SkillSchema):
        """
        Generate a unique key for a skill based on its ID and version.

        Args:
            skill: SkillSchema object

        Returns:
            Unique skill key in the format 'skill_id@version'

        中文学习注释：
        skill_id@version 是 Catalog 与 Loader 的统一主键。
        即使两个 skill 同 id 但不同版本，也能并存在内存中，方便未来扩展多版本管理。

        命名约定：
        - 单 @ 分隔：易解析、与 npm 包@版本号约定相似；
        - 默认 version='latest'：当用户未声明版本时，避免主键为空。
        """
        return f'{skill.skill_id}@{skill.version}'

    def get_skill(self, skill_key: str) -> Optional[SkillSchema]:
        """
        Get a loaded skill by name.

        Args:
            skill_key: Skill name

        Returns:
            SkillSchema object if found, None otherwise

        中文学习注释：
        按主键查找单个已加载 skill；找不到返回 None 而非抛异常，便于调用方做"if 存在则用"逻辑。
        """
        return self.loaded_skills.get(skill_key)

    def list_skills(self) -> List[str]:
        """
        List all loaded skill names.

        Returns:
            List of skill names

        中文学习注释：
        返回所有 skill 的主键列表，便于诊断/审计/UI 展示。
        """
        return list(self.loaded_skills.keys())

    def get_all_skills(self) -> Dict[str, SkillSchema]:
        """
        Get all loaded skills.

        Returns:
            Dictionary of all loaded skills

        中文学习注释：
        返回 loaded_skills 的拷贝，避免外部直接修改 Loader 内部状态。
        如果数据量大且只读，调用方应直接访问 loader.loaded_skills（节省 copy 开销）。
        """
        return self.loaded_skills.copy()

    def reload_skill(self, skill_path: str) -> Optional[SkillSchema]:
        """
        Reload a skill from its directory.

        Args:
            skill_path: Path to skill directory

        Returns:
            Reloaded SkillSchema object if successful, None otherwise

        中文学习注释：
        热重载单个 skill：用户编辑了 SKILL.md 后无需重启，调本方法即可刷新。

        关键步骤：
        1. 校验目录是有效 skill；
        2. 解析新版 SkillSchema；
        3. 用新版覆盖 loaded_skills 中的旧版（同 skill_id@version 自动覆盖）。
        """
        path_obj = Path(skill_path)

        if not self._is_skill_directory(path_obj):
            logger.error(f'Not a valid skill directory: {skill_path}')
            return None

        skill = self._load_single_skill(path_obj)
        if skill:
            skill_key: str = self._get_skill_key(skill=skill)
            # 同 key 直接覆盖：旧版 SkillSchema 被新版替换
            self.loaded_skills[skill_key] = skill
            logger.info(f'Successfully reloaded skill: {skill.name}')

        return skill


def load_skills(
    skills: Union[str, List[str],
                  List[SkillSchema]]) -> Dict[str, SkillSchema]:
    """
    Convenience function to load skills without creating a SkillLoader instance.

    Args:
        skills: Single skill directory,
            the root path of skill directories, list of skill directories, list of SkillSchema,
            or skill IDs on the ModelScope hub.

    Returns:
        Dictionary mapping skill_id@version to SkillSchema objects

    中文学习注释：
    便利函数：免去创建 SkillLoader 实例的开销，适合"一次性加载、立即使用"的场景。

    内部实现：每次调用都创建新 Loader → 加载 → 返回；
    不复用同一 Loader 是为了避免无心累积状态导致的"幽灵 skill"。
    """
    loader = SkillLoader()
    return loader.load_skills(skills)
