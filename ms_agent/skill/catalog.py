# Copyright (c) ModelScope Contributors. All rights reserved.
"""
本模块是 Skills 子系统的"运行时中心"，统一管理所有来源的 skill 加载、覆盖、启用与摘要生成。

为什么独立成模块：
- skill 来源很多样（仓库内置 / 用户家目录 / 配置文件 / 工作区自动发现 / ModelScope hub / Git）；
- 需要一个集中的"注册中心"协调多来源加载、处理覆盖关系、对外暴露统一查询接口；
- 把"加载机制"（Loader）与"运行时管理"（Catalog）分离，让 Loader 不关心来源差异，Catalog 不关心解析细节。

架构意义：
- 在 Skills 子系统中位于：Sources（来源解析）→ Loader（目录解析）→ Catalog（注册中心）→ PromptInjector（prompt 注入）；
- 实现"三层加载优先级"：内置 < 用户 < 配置 < 工作区，越靠后注册优先级越高（直接覆盖同 skill_id）；
- 用版本号缓存机制管理摘要，避免高频构造同样的 prompt 片段。

关键设计：
- _skills dict：按 skill_id 索引，覆盖语义直接由 dict 赋值实现；
- _disabled_skills + _whitelist：运行期软过滤，不破坏原始注册数据；
- _cache_version 单调递增：作为摘要缓存失效信号，省去显式同步。
"""
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Set

import requests

from ms_agent.utils.logger import get_logger

from .loader import SkillLoader
from .schema import SkillSchema, SkillSchemaParser
from .sources import SkillSource, SkillSourceType, parse_skill_source

logger = get_logger()

# ModelScope skill hub 的 zip 下载 API：作为 modelscope SDK 的纯 HTTP 兜底
# 中文学习注释：当用户没装 modelscope>=1.35.2 时，仍然能从 hub 拉 skill
MODELSCOPE_SKILL_API = (
    "https://www.modelscope.cn/api/v1/skills/{skill_id}/archive/zip/master")


def _download_skill_zip(skill_id: str, local_dir: str) -> str:
    """Download a skill archive from the ModelScope skill hub and extract it.

    This is a pure-HTTP fallback that does not require ``modelscope>=1.35.2``.
    The directory naming follows the SDK convention: ``<element_name>``.

    中文学习注释：
    纯 HTTP 下载 + 解压 skill zip 包，作为 modelscope SDK 的兜底实现。

    关键步骤：
    1. 用 requests stream=True 流式下载（避免大 zip 一次性占内存）；
    2. 解压到 <local_dir>/<name>，覆盖已存在目录（保证 reload 干净）；
    3. 自动展开"单层包装目录"：很多 zip 解压后是 <name>/<name>/... 的嵌套结构，统一上提一层；
    4. finally 清理临时 zip 文件。

    与 SDK 的差异：完全不依赖 modelscope 包，但功能等价；
    SDK 会做更多元数据缓存，本实现只关心"把文件下下来能解析"。
    """
    url = MODELSCOPE_SKILL_API.format(skill_id=skill_id)
    os.makedirs(local_dir, exist_ok=True)

    # skill_id 格式是 owner/name；本地目录用 name，与 SDK 命名约定一致
    _owner, name = skill_id.split("/", 1)
    skill_dir = os.path.join(local_dir, name)

    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()

    zip_path = os.path.join(local_dir, f"{name}.zip")
    try:
        # 流式写入：8KB 块，避免大文件爆内存
        with open(zip_path, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    fh.write(chunk)

        # 覆盖已存在目录：保证 reload 时是"全新"而非追加
        if os.path.exists(skill_dir):
            shutil.rmtree(skill_dir)
        os.makedirs(skill_dir, exist_ok=True)

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(skill_dir)

        # 中文学习注释：处理单层包装目录的常见 zip 结构
        # 很多 ModelScope zip 解压后是 skill_dir/name-revision/... 的嵌套
        # 这里检测并上提一层，让 Loader 能直接找到 SKILL.md
        entries = os.listdir(skill_dir)
        if len(entries) == 1:
            nested = os.path.join(skill_dir, entries[0])
            if os.path.isdir(nested):
                for item in os.listdir(nested):
                    shutil.move(
                        os.path.join(nested, item),
                        os.path.join(skill_dir, item))
                os.rmdir(nested)
    finally:
        # zip 文件已不需要，下载/解压后立即清理
        if os.path.exists(zip_path):
            os.remove(zip_path)

    logger.info(f"Skill {skill_id} downloaded to {skill_dir}")
    return skill_dir

# 内置 skills 目录的发现：先尝试包内 ms_agent/skills，再尝试仓库根 skills
# 中文学习注释：兼容两种安装模式
# - pip install：skills 在 ms_agent/skills（包内资源）；
# - 源码运行：skills 可能在仓库根 skills/（开发期常见布局）。
BUILTIN_SKILLS_DIR = Path(__file__).parent.parent / "skills"
if not BUILTIN_SKILLS_DIR.exists():
    _repo_root = Path(__file__).parent.parent.parent
    _candidate = _repo_root / "skills"
    if _candidate.exists():
        BUILTIN_SKILLS_DIR = _candidate

# 用户级 skills 目录：~/.ms_agent/skills/{installed,custom}
# 中文学习注释：放 home 目录是为了跨项目复用，与 .npmrc / .gitconfig 的约定一致
USER_SKILLS_DIR = Path.home() / ".ms_agent" / "skills"


class SkillCatalog:
    """Unified skill catalog that loads, caches, and manages skills
    from multiple sources with priority-based override semantics.

    SkillCatalog 是 Skills 子系统的"运行时中心"。
    它负责：
    1. 从多个来源拉起 skill（内置 / 用户 home / 配置 / 工作区自动发现）；
    2. 维护 skill_id → SkillSchema 注册表；
    3. 处理黑白名单、启用/禁用、热重载；
    4. 输出 prompt 摘要（供 SkillPromptInjector 注入到 system message）。

    优先级覆盖语义：
    后注册的 skill 会覆盖同 skill_id 的早注册版本，因此排在加载顺序末尾的 skill 优先级最高。

    中文学习注释：
    SkillCatalog 是单例式 Catalog（Catalog Pattern），跨整个 agent 生命周期持续存在。

    字段含义：
    - _skills：主注册表，覆盖语义在这里实现（dict[skill_id]=schema）；
    - _sources：原始来源列表，reload 时按此顺序重建注册表；
    - _loader：共享 Loader 实例，避免每次加载都新建；
    - _config：配置入口，预留给未来扩展；
    - _disabled_skills：运行期软禁用集合（注册保留但不暴露）；
    - _whitelist：白名单过滤（None=不过滤，[]=全禁用，[ids]=只允许）；
    - _cache_version + _summary_cache_version：版本号失效模式实现摘要缓存。

    为什么用三层过滤：
    - 注册数据持久化：disabled/whitelist 不破坏原始注册，便于动态切换；
    - 性能优化：每次 prompt 注入都要算摘要，缓存避免重复构造。
    """

    def __init__(self, config=None):
        self._skills: Dict[str, SkillSchema] = {}  # skill_id → SkillSchema 主注册表，覆盖语义在这里实现。
        self._sources: List[SkillSource] = []  # 已记录来源列表，便于 reload() 重新执行加载流程。
        self._loader = SkillLoader()  # 共享一个 Loader 实例，让 Catalog 不直接处理目录解析细节。
        self._config = config  # 保存配置入口，预留给未来按 catalog 级别扩展配置使用。
        self._disabled_skills: Set[str] = set()  # 运行期禁用集合，可在不删除注册的前提下"软关闭" skill。
        self._whitelist: Optional[Set[str]] = None  # 白名单：None 表示不过滤；空集合表示禁用所有；非空表示仅暴露列出的 skill。
        self._cache_version: int = 0  # 单调递增版本号；任何注册/卸载操作都会自增，作为摘要缓存的失效信号。
        self._summary_cache: Optional[str] = None  # 缓存的摘要文本，避免高频构造同样的 prompt 片段。
        self._summary_cache_version: int = -1  # 摘要缓存对应的版本号；与 _cache_version 不一致时需重建。

    # ------------------------------------------------------------------ #
    #  Loading
    # ------------------------------------------------------------------ #

    def load_from_config(self, skills_config) -> None:
        """Load skills following the three-tier priority scan:
        built-in -> user home -> workspace / config-specified.

        三层加载优先级：
        1. 内置 skills（仓库自带，最低优先级）；
        2. 用户 home 目录下的 installed/custom（中等优先级）；
        3. 配置文件 sources/path 字段（高优先级）；
        4. 工作区自动发现 ./skills/（最高优先级）。

        注册顺序与覆盖关系：
        - load_from_sources 内部调用 _register_skill，直接以 skill_id 覆盖；
        - 后注册的 skill 永远胜出，所以排序顺序就是优先级顺序。

        为什么这种顺序：
        - 内置兜底：保证开箱即用，无需用户配置；
        - 用户家目录次之：跨项目复用的个人定制；
        - 配置文件高：项目级显式声明的依赖；
        - 工作区最高：项目内的临时定制（覆盖一切）。
        """
        sources: List[SkillSource] = []

        # 1. Built-in skills (lowest priority)
        # 内置 skill 总是兜底加载：保证开箱即用，无需用户手工配置。
        if BUILTIN_SKILLS_DIR.exists():
            sources.append(
                SkillSource(type=SkillSourceType.LOCAL_DIR,
                            path=str(BUILTIN_SKILLS_DIR)))

        # 2. User home skills
        # 用户级 skill 目录：
        # - installed：从 ModelScope hub 拉下来的；
        # - custom：用户手写的本地 skill。
        for subdir in ("installed", "custom"):
            d = USER_SKILLS_DIR / subdir
            if d.exists():
                sources.append(
                    SkillSource(type=SkillSourceType.LOCAL_DIR,
                                path=str(d)))

        # 3a. Structured sources (higher priority)
        # 配置文件中显式声明的 sources，支持丰富字段（type/path/repo_id/...）。
        if hasattr(skills_config, "sources") and skills_config.sources:
            for src_cfg in skills_config.sources:
                sources.append(
                    SkillSource(
                        type=SkillSourceType(src_cfg.type),
                        path=getattr(src_cfg, "path", None),
                        repo_id=getattr(src_cfg, "repo_id", None),
                        url=getattr(src_cfg, "url", None),
                        revision=getattr(src_cfg, "revision", None),
                        subdir=getattr(src_cfg, "subdir", None),
                        enabled=getattr(src_cfg, "enabled", True),
                    ))
        # 3b. Simple path list (backward compat)
        # 兼容老配置：path 既可以是单个字符串也可以是列表。
        elif hasattr(skills_config, "path") and skills_config.path:
            paths = skills_config.path
            if isinstance(paths, str):
                paths = [paths]
            for p in paths:
                # 调用 parse_skill_source 自动识别本地路径 / hub / git。
                sources.append(parse_skill_source(str(p)))

        # 4. Workspace auto-discover (highest priority)
        # 工作区自动发现：./skills/ 目录是项目级 skill，最优先覆盖任何全局 skill。
        if getattr(skills_config, "auto_discover", False):
            workspace_skills = Path.cwd() / "skills"
            if workspace_skills.exists():
                sources.append(
                    SkillSource(type=SkillSourceType.LOCAL_DIR,
                                path=str(workspace_skills)))

        self._sources = sources
        self.load_from_sources(sources)

        # 应用白名单与禁用名单：
        # - whitelist=None 表示不过滤；
        # - whitelist=[] 表示禁用所有 skill，常用于临时关闭 skill 系统；
        # - disabled=[ids] 表示按 id 软禁用。
        if hasattr(skills_config, "whitelist"):
            wl = skills_config.whitelist
            if wl is None:
                self._whitelist = None
            elif isinstance(wl, (list, tuple)):
                self._whitelist = set(wl) if wl else set()
        if hasattr(skills_config, "disabled") and skills_config.disabled:
            self._disabled_skills = set(skills_config.disabled)

    def load_from_sources(self, sources: List[SkillSource]) -> None:
        """按顺序遍历来源、物化并加载 skill。

        每个 SkillSource 在物化时可能下载（ModelScope / Git）或直接读取本地目录，
        失败时仅记录 warning，不让单个 skill 来源拖垮整批加载。

        中文学习注释：
        宽容加载策略：单个来源失败仅 warning，不抛异常。
        理由：用户配置了 5 个来源，其中 1 个临时网络故障不应阻塞其他 4 个加载。
        """
        self._sources = sources
        for source in sources:
            if not source.enabled:
                # 软关闭：保留来源声明但跳过加载，便于配置审计与按需开关。
                continue
            try:
                skills = self._materialize_and_load(source)
                for skill in skills.values():
                    self._register_skill(skill)
            except Exception as e:
                logger.warning(f"Failed to load skill source {source}: {e}")

    def _materialize_and_load(
            self, source: SkillSource) -> Dict[str, SkillSchema]:
        """根据 source 类型选择不同的物化方式。

        - LOCAL_DIR：直接交给 Loader 解析路径；
        - MODELSCOPE：先下载到本地 installed 目录再解析；
        - GIT：clone 到临时目录再解析。

        中文学习注释：
        典型的策略模式：source.type 决定走哪条物化路径，然后统一交给 Loader 解析。
        新增 source 类型只需加 elif 分支 + 实现 _load_from_xxx 方法。
        """
        if source.type == SkillSourceType.LOCAL_DIR:
            return self._loader.load_skills(source.path)
        elif source.type == SkillSourceType.MODELSCOPE:
            return self._load_from_modelscope(source)
        elif source.type == SkillSourceType.GIT:
            return self._load_from_git(source)
        return {}

    def _load_from_modelscope(
            self, source: SkillSource) -> Dict[str, SkillSchema]:
        """从 ModelScope hub 下载 skill。

        中文学习注释：
        优先用 modelscope SDK 的 download_skill API（功能完整 + 支持版本管理）；
        SDK 不可用或方法不存在时降级到 _download_skill_zip 纯 HTTP 实现。

        subdir 字段：允许用户从大型 repo 中只取一个子目录（如 monorepo 中某个 skill）。
        """
        try:
            from modelscope.hub.api import HubApi
            api = HubApi()
            local_dir = str(USER_SKILLS_DIR / "installed")
            local_path = api.download_skill(
                skill_id=source.repo_id, local_dir=local_dir)
        except (ImportError, AttributeError):
            # SDK 不可用或版本太旧：降级到纯 HTTP 下载
            local_path = _download_skill_zip(
                source.repo_id,
                str(USER_SKILLS_DIR / "installed"))
        if source.subdir:
            local_path = str(Path(local_path) / source.subdir)
        return self._loader.load_skills(local_path)

    def _load_from_git(self, source: SkillSource) -> Dict[str, SkillSchema]:
        """从 Git 仓库 clone skill。

        中文学习注释：
        --depth 1 浅克隆：只取最新提交，节省下载时间和磁盘；
        --branch 指定 revision：支持按 tag/branch 精确版本控制；
        临时目录：clone 到 /tmp，进程结束自动清理（Unix 行为）。

        capture_output=True：吞掉 git 输出避免污染 stdout（特别是 MCP 模式下）。
        """
        dest = Path(tempfile.mkdtemp(prefix="ms_agent_skill_"))
        cmd = ["git", "clone", "--depth", "1"]
        if source.revision:
            cmd += ["--branch", source.revision]
        cmd += [source.url, str(dest)]
        subprocess.run(cmd, check=True, capture_output=True)
        local_path = str(dest / source.subdir) if source.subdir else str(dest)
        return self._loader.load_skills(local_path)

    def _register_skill(self, skill: SkillSchema) -> None:
        """Register a skill; later registrations override earlier ones.

        覆盖语义实现非常简单：直接 dict 赋值。
        因此加载顺序就决定了优先级，是 SkillCatalog 三层加载策略生效的根基。
        每次注册后都会让摘要缓存失效，下次取摘要时重新构建。

        中文学习注释：
        最简单也最有效的覆盖策略：dict[id] = skill。
        如果未来要支持"多版本并存"，可以改成 dict[id+version] = skill 即可。
        """
        self._skills[skill.skill_id] = skill
        self._invalidate_cache()

    # ------------------------------------------------------------------ #
    #  Query
    # ------------------------------------------------------------------ #

    def get_enabled_skills(self) -> Dict[str, SkillSchema]:
        """返回当前真正可用的 skill 字典。

        在主注册表基础上叠加两层运行期过滤：
        1. _disabled_skills：被显式禁用的 skill 立即移除；
        2. _whitelist：若设置，则只暴露白名单内的 skill。
        这种"注册-过滤"分离让动态启用/禁用不需要修改原始注册数据。

        中文学习注释：
        每次调用都重新过滤而非缓存：因为禁用/白名单频率低，过滤开销可忽略；
        如果未来 skill 数量级到上千，可以考虑也加缓存。
        """
        result = {}
        for sid, skill in self._skills.items():
            if sid in self._disabled_skills:
                continue
            if self._whitelist is not None and sid not in self._whitelist:
                continue
            result[sid] = skill
        return result

    def get_always_skills(self) -> Dict[str, SkillSchema]:
        """返回 SKILL.md frontmatter 标记 always:true 的 skill。

        always 类 skill 会被 SkillPromptInjector 全文注入到 system prompt，
        无需模型主动调用 skill_view 即可生效。
        典型用途：项目通用规范、永不变化的关键流程。

        中文学习注释：
        每次调用都解析 frontmatter 而非缓存到 SkillSchema 字段：
        因为 always 字段是用户可在运行时改 SKILL.md 调整的，缓存反而易出问题。
        """
        result = {}
        for sid, skill in self.get_enabled_skills().items():
            frontmatter = SkillSchemaParser.parse_yaml_frontmatter(
                skill.content)
            if frontmatter and frontmatter.get("always", False):
                result[sid] = skill
        return result

    def get_skill(self, skill_id: str) -> Optional[SkillSchema]:
        """按 skill_id 查询单个 skill；未注册或被覆盖时返回 None。

        中文学习注释：薄封装：直接查 _skills，不走过滤。
        callers 可能需要拿到被禁用的 skill（如 enable_skill 操作），所以不过滤更通用。
        """
        return self._skills.get(skill_id)

    # ------------------------------------------------------------------ #
    #  Hot reload
    # ------------------------------------------------------------------ #

    def reload(self) -> None:
        """重新执行整批加载流程。

        热重载会清空当前注册表后按原 sources 顺序重新加载。
        典型场景：开发者修改 skill 目录后无需重启进程即可生效。

        中文学习注释：
        全量 reload 是最稳妥的方式：保证覆盖关系正确。
        如果只改了一个 skill，用 reload_skill 更高效。
        """
        self._skills.clear()
        self.load_from_sources(self._sources)

    def reload_skill(self, skill_id: str) -> Optional[SkillSchema]:
        """单 skill 热重载，避免重新加载所有 skill 的开销。

        中文学习注释：
        增量重载：只对单个 skill 触发 Loader 解析。
        前提是 skill_path 仍存在（用户没删目录）。
        """
        skill = self._skills.get(skill_id)
        if skill and skill.skill_path.exists():
            reloaded = self._loader.reload_skill(str(skill.skill_path))
            if reloaded:
                self._skills[skill_id] = reloaded
                self._invalidate_cache()
                return reloaded
        return None

    def add_skill(self, skill_path: str) -> Optional[SkillSchema]:
        """运行期注入新 skill；常用于 skill_manage 工具的 create 操作。

        中文学习注释：
        允许 LLM 在对话过程中创建新 skill 并立即可用，无需重启 agent。
        返回首个加载到的 skill：load_skills 可能返回多个（目录扫描），但 create 场景通常只关心一个。
        """
        skills = self._loader.load_skills(skill_path)
        for skill in skills.values():
            self._register_skill(skill)
            return skill
        return None

    def remove_skill(self, skill_id: str) -> bool:
        """从注册表中移除 skill；常用于 skill_manage 工具的 delete 操作。

        中文学习注释：
        硬删除：从主注册表移除，与 disable_skill 的"软禁用"不同。
        返回 bool 而非抛异常：让调用方简单 if 判断成功。
        """
        if skill_id in self._skills:
            del self._skills[skill_id]
            self._invalidate_cache()
            return True
        return False

    def enable_skill(self, skill_id: str) -> None:
        """从禁用集合中移除 skill_id，使其重新对模型可见。

        中文学习注释：用 set.discard 而非 remove：避免 skill_id 不在集合时抛 KeyError。
        """
        self._disabled_skills.discard(skill_id)
        self._invalidate_cache()

    def disable_skill(self, skill_id: str) -> None:
        """把 skill_id 加入禁用集合；保留注册数据但暂停暴露。

        中文学习注释：
        软禁用：注册数据保留，仅 get_enabled_skills 时过滤。
        优势：随时可 enable_skill 恢复，无需重新加载。
        """
        self._disabled_skills.add(skill_id)
        self._invalidate_cache()

    # ------------------------------------------------------------------ #
    #  Summary cache
    # ------------------------------------------------------------------ #

    def _invalidate_cache(self) -> None:
        """让摘要缓存失效。

        采用单调递增版本号代替清空缓存：
        - 任何注册/卸载操作只增计数器；
        - 取摘要时若 _summary_cache_version != _cache_version 才重建；
        这是一种典型的"版本号失效"模式，省去显式同步。

        中文学习注释：
        相比直接清空 _summary_cache 的好处：
        - 失效信号传播更明确（看版本号变化即知）；
        - 多个缓存可共享一个版本号，统一失效；
        - 适合未来扩展更多类型的派生缓存。
        """
        self._cache_version += 1

    def get_skills_summary(self) -> str:
        """获取摘要文本，命中缓存时直接返回。

        中文学习注释：
        缓存检查：版本号一致 → 直接返回缓存；
        版本不一致 → 重建并更新版本号。
        典型的"惰性求值 + 版本号失效"组合。
        """
        if self._summary_cache_version == self._cache_version:
            return self._summary_cache or ""
        self._summary_cache = self._build_summary()
        self._summary_cache_version = self._cache_version
        return self._summary_cache

    def _build_summary(self) -> str:
        """根据当前可用 skill 构建 markdown 摘要。

        摘要使用 `- **name** (`skill_id`): description` 的 bullet 形式，
        这与 SkillPromptInjector 注入的 prompt 段一致，让模型轻松识别 skill_id 用于后续 skill_view。
        排序保证摘要稳定，避免 prompt 中 skill 顺序震荡导致缓存失效。

        中文学习注释：
        sorted(skills.items()) 是关键：
        - dict 默认顺序 = 插入顺序，不同启动顺序导致 prompt 不同；
        - prompt 不稳定 → LLM provider 端的 prompt cache 命中率下降；
        - 排序保证同一份 skill 集合永远生成同一份摘要。
        """
        skills = self.get_enabled_skills()
        if not skills:
            return ""
        lines = []
        for sid, skill in sorted(skills.items()):
            lines.append(
                f"- **{skill.name}** (`{sid}`): {skill.description}")
        return "\n".join(lines)
