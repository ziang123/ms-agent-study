# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本文件定义 Skills 子系统的"来源解析层"。
SkillCatalog 支持从多种来源加载 skill：本地目录、ModelScope hub、Git 仓库、CLI 短写形式等。
parse_skill_source 根据字符串形态自动推断 SkillSourceType，把异构输入归一化成 SkillSource 数据类。

为什么独立成模块：
1. 把来源识别逻辑集中在这里，让 Catalog 加载流程保持简单；
2. 支持 6+ 种来源格式，兼容历史用法和新协议；
3. SkillSource 是不可变 dataclass，便于复制、缓存、序列化。

架构意义：
- 在 skill 系统中位于"输入归一化层"，是 SkillLoader 的前置依赖；
- 通过统一 SkillSource 屏蔽 6 种异构来源差异，让下游 loader 只需关心 type 分支；
- 正则集中定义在模块顶部，便于审计支持哪些 URL 模式。
"""
import os
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional


class SkillSourceType(Enum):
    """Skill 来源类型枚举。

    - LOCAL_DIR：本地文件系统中的 skill 目录或 skill 集合根目录；
    - MODELSCOPE：ModelScope Hub 上的 skill 仓库；
    - GIT：任意公开 Git 仓库地址。

    中文学习注释：
    枚举值即用作 dataclass 字段、序列化 key、CLI 选项值，因此用小写字符串而非数字。
    """
    LOCAL_DIR = "local"
    MODELSCOPE = "modelscope"
    GIT = "git"


@dataclass
class SkillSource:
    """统一的 skill 来源描述对象。

    不同来源类型只用到部分字段：
    - LOCAL_DIR 仅使用 path；
    - MODELSCOPE 使用 repo_id + 可选 revision/subdir；
    - GIT 使用 url + 可选 revision/subdir。
    enabled 提供"软关闭"能力，方便配置中保留来源声明但临时关闭。

    中文学习注释：
    "可空字段并存"设计：把所有来源类型的字段并列在一个 dataclass 中，
    通过 type 决定哪些字段有效；这种"宽 schema"模式比每种来源单独定义子类更轻量，
    适合字段数量少且差异不大的场景。
    """
    type: SkillSourceType
    path: Optional[str] = None  # 本地目录绝对路径或可解析路径。
    repo_id: Optional[str] = None  # ModelScope hub 的 owner/name 标识。
    url: Optional[str] = None  # Git 仓库 URL，支持 https/http/git 协议。
    revision: Optional[str] = None  # 版本/分支号，例如 v1.2.0、main。
    subdir: Optional[str] = None  # 仓库内子目录，方便复用单仓多 skill 结构。
    enabled: bool = True  # 是否启用此来源；Catalog 加载时会跳过 enabled=False 的来源。


# 以下正则用于把字符串形态的 skill 引用映射到 SkillSource。
# 注释意图：让阅读源码的人一眼看出每条正则期望接受的输入。
_MODELSCOPE_URI_RE = re.compile(
    r'^modelscope://(?P<repo>[^@#]+)(?:@(?P<rev>[^#]+))?(?:#(?P<sub>.+))?$')
# 上面正则匹配 modelscope://owner/repo[@rev][#subdir] 形式，rev/sub 可选。

_MODELSCOPE_SKILL_URL_RE = re.compile(
    r'^https?://(?:www\.)?modelscope\.(?:cn|ai)/skills/'
    r'(?P<repo>[^/]+/[^/]+)(?:/.*)?$')
# 匹配 ModelScope 网站的 skill 详情页 URL，自动解析 owner/repo。

_OWNER_REPO_RE = re.compile(r'^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$')
# 简单的 owner/repo 形式，例如 ms-agent/simple-skill。

_AT_PREFIX_RE = re.compile(
    r'^@(?P<repo>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)$')
# CLI 友好语法：@owner/repo 表示从 ModelScope hub 加载。


def _looks_like_path(raw: str) -> bool:
    """Return True when *raw* is clearly meant to be a local filesystem path
    rather than a hub identifier (e.g. starts with ``/``, ``./``, ``~``, or
    contains path separators that don't match the ``owner/repo`` pattern).

    中文学习注释：
    优先识别本地路径形态，避免把 `./skills/foo` 误判为 hub 仓库。
    判断条件：以 /、./、../ 或 ~ 开头。

    为什么不更复杂：
    - 简单前缀判断已覆盖 99% 实用场景；
    - 复杂判断（如尝试 stat 文件）会引入 IO 开销，得不偿失；
    - 后续 parse_skill_source 还有兜底分支，宁可漏判也不要误判。
    """
    return raw.startswith(('/', './', '../', '~'))


def parse_skill_source(raw: str) -> SkillSource:
    """Parse a raw string into a SkillSource.

    Supported formats (checked in order):
      - /abs/path  or  ./rel/path  or  ~/path     -> LOCAL_DIR
      - modelscope://owner/repo[@rev][#subdir]     -> MODELSCOPE
      - https://modelscope.cn/skills/owner/repo    -> MODELSCOPE
      - @owner/repo  (CLI shorthand)               -> MODELSCOPE
      - https://... or git://...                   -> GIT
      - owner/repo  (when path does not exist)     -> MODELSCOPE
      - anything else                              -> LOCAL_DIR

    中文学习注释：
    解析顺序刻意从"特征最强"到"兜底分支"：
    1. 明显的路径符号 → 本地目录；
    2. modelscope:// URI → ModelScope hub；
    3. ModelScope 网站 URL → ModelScope hub；
    4. @owner/repo 短写 → ModelScope hub；
    5. 其它 https/http/git 链接 → 通用 Git；
    6. 看起来像 owner/repo 且本地不存在 → ModelScope hub；
    7. 其它一律视为本地路径，方便用户简写相对路径。

    设计取舍：
    - "兜底为本地路径"是用户友好的：CLI 中可以直接 `--skills foo`（自动解析为 ./foo）；
    - owner/repo 与本地路径冲突时（"foo/bar" 既可能是 hub 也可能是本地）以"是否存在"决断；
    - 这种"启发式优先级 + 兜底"是命令行工具常见的输入解析模式。
    """
    if _looks_like_path(raw):
        # 路径形态优先：直接展开 ~、转绝对路径，避免后续 hub 解析覆盖。
        resolved = str(Path(raw).expanduser().resolve())
        return SkillSource(type=SkillSourceType.LOCAL_DIR, path=resolved)

    m = _MODELSCOPE_URI_RE.match(raw)
    if m:
        # 自定义 URI 形式：明确指定 ModelScope，并支持指定版本和子目录。
        return SkillSource(
            type=SkillSourceType.MODELSCOPE,
            repo_id=m.group('repo'),
            revision=m.group('rev'),
            subdir=m.group('sub'),
        )

    m = _MODELSCOPE_SKILL_URL_RE.match(raw)
    if m:
        # 直接粘贴 ModelScope 网址也能识别，提升使用便利性。
        return SkillSource(
            type=SkillSourceType.MODELSCOPE,
            repo_id=m.group('repo'),
        )

    m = _AT_PREFIX_RE.match(raw)
    if m:
        # CLI 中常见的 @owner/repo 写法，与 modelscope:// 等价。
        return SkillSource(
            type=SkillSourceType.MODELSCOPE,
            repo_id=m.group('repo'),
        )

    if raw.startswith(('https://', 'http://', 'git://')):
        # 任意其它协议链接默认视为 Git 仓库。
        return SkillSource(type=SkillSourceType.GIT, url=raw)

    if _OWNER_REPO_RE.match(raw) and not os.path.exists(raw):
        # 形如 owner/repo 且本地无同名目录时，按 hub 仓库处理。
        return SkillSource(type=SkillSourceType.MODELSCOPE, repo_id=raw)

    # 兜底：作为本地路径解析；相对路径会被转成绝对路径，绝对路径直接保留。
    resolved = str(Path(raw).resolve()) if not os.path.isabs(raw) else raw
    return SkillSource(type=SkillSourceType.LOCAL_DIR, path=resolved)
