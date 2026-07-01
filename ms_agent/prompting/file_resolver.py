# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块实现"基于文件约定的 prompt 解析"，让用户通过文件路径而非配置字符串管理 prompt。

为什么独立成模块：
- 大型 prompt 写在 YAML 中可读性差（多行、转义、缩进难维护）；
- 文件约定模式（prompts/{agent}/{lang}/{family}.md）让 prompt 更易版本化、对比、复用；
- 支持自动语言切换、模型族自适应：用户配置 lang=zh + model=qwen 自动找 zh 中文版 + qwen 系列 prompt。

架构意义：
- 在配置加载流水线中位于：YAML/CLI 输入 → file_resolver（本模块）→ 最终 config.prompt.system；
- 容错优先：解析失败也不应阻断配置加载（保守 try/except）；
- 与 prompt.system 显式配置兼容：用户显式配置时优先使用，本模块只在缺省时介入。

约定优于配置：
- 文件路径：prompts/{agent}/{lang}/{family}.md（或 .txt）；
- agent 自动从 code_file 推断；
- lang 默认 zh，可通过 prompt.lang/MS_AGENT_LANG 环境变量覆盖；
- family 用 'auto' 时从 model 名推断（qwen3、claude、gpt 等）。
"""
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

from omegaconf import DictConfig


@dataclass(frozen=True)
class PromptFileSpec:
    """中文学习注释：
    Prompt 文件规格的不可变值对象。

    frozen=True 让实例不可变：可以作为字典 key、可以多次共享而不担心被修改。

    字段含义：
    - agent：agent 名（如 deep_research）；
    - lang：语言（zh/en）；
    - family：模型族（qwen-3/claude/gpt 等）；
    - root_dir：prompts 根目录绝对路径。
    """
    agent: str
    lang: str
    family: str
    root_dir: str

    def candidate_paths(self) -> List[str]:
        """Return candidate prompt file paths in priority order.

        中文学习注释：
        生成候选文件路径列表，按优先级排序。

        路径约定：
        1. prompts/{agent}/{lang}/{family}.txt - 优先 family 特定版
        2. prompts/{agent}/{lang}/{family}.md
        3. prompts/{agent}/{lang}/base.txt - 回退到 base
        4. prompts/{agent}/{lang}/base.md

        .txt 优先于 .md：避免 .md 包含 markdown 渲染指令污染 prompt。
        family 优先于 base：让模型特定版本能覆盖通用版本。
        """
        # File convention: prompts/{agent}/{lang}/{family}.md
        # Fallback: family -> base
        agent = self.agent.strip()
        lang = self.lang.strip()
        family = self.family.strip()
        root = self.root_dir

        paths = []
        if family:
            paths.extend([
                os.path.join(root, agent, lang, f'{family}.txt'),
                os.path.join(root, agent, lang, f'{family}.md'),
            ])
        # base fallback
        paths.extend([
            os.path.join(root, agent, lang, 'base.txt'),
            os.path.join(root, agent, lang, 'base.md')
        ])
        return paths


def _norm_lang(lang: Optional[str]) -> str:
    """中文学习注释：
    语言字符串归一化：把多种用户可能写法（zh-CN / zh_cn / cn）统一为标准代码（zh/en）。

    'auto' 特殊处理：在配置加载阶段无法可靠检测用户语言（没有用户输入），暂时退化为 zh。
    后续如果需要根据用户首条输入自适应，应在更上层处理。
    """
    if not lang:
        return 'zh'
    lang = str(lang).strip().lower()
    if lang in {'zh', 'zh-cn', 'zh_cn', 'cn'}:
        return 'zh'
    if lang in {'en', 'en-us', 'en_us', 'us'}:
        return 'en'
    if lang == 'auto':
        # We cannot reliably detect user language at config-load time,
        # so treat "auto" as default language (with env override handled elsewhere).
        return 'zh'
    return lang


def _infer_family_from_model(model: Optional[str]) -> str:
    """Infer a reasonable prompt family name from model string.

    Notes:
    - This is a best-effort heuristic to keep user onboarding simple.
    - Users can always override via `prompt.family`.

    中文学习注释：
    从模型名启发式推断 prompt 家族。

    匹配优先级：
    1. Qwen 系列：识别版本（qwen3 vs qwen2 vs qwen1）；
    2. Claude 系列：统一返回 'claude'（不区分 3.5/4 等版本）；
    3. GPT 系列：包括 OpenAI o1/o3 推理模型（前缀匹配）；
    4. 兜底：'base' 通用 prompt。

    为什么是"启发式"：用户的 model 名可能多变（含 path、版本号、自定义后缀），
    严格正则会限制太多，所以用宽松的子串匹配 + 优先级链。
    """
    if not model:
        return 'base'
    m = str(model).strip().lower()

    # Qwen series
    if 'qwen' in m:
        # Common variants: qwen3-*, qwen-3, qwen2.5-*, Qwen/Qwen3-...
        if 'qwen3' in m or 'qwen-3' in m or 'qwen/qwen3' in m:
            return 'qwen-3'
        if 'qwen2' in m or 'qwen-2' in m:
            return 'qwen-2'
        if 'qwen1' in m or 'qwen-1' in m:
            return 'qwen-1'
        return 'qwen'

    # Claude series
    if 'claude' in m:
        return 'claude'

    # GPT-like series (OpenAI / compatible)
    if 'gpt' in m or m.startswith('o1') or m.startswith('o3'):
        return 'gpt'

    return 'base'


def _get_prompt_root_dir(config: DictConfig) -> Optional[str]:
    """Resolve prompts root directory.

    Priority:
    - config.prompt.root (absolute or relative to config.local_dir)
    - <config.local_dir>/prompts

    中文学习注释：
    解析 prompts 根目录。

    设计要点：
    1. 绝对路径直接用，相对路径基于 local_dir 解析（让 prompts 跟着配置文件一起移动）；
    2. 没有显式配置时默认在 local_dir/prompts；
    3. local_dir 也缺失时返回 None：让上层决定降级策略。
    """
    local_dir = getattr(config, 'local_dir', None)
    prompt_cfg = getattr(config, 'prompt', None)
    root = None
    if isinstance(prompt_cfg, DictConfig):
        root = getattr(prompt_cfg, 'root', None)

    if root:
        root = str(root).strip()
        if not root:
            root = None
        elif not os.path.isabs(root) and local_dir:
            root = os.path.join(str(local_dir), root)

    if not root and local_dir:
        root = os.path.join(str(local_dir), 'prompts')  # 约定优于配置：默认 prompts 子目录。

    return root


def _get_prompt_agent(config: DictConfig) -> Optional[str]:
    """Resolve agent name used in prompts/{agent}/... path.

    中文学习注释：
    解析 agent 名，三层优先级：
    1. prompt.agent 显式配置（用户最高优先级）；
    2. code_file 字段（deep_research v2 等项目用这个区分 agent 类型）；
    3. tag 字段——刻意不用作回退（太具体，可能是临时实验标签）。

    返回 None 时上层会跳过 file_resolver，回退到其他 prompt 来源。
    """
    prompt_cfg = getattr(config, 'prompt', None)
    if isinstance(prompt_cfg, DictConfig):
        agent = getattr(prompt_cfg, 'agent', None)
        if agent:
            agent = str(agent).strip()
            if agent:
                return agent

    # Prefer `code_file` for project agents (deep_research v2 uses this)
    code_file = getattr(config, 'code_file', None)
    if code_file:
        code_file = str(code_file).strip()
        if code_file:
            return code_file

    # Fallback: try `tag` (may be too specific; we only use it if user opts in via prompt.agent)
    return None


def _get_prompt_lang_and_family(config: DictConfig) -> Tuple[str, str]:
    """中文学习注释：
    解析 lang 和 family 两个参数，都遵循"配置 > 环境变量 > 默认"优先级。

    family='auto' 时触发 _infer_family_from_model 推断。
    把 lang 和 family 一起返回：调用方一次性拿到两个相关参数。
    """
    prompt_cfg = getattr(config, 'prompt', None)

    # lang
    env_lang = os.environ.get('MS_AGENT_PROMPT_LANG') or os.environ.get(
        'MS_AGENT_LANG')
    cfg_lang = getattr(prompt_cfg, 'lang', None) if isinstance(
        prompt_cfg, DictConfig) else None
    lang = _norm_lang(cfg_lang or env_lang or 'zh')

    # family
    env_family = os.environ.get('MS_AGENT_PROMPT_FAMILY')
    cfg_family = getattr(prompt_cfg, 'family', None) if isinstance(
        prompt_cfg, DictConfig) else None

    family = (cfg_family or env_family or 'auto')
    family = str(family).strip()
    if not family:
        family = 'auto'
    if family.lower() == 'auto':
        # 中文学习注释：auto 模式从 config.llm.model 推断 family
        model = None
        if hasattr(config, 'llm') and getattr(config, 'llm') is not None:
            try:
                model = getattr(config.llm, 'model', None)
            except Exception:
                model = None
        family = _infer_family_from_model(model)
    return lang, family


def resolve_prompt_file(config: DictConfig) -> Optional[str]:
    """Resolve system prompt text from prompt files.

    Returns:
        Prompt text if a file is found, else None.

    Compatibility rules:
    - If `prompt.system` exists and is non-empty, this resolver is NOT used.
    - Resolver is only eligible when we can infer a prompt agent name (or user provided prompt.agent).

    中文学习注释：
    主入口：解析配置 → 找 prompt 文件 → 返回内容（或 None）。

    关键步骤：
    1. 显式配置短路：prompt.system 已设置就直接返回 None（让上层使用显式配置）；
    2. 必要参数检查：agent 和 root_dir 缺一不可；
    3. 语言回退链：[配置语言, 'zh', 'en']，确保至少能找到中英文之一；
    4. 文件存在性检查：每个候选路径都 isfile 检查；
    5. 内容非空检查：空文件视为找不到，继续尝试下个候选。

    宽松失败策略：找不到文件返回 None 而非抛异常，让 apply_prompt_files 决定是否报错。
    """
    prompt_cfg = getattr(config, 'prompt', None)
    if isinstance(prompt_cfg, DictConfig):
        system = getattr(prompt_cfg, 'system', None)
        if isinstance(system, str) and system.strip():
            return None  # 用户已经显式配置了 system prompt，本解析器跳过。

    agent = _get_prompt_agent(config)
    if not agent:
        return None

    root_dir = _get_prompt_root_dir(config)
    if not root_dir:
        return None

    lang, family = _get_prompt_lang_and_family(config)

    # Language fallback: try configured lang first, then zh/en as last resort.
    # 中文学习注释：用 list + 'in' 判断避免重复添加（如配置语言已是 zh，不需要再加 zh）。
    lang_candidates = [lang]
    for fallback in ('zh', 'en'):
        if fallback not in lang_candidates:
            lang_candidates.append(fallback)

    for lang_try in lang_candidates:
        spec = PromptFileSpec(
            agent=agent,
            lang=lang_try,
            family=family,
            root_dir=root_dir,
        )
        for path in spec.candidate_paths():
            if os.path.isfile(path):
                with open(path, 'r', encoding='utf-8') as f:
                    text = f.read()
                text = text.strip('\n')  # 仅去首尾换行：保留内部缩进/格式（prompt 中可能有意义的空白）。
                return text if text.strip() else None  # 全空白文件视为找不到。

    return None


def apply_prompt_files(config: DictConfig) -> DictConfig:
    """Apply prompt file resolution onto config in-place.

    This sets `config.prompt.system` when it's missing/empty and a matching prompt file exists.

    中文学习注释：
    应用 prompt 文件解析结果到配置。

    为什么用 try/except 包裹 resolve_prompt_file：
    - 配置加载是启动关键路径，不能因为 prompt 解析问题（比如文件被删/权限问题）阻断；
    - 出问题时静默返回原 config，让程序至少能启动（用户可以从日志查到原因）。

    关键步骤：
    1. 解析失败：return config 不修改；
    2. 解析成功但 prompt_text 为空：return config 不修改；
    3. config.prompt 不存在或为 None：先创建空 DictConfig；
    4. 仅在 system 缺失/空时写入：尊重用户的显式配置。
    """
    try:
        prompt_text = resolve_prompt_file(config)
    except Exception:
        # Be conservative: prompt loading must never break config loading.
        return config

    if not prompt_text:
        return config

    if not hasattr(config, 'prompt') or config.prompt is None:
        config.prompt = DictConfig({})
    if getattr(config.prompt, 'system', None) is None or not str(
            getattr(config.prompt, 'system', '')).strip():
        config.prompt.system = prompt_text  # 双重判断：None 或空字符串都视为"未设置"。
    return config
