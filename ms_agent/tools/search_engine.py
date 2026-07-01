"""
中文学习注释（模块概览）：
本模块是搜索引擎的"工厂 + 配置层"，负责根据 YAML 配置和环境变量动态选择并构造搜索引擎实例。

为什么独立成模块：
- 解耦"如何选择引擎"与"如何使用引擎"：上层只需调用 get_web_search_tool 拿到一个 SearchEngine 即可；
- 集中处理多源配置（YAML 文件 / 全局环境变量 / 线程级覆盖），避免每个使用点重复处理优先级；
- 支持运行时动态切换引擎，例如 FinResearch UI 可以让不同请求使用不同的搜索引擎。

架构意义：
- 在搜索流水线中位于：用户配置/环境 → search_engine.py（本模块）→ 具体 SearchEngine 子类；
- 引入"线程局部变量"机制：让多线程环境（如 Web 服务）下不同请求可以独立指定搜索后端而不互相影响；
- 配置优先级链：线程级覆盖 > 全局环境变量 > YAML 配置 > 默认值。
"""
import os
import threading
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from ms_agent.config.env import Env
from ms_agent.tools.search.arxiv import ArxivSearch
from ms_agent.tools.search.exa import ExaSearch
from ms_agent.tools.search.search_base import SearchEngineType
from ms_agent.tools.search.serpapi import SerpApiSearch
from ms_agent.utils.logger import get_logger

logger = get_logger()

SEARCH_ENGINE_OVERRIDE_ENV = 'FIN_RESEARCH_SEARCH_ENGINE'  # 全局环境变量名：用户可设置 FIN_RESEARCH_SEARCH_ENGINE=exa 覆盖配置。

_search_env_local = threading.local()  # 线程局部存储：每个线程独立持有自己的搜索引擎覆盖配置。


def set_search_env_overrides(env_overrides: Optional[Dict[str, str]]) -> None:
    """Set per-thread search environment overrides.

    Expected keys (all optional):
      - 'EXA_API_KEY'
      - 'SERPAPI_API_KEY'
      - SEARCH_ENGINE_OVERRIDE_ENV (e.g. 'exa' / 'serpapi' / 'arxiv')

    中文学习注释：
    设置当前线程的搜索引擎覆盖配置。

    设计要点：
    1. 使用 threading.local() 隔离不同线程：Web 服务并发场景下，不同用户的请求可以使用不同的 API key/引擎；
    2. 传入 None/空字典时清除覆盖，回退到全局配置——这是"重置"语义；
    3. 过滤掉值为 None 的键，避免误覆盖（None 与"没设置"应等价）。
    """
    if not env_overrides:
        if hasattr(_search_env_local, 'overrides'):
            delattr(_search_env_local, 'overrides')  # 显式删除：让 hasattr 返回 False，与"未设置"状态一致。
        return
    _search_env_local.overrides = {
        k: v
        for k, v in env_overrides.items() if v is not None
    }


def get_search_env_overrides() -> Dict[str, str]:
    """Get current thread-local search environment overrides.

    中文学习注释：
    读取当前线程的覆盖配置。getattr 默认值 + or {} 双重保护：
    - 即使 _search_env_local.overrides 不存在也能返回空 dict；
    - 即使存在但值为 None 也能保证返回 dict 类型。
    """
    return getattr(_search_env_local, 'overrides', {}) or {}


def get_search_config(config_file: str):
    """中文学习注释：薄包装函数，负责路径展开与配置子树提取，让上层调用更直观。"""
    config_file = os.path.abspath(os.path.expanduser(config_file))  # 展开 ~ 与相对路径，避免 cwd 变化造成找不到文件。
    config = load_base_config(config_file)
    search_config = config.get('SEARCH_ENGINE', {})  # 只取 SEARCH_ENGINE 子树，约定优于配置。
    return search_config


def load_base_config(file_path: str) -> Dict[str, Any]:
    """
    Load the base configuration from a YAML file.

    Args:
        file_path (str): Path to the YAML configuration file.

    Returns:
        Dict[str, Any]: The loaded configuration as a dictionary.

    中文学习注释：
    加载 YAML 配置并完成环境变量替换。

    关键步骤：
    1. 优先从 cwd/.env 加载环境变量，找不到则回退到 ms-agent 自定义的 Env.load_env()——双层保护；
    2. 配置文件不存在时返回空字典而非抛异常，保证调用方有合理默认行为（最终回退到 ArxivSearch）；
    3. 通过 process_dict 递归处理配置，把形如 "$EXA_API_KEY" 的占位符替换为真实环境变量值。

    为什么这么做：
    - YAML 中存放占位符而非明文 API key，便于把配置文件提交到代码库（明文 key 应放 .env）；
    - load_dotenv 必须在 process_dict 之前调用，否则环境变量替换会拿不到值。
    """
    # Load environment variables from .env file if it exists
    if not load_dotenv(os.path.join(os.getcwd(), '.env')):
        Env.load_env()  # cwd/.env 不存在时回退到框架自定义的环境加载逻辑。

    if not os.path.exists(file_path):
        logger.warning(
            f'Config file {file_path} does not exist. Using default config (ArxivSearch).'
        )
        return {}

    import yaml  # 延迟导入：YAML 是可选依赖路径，避免在不需要配置文件时也强制依赖 PyYAML。
    with open(file_path, 'r') as file:
        config = yaml.safe_load(file)  # safe_load 不实例化任意类，避免 YAML 反序列化攻击。

    return process_dict(config)


def process_dict(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively process dictionary to replace environment variables.

    Args:
        config (Dict[str, Any]): The configuration dictionary to process.

    Returns:
        Dict[str, Any]: The processed configuration dictionary with environment variables replaced.

    中文学习注释：
    递归遍历配置字典，对所有字符串值执行环境变量替换。
    递归而非展平：保留原始嵌套结构，让消费方用熟悉的 config['SEARCH_ENGINE']['exa_api_key'] 形式访问。
    """
    if not config:
        return {}

    result = {}
    for key, value in config.items():
        if isinstance(value, dict):
            result[key] = process_dict(value)  # 嵌套字典递归处理。
        elif isinstance(value, str):
            result[key] = replace_env_vars(value)
        else:
            result[key] = value  # 数字、布尔、列表等其他类型保持原样。
    return result


def replace_env_vars(value: str) -> str:
    """
    Replace environment variables in string values.

    Args:
        value (str): The string potentially containing environment variables.
    Returns:
        str: The string with environment variables replaced.

    中文学习注释：
    简化的环境变量替换：仅识别 "$VAR_NAME" 形式（整串），不支持 "${VAR}" 或 "prefix$VAR" 这类复杂语法。
    设计权衡：足够覆盖配置文件场景（一个值就是一个 key），保持实现简单。
    """
    if not isinstance(value, str):
        return value

    if value.startswith('$'):
        env_var = value[1:]
        return os.getenv(env_var, None)  # 缺失时返回 None，让调用方决定是否报错——比抛异常更灵活。

    return value


def get_web_search_tool(config_file: str):
    """
    Get the web search tool based on the configuration.

    Returns:
        SearchEngine: An instance of the SearchEngine class configured with the API key.

    中文学习注释：
    工厂方法：根据多源配置选择并构造搜索引擎实例。

    优先级链（从高到低）：
    1. 线程局部覆盖（FinResearch UI 等场景的逐请求覆盖）；
    2. 全局环境变量 FIN_RESEARCH_SEARCH_ENGINE；
    3. YAML 配置中的 engine 字段；
    4. 默认 ArxivSearch（无需 API key，作为兜底）。

    API key 也走类似的优先级链，确保用户能逐层覆盖。
    """
    search_config = get_search_config(config_file=config_file)
    local_env = get_search_env_overrides()

    # Engine override precedence:
    # 1) Thread-local override (per-request, e.g. FinResearch UI)
    # 2) Global environment variable (shared default)
    engine_override = ((local_env.get(SEARCH_ENGINE_OVERRIDE_ENV, '') or '')
                       or (os.getenv(SEARCH_ENGINE_OVERRIDE_ENV, '')
                           or '')).strip().lower()  # 三层 or 防御 None：环境变量可能不存在也可能值为 None。
    if engine_override and engine_override in (SearchEngineType.EXA.value,
                                               SearchEngineType.SERPAPI.value,
                                               SearchEngineType.ARXIV.value):
        search_config['engine'] = engine_override  # 用覆盖值替换配置中的 engine，保持后续逻辑一致。

    engine_name = (search_config.get('engine', '') or '').lower()

    # Per-request API key overrides (thread-local) take precedence
    override_exa_key = local_env.get('EXA_API_KEY')
    override_serp_key = local_env.get('SERPAPI_API_KEY')

    if engine_name == SearchEngineType.EXA.value:
        return ExaSearch(
            api_key=override_exa_key or search_config.get(
                'exa_api_key', os.getenv('EXA_API_KEY', None)))  # 三层 fallback：线程级 → YAML → 全局环境变量。
    elif engine_name == SearchEngineType.SERPAPI.value:
        return SerpApiSearch(
            api_key=override_serp_key or search_config.get(
                'serpapi_api_key', os.getenv('SERPAPI_API_KEY', None)),
            provider=search_config.get('provider', 'google').lower())
    elif engine_name == SearchEngineType.ARXIV.value:
        return ArxivSearch()
    else:
        return ArxivSearch()  # 兜底：无配置/无效配置时使用 Arxiv（无需 API key，开箱可用）。
