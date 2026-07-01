"""
中文学习注释（模块概览）：
本模块集中存放 ms-agent 框架的常量定义和服务端点配置。

为什么独立成模块：
- 避免常量散落到各业务模块导致拼写不一致；
- 服务端点（OpenAI / DashScope / DeepSeek 等）通过统一映射管理，便于切换；
- ASCII art 等品牌资源也集中存放。

架构意义：
- 在框架最底层，被多模块依赖；
- ServiceConfig + SERVICE_MAPPING 是典型的"配置注册表"模式：新增 LLM 提供商只需加一行；
- 所有路径常量都使用相对路径，确保跨平台兼容。
"""
from dataclasses import dataclass
from typing import Dict, Optional

# 默认输出目录：所有 agent 产物（报告、日志、临时文件）的根
# 中文学习注释：相对路径设计，便于在任意 cwd 下使用；具体业务可通过 config 覆盖
DEFAULT_OUTPUT_DIR = './output'

# 索引/锁的目录约定：放在 output 下避免污染源代码目录
DEFAULT_INDEX_DIR = '.index'

DEFAULT_LOCK_DIR = '.locks'

# The key of user defined tools in the agent.yaml
# 中文学习注释：用户在 agent.yaml 中声明自定义工具时使用的 key
TOOL_PLUGIN_NAME = 'plugins'

# Default agent config file
AGENT_CONFIG_FILE = 'agent.yaml'

# Default agent code file
DEFAULT_AGENT_FILE = 'agent.py'

# Default memory folder
# 中文学习注释：memory 数据放 .memory 子目录（隐藏文件夹），避免被普通文件浏览器干扰
DEFAULT_MEMORY_DIR = '.memory'

# DEFAULT_WORKFLOW_YAML
WORKFLOW_CONFIG_FILE = 'workflow.yaml'

# A base config of ms-agent
# 中文学习注释：默认配置 ID（指向 ms-agent hub 上的 simple_agent 模板）
DEFAULT_YAML = 'ms-agent/simple_agent'

# The default tag of agent
DEFAULT_TAG = 'Agent-default'

# The default id of user
DEFAULT_USER = 'User-default'

# 工具调用结果的默认包装符号：让 LLM 容易识别哪段是工具结果
DEFAULT_OUTPUT_WRAPPER = ['<result>', '</result>']

DEFAULT_RETRY_COUNT = 3

DEFAULT_SEARCH_LIMIT = 3

# ms-agent 启动 banner ASCII art
# 中文学习注释：用 ASCII art 增强用户体验，让 CLI 启动有"产品感"而非冷冰冰的字符
MS_AGENT_ASCII = """
╔═══════════════════════════════════════════════════════════════════════════╗
║                                                                           ║
║   ███╗   ███╗███████╗       █████╗  ██████╗ ███████╗███╗   ██╗████████╗   ║
║   ████╗ ████║██╔════╝      ██╔══██╗██╔════╝ ██╔════╝████╗  ██║╚══██╔══╝   ║
║   ██╔████╔██║███████╗ ████ ███████║██║  ███╗█████╗  ██╔██╗ ██║   ██║      ║
║   ██║╚██╔╝██║╚════██║      ██╔══██║██║   ██║██╔══╝  ██║╚██╗██║   ██║      ║
║   ██║ ╚═╝ ██║███████║      ██║  ██║╚██████╔╝███████╗██║ ╚████║   ██║      ║
║   ╚═╝     ╚═╝╚══════╝      ╚═╝  ╚═╝ ╚═════╝ ╚══════╝╚═╝  ╚═══╝   ╚═╝      ║
║                                                                           ║
║               ( •̀ ω •́ )✧  ～(つˆДˆ)つ｡☆  (｡♥‿♥｡)  ٩(◕‿◕｡)۶                  ║
║                     🙋‍From the ModelScope Team 💁‍                         ║
╚═══════════════════════════════════════════════════════════════════════════╝
"""


@dataclass
class ServiceConfig:
    """LLM 服务端点的配置基类。

    中文学习注释：
    最小化基类：只保留 base_url 字段，让子类按服务定制。
    用 dataclass 自动生成 __init__/__repr__，减少样板代码。
    """
    base_url: Optional[str] = None


@dataclass
class ModelscopeConfig(ServiceConfig):
    """ModelScope inference API 配置。"""

    def __init__(self):
        super().__init__(base_url='https://api-inference.modelscope.cn/v1')


@dataclass
class DashscopeConfig(ServiceConfig):
    """阿里 DashScope 兼容模式 API 配置。

    中文学习注释：用 compatible-mode 而非原生 API：让 OpenAI SDK 能直接调用。
    """

    def __init__(self):
        super().__init__(
            base_url='https://dashscope.aliyuncs.com/compatible-mode/v1')


@dataclass
class DeepseekConfig(ServiceConfig):
    """DeepSeek API 配置。"""

    def __init__(self):
        super().__init__(base_url='https://api.deepseek.com/v1')


@dataclass
class AnthropicConfig(ServiceConfig):
    """Anthropic 原生 API 配置。

    中文学习注释：
    Anthropic 不在 URL 末尾加 /v1（与 OpenAI 不同），所以这里特别写明。
    用原生 API（而非 OpenAI 兼容代理）能用上 prompt cache、thinking 等高级功能。
    """

    def __init__(self):
        # without /v1, using Anthropic API
        super().__init__(base_url='https://api.anthropic.com')


class OpenaiConfig(ServiceConfig):
    """OpenAI 官方 API 配置。"""

    def __init__(self):
        super().__init__(base_url='https://api.openai.com/v1')


# 服务名称 → 配置对象的注册表
# 中文学习注释：通过 SERVICE_MAPPING 实现"按字符串名查配置"，
# 让 config.yaml 用 service: dashscope 即可指定供应商
SERVICE_MAPPING: Dict[str, ServiceConfig] = {
    'modelscope': ModelscopeConfig(),
    'dashscope': DashscopeConfig(),
    'deepseek': DeepseekConfig(),
    'anthropic': AnthropicConfig(),
    'openai': OpenaiConfig(),
}


def get_service_config(service_name: str) -> ServiceConfig:
    """按名查询服务配置；未知 service 返回空配置（让用户传 base_url）。

    中文学习注释：
    lower() 归一化大小写，避免用户传 'OpenAI' 失败。
    返回空 ServiceConfig 而非抛异常：让用户在 config 中显式传 base_url 时不报错。
    """
    if service_name.lower() in SERVICE_MAPPING:
        return SERVICE_MAPPING[service_name.lower()]
    else:
        return ServiceConfig()
