# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块实现 ms-agent 的核心 CLI 子命令——`ms-agent run`，启动 agent 或 workflow 执行。

为什么独立成模块：
- 这是 ms-agent 最常用的命令，需要支持多种入口方式（config 文件、内置 project、查询字符串）；
- 把"参数解析 → 配置加载 → 引擎选择 → 异步执行"的完整链路封装为单一入口；
- 通过 --project 参数提供"内置项目"快捷方式，降低新用户上手成本。

架构意义：
- 在 CLI 体系中位于：CLICommand（基类）→ RunCMD（本模块实现）；
- 调用链：用户命令 → RunCMD.execute → Config.from_task → AgentLoader/WorkflowLoader → 实际执行；
- 通过 Config.is_workflow 自动分流到 Agent 或 Workflow 引擎。

关键设计：
- 多源 config 解析：本地路径 / ModelScope Hub ID / 内置 project；
- env 文件加载：自动找 ./.env 或显式 --env 路径；
- ASCII art + 作者署名：让 CLI 输出有"项目签名"，提升用户体验；
- 异步入口：用 asyncio.run 启动引擎的 async run，桥接同步 CLI 与异步 agent。
"""
import argparse
import asyncio
import os
from importlib import resources as importlib_resources

from ms_agent.config import Config
from ms_agent.config.env import Env
from ms_agent.utils import get_logger, strtobool
from ms_agent.utils.constants import AGENT_CONFIG_FILE, MS_AGENT_ASCII
from omegaconf import OmegaConf

from .base import CLICommand

logger = get_logger()


def subparser_func(args):
    """ Function which will be called for a specific sub parser.

    中文学习注释：argparse 子命令工厂函数，把 args 包装成 RunCMD 实例。
    """
    return RunCMD(args)


def list_builtin_projects():
    """中文学习注释：
    列出 ms_agent/projects 目录下的所有内置项目。

    使用 importlib.resources：兼容 zipped install 等场景，比 os.listdir 健壮。
    异常时返回空列表 + warning：让 --help 输出依然可用，不因资源问题崩溃。
    """
    try:
        root = importlib_resources.files('ms_agent').joinpath('projects')
        if not root.exists():
            return []
        return sorted([p.name for p in root.iterdir() if p.is_dir()])
    except Exception as e:
        # Fallback: don't let help crash just because a resource is unavailable.
        logger.warning(f'Could not list built-in projects: {e}')
        return []


def project_help_text():
    """中文学习注释：动态生成 --project 参数的 help 文本，列出可用项目。

    动态 help 的好处：用户加新项目时无需修改代码，--help 自动同步。
    """
    projects = list_builtin_projects()
    if projects:
        return (
            'Built-in bundled project name under package ms_agent/projects. '
            f'Available: {", ".join(projects)}')
    return 'Built-in bundled project name under package ms_agent/projects.'


class RunCMD(CLICommand):
    """中文学习注释：
    `ms-agent run` 命令实现。

    设计要点：
    1. 大量参数：覆盖配置加载、API key、模型选择、缓存、特性开关等；
    2. --query 可选：未提供时进入交互模式（多轮对话）；
    3. --config / --project 互斥：一个是用户自定义，一个是内置；
    4. trust_remote_code / load_cache 用 strtobool 转字符串为布尔：
       让用户可以传 'true'/'false'/'yes'/'no' 等多种写法。
    """
    name = 'run'

    def __init__(self, args):
        self.args = args

    @staticmethod
    def define_args(parsers: argparse.ArgumentParser):
        """Define args for run command.

        中文学习注释：
        定义 `ms-agent run` 的所有参数。

        参数分类：
        1. 配置入口：--config / --project / --env
        2. 输入：--query
        3. API key：--openai_api_key / --modelscope_api_key
        4. 行为开关：--trust_remote_code / --load_cache
        5. 扩展：--mcp_config / --mcp_server_file / --animation_mode / --knowledge_search_paths
        """
        projects = list_builtin_projects()  # 启动时枚举一次，避免每次 --help 都遍历。

        parser: argparse.ArgumentParser = parsers.add_parser(RunCMD.name)
        parser.add_argument(
            '--env',
            required=False,
            type=str,
            default=None,
            metavar='PATH',
            help=
            'Path to a .env file. If omitted, loads ./.env from the current '
            'working directory when present; missing file is ignored.')
        parser.add_argument(
            '--query',
            required=False,
            type=str,
            help=
            'The query or prompt to send to the LLM. If not set, will enter an interactive mode.'
        )
        parser.add_argument(
            '--config',
            required=False,
            type=str,
            default=None,
            help='The directory or the repo id of the config file')
        parser.add_argument(
            '--project',
            required=False,
            type=str,
            default=None,
            choices=projects,  # argparse 自动校验输入在 choices 中。
            help=project_help_text(),
        )
        parser.add_argument(
            '--trust_remote_code',
            required=False,
            type=str,
            default='false',
            help='Trust the code belongs to the config file, default False')
        parser.add_argument(
            '--load_cache',
            required=False,
            type=str,
            default='false',
            help=
            'Load previous step histories from cache, this is useful when a query fails and retry'
        )
        parser.add_argument(
            '--mcp_config',
            required=False,
            type=str,
            default=None,
            help='The extra mcp server config')
        parser.add_argument(
            '--mcp_server_file',
            required=False,
            type=str,
            default=None,
            help='An extra mcp server file.')
        parser.add_argument(
            '--openai_api_key',
            required=False,
            type=str,
            default=None,
            help='API key for accessing an OpenAI-compatible service.')
        parser.add_argument(
            '--modelscope_api_key',
            required=False,
            type=str,
            default=None,
            help='API key for accessing ModelScope api-inference services.')
        parser.add_argument(
            '--animation_mode',
            required=False,
            type=str,
            choices=['auto', 'human'],
            default=None,
            help=
            'Animation mode for video_generate project: auto (default) or human.'
        )
        parser.add_argument(
            '--knowledge_search_paths',
            required=False,
            type=str,
            default=None,
            help=
            'Comma-separated list of paths for knowledge search. When provided, enables SirchmunkSearch using LLM config from llm module.'
        )
        parser.set_defaults(func=subparser_func)

    def execute(self):
        """中文学习注释：
        命令执行入口，处理 --project 参数。

        --project 处理逻辑：
        1. 与 --config 互斥（避免歧义）；
        2. 用 importlib_resources 找内置 project 目录；
        3. 用 as_file 上下文管理器：兼容 zip 包安装（自动解压到临时目录）；
        4. 转化为 --config 路径后调用 _execute_with_config 复用主流程。
        """
        if getattr(self.args, 'project', None):
            if self.args.config:
                raise ValueError(
                    'Please specify only one of --config or --project')

            project = self.args.project
            project_trav = importlib_resources.files('ms_agent').joinpath(
                'projects', project)

            if not project_trav.exists():
                # 中文学习注释：错误时枚举可用项目，让用户立刻看到正确选项。
                projects_root = importlib_resources.files('ms_agent').joinpath(
                    'projects')
                available = []
                if projects_root.exists():
                    available = [
                        p.name for p in projects_root.iterdir() if p.is_dir()
                    ]
                raise ValueError(
                    f'Unknown project: {project}. Available: {available}')

            # as_file ensures we get a real filesystem path even if installed as zip
            # 中文学习注释：as_file 把 Traversable（可能是 zip 内）转为真实文件系统路径。
            with importlib_resources.as_file(project_trav) as project_dir:
                self.args.config = str(project_dir)
                return self._execute_with_config()
        return self._execute_with_config()

    def _execute_with_config(self):
        """中文学习注释：
        统一的配置加载与执行流程。

        关键步骤：
        1. 加载 .env 到环境变量；
        2. 解析 config 路径：用户指定 → 当前目录 agent.yaml → 内置默认；
        3. 字符串布尔参数转换；
        4. 打印 ASCII art + 作者署名；
        5. 加载 Config，根据是否是 workflow 选择引擎；
        6. asyncio.run 启动异步引擎。
        """
        Env.load_dotenv_into_environ(getattr(self.args, 'env', None))

        if not self.args.config:
            # 中文学习注释：config 默认值的两层 fallback：cwd/agent.yaml → 内置默认。
            current_dir = os.getcwd()
            if os.path.exists(os.path.join(current_dir, AGENT_CONFIG_FILE)):
                self.args.config = os.path.join(current_dir, AGENT_CONFIG_FILE)
            else:
                # Use built-in default agent.yaml from package
                default_config_path = importlib_resources.files(
                    'ms_agent').joinpath('agent', AGENT_CONFIG_FILE)
                with importlib_resources.as_file(
                        default_config_path) as config_file:
                    self.args.config = str(config_file)
        elif not os.path.exists(self.args.config):
            # 路径不存在 → 视为 ModelScope repo id，从 hub 下载
            from modelscope import snapshot_download
            self.args.config = snapshot_download(self.args.config)
        self.args.trust_remote_code = strtobool(
            self.args.trust_remote_code)  # noqa
        self.args.load_cache = strtobool(self.args.load_cache)

        # Propagate animation mode via environment variable for downstream code agents
        # 中文学习注释：通过环境变量传递参数给下游 agent，避免修改 agent 的接口签名。
        if getattr(self.args, 'animation_mode', None):
            os.environ['MS_ANIMATION_MODE'] = self.args.animation_mode

        if os.path.isfile(self.args.config):
            config_path = os.path.abspath(self.args.config)
        else:
            config_path = self.args.config
        author_file = os.path.join(config_path, 'author.txt')
        author = ''
        if os.path.exists(author_file):
            with open(author_file, 'r') as f:
                author = f.read()
        # 中文学习注释：ANSI 蓝色字符的开始/结束，让 ASCII art 有颜色（多数终端支持）。
        blue_color_prefix = '\033[34m'
        blue_color_suffix = '\033[0m'
        print(
            blue_color_prefix + MS_AGENT_ASCII + blue_color_suffix, flush=True)
        line_start = '═════════════════════════Workflow Contributed By════════════════════════════'
        line_end = '════════════════════════════════════════════════════════════════════════════'
        if author:
            # 显示作者署名：让用户知道这个 workflow 是谁做的，鼓励社区贡献
            print(
                blue_color_prefix + line_start + blue_color_suffix, flush=True)
            print(
                blue_color_prefix + author.strip() + blue_color_suffix,
                flush=True)
            print(blue_color_prefix + line_end + blue_color_suffix, flush=True)

        config = Config.from_task(self.args.config)

        # If knowledge_search_paths is provided, configure SirchmunkSearch
        # 中文学习注释：
        # 命令行注入 knowledge_search 配置：让用户无需修改 yaml 就能开启知识库搜索。
        # OmegaConf.to_container + create 是"修改 + 还原"的标准做法，避免直接改 DictConfig 的底层结构。
        if getattr(self.args, 'knowledge_search_paths', None):
            paths = [
                p.strip() for p in self.args.knowledge_search_paths.split(',')
                if p.strip()
            ]
            if paths:
                if 'knowledge_search' not in config or not config.knowledge_search:
                    # No existing knowledge_search config, create minimal config
                    # LLM settings will be auto-reused from llm module by SirchmunkSearch
                    knowledge_search_config = {
                        'name': 'SirchmunkSearch',
                        'paths': paths,
                        'work_path': './.sirchmunk',
                        'mode': 'FAST',
                    }
                    config['knowledge_search'] = OmegaConf.create(
                        knowledge_search_config)
                else:
                    # Existing knowledge_search config found, only update paths
                    # LLM settings are already handled by SirchmunkSearch internally
                    existing = OmegaConf.to_container(
                        config.knowledge_search, resolve=True)
                    existing['paths'] = paths
                    config['knowledge_search'] = OmegaConf.create(existing)

        # 中文学习注释：根据配置类型分流到 Workflow 或 Agent 引擎。
        if Config.is_workflow(config):
            from ms_agent.workflow.loader import WorkflowLoader
            engine = WorkflowLoader.build(
                config_dir_or_id=self.args.config,
                config=config,
                mcp_server_file=self.args.mcp_server_file,
                load_cache=self.args.load_cache,
                trust_remote_code=self.args.trust_remote_code)
        else:
            from ms_agent.agent.loader import AgentLoader
            engine = AgentLoader.build(
                config_dir_or_id=self.args.config,
                config=config,
                mcp_server_file=self.args.mcp_server_file,
                load_cache=self.args.load_cache,
                trust_remote_code=self.args.trust_remote_code)
        asyncio.run(engine.run(self.args.query))  # asyncio.run 启动新事件循环跑异步 engine.run。
