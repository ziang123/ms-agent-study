# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块实现 ms-agent 的 webui CLI 子命令——`ms-agent ui`，启动 Web 界面服务。

为什么独立成模块：
- WebUI 是 ms-agent 提供的可视化操作界面（FastAPI 后端 + 前端框架）；
- 把"如何启动 WebUI"封装为 CLI 子命令，让用户无需手动 cd 到 webui 目录运行；
- 自动处理多种部署场景：开发模式（reload）、生产模式（已构建）、首次运行（自动构建）。

架构意义：
- 在 CLI 体系中位于：CLICommand（基类）→ UICMD（本模块实现）；
- 与其他 CLI 命令（run/serve）并列，作为"可视化入口"的开发者命令；
- 解耦后端启动与前端构建：用户可单独控制 production/reload 等场景。
"""
import argparse
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

from .base import CLICommand


def subparser_func(args):
    """ Function which will be called for a specific sub parser.

    中文学习注释：argparse 子命令的工厂函数：把解析后的 args 包装成 UICMD 实例并返回。
    通过 set_defaults(func=...) 注册，main 入口拿到 func(args) 即可分发。
    """
    return UICMD(args)


class UICMD(CLICommand):
    """The webui command class.

    中文学习注释：
    `ms-agent ui` 命令实现。

    设计要点：
    1. define_args 是静态方法：让 CLI 入口在解析前就能注册参数；
    2. execute 是实例方法：args 通过 __init__ 注入，便于测试时替换；
    3. 支持 dev/prod 双模式：dev 自动 npm run build，prod 要求预构建；
    4. 自动开浏览器：通过守护线程延迟 1.5s 后打开（等服务器起好）。
    """

    name = 'ui'

    def __init__(self, args):
        self.args = args

    @staticmethod
    def define_args(parsers: argparse.ArgumentParser):
        """Define args for the ui command.

        中文学习注释：
        定义 `ms-agent ui` 子命令的参数。

        参数选择理由：
        - host 默认 0.0.0.0：可被局域网访问；
        - port 默认 7860：与 Gradio 默认端口一致，降低用户记忆成本；
        - reload：开发模式自动热更新；
        - production：生产模式（不自动构建前端，要求预构建）；
        - no-browser：CI/远程服务器场景关闭自动开浏览器。
        """
        parser: argparse.ArgumentParser = parsers.add_parser(UICMD.name)
        parser.add_argument(
            '--host',
            type=str,
            default='0.0.0.0',
            help='The server host to bind to.')
        parser.add_argument(
            '--port',
            type=int,
            default=7860,
            help='The server port to bind to.')
        parser.add_argument(
            '--reload',
            action='store_true',
            help='Enable auto-reload for development.')
        parser.add_argument(
            '--production',
            action='store_true',
            help='Run in production mode (serve built frontend).')
        parser.add_argument(
            '--no-browser',
            action='store_true',
            help='Do not automatically open browser.')
        parser.set_defaults(func=subparser_func)  # 注册分发函数：主入口拿到 args.func(args) 即可调用本模块。

    def execute(self):
        """中文学习注释：
        执行 ui 命令的核心方法。

        关键步骤：
        1. 三层路径回退查找 webui 目录：开发环境/已安装包/cwd；
        2. 检查前端构建状态，必要时自动构建（dev 模式）；
        3. 把 backend 加入 sys.path 并切换 cwd（FastAPI 习惯相对路径）；
        4. 启动浏览器（延迟 1.5s 等服务器起好）；
        5. finally 恢复 sys.argv 和 cwd：避免污染调用方环境。
        """
        current_file = Path(__file__).resolve()
        # 中文学习注释：从当前文件向上四级找仓库根目录（开发模式安装路径）。
        project_root = current_file.parent.parent.parent.parent
        webui_dir = project_root / 'webui'

        if not webui_dir.exists():
            # 已安装包模式：webui 在 ms_agent 包目录下
            import ms_agent
            ms_agent_path = Path(ms_agent.__file__).parent
            webui_dir = ms_agent_path / 'webui'

        if not webui_dir.exists():
            webui_dir = Path.cwd() / 'webui'  # 兜底：当前工作目录下的 webui。

        backend_dir = webui_dir / 'backend'
        frontend_dir = webui_dir / 'frontend'

        if not webui_dir.exists() or not backend_dir.exists():
            print('Error: WebUI directory not found.')
            sys.exit(1)

        frontend_dist = frontend_dir / 'dist'
        frontend_built = frontend_dist.exists() and (frontend_dist
                                                     / 'index.html').exists()

        if self.args.production and not frontend_built:
            # production 模式严格要求预构建：避免线上偷偷跑 npm install
            print(
                'Error: Frontend not built. Please run "npm run build" in webui/frontend first.'
            )
            sys.exit(1)

        if not self.args.production and not frontend_built:
            # 开发模式：自动构建（用户友好，避免手动 cd + npm 命令）
            if self._build_frontend(frontend_dir):
                frontend_built = True

        # 0.0.0.0 表示监听所有网卡，但浏览器要打开 localhost
        browser_host = 'localhost' if self.args.host == '0.0.0.0' else self.args.host
        browser_url = f'http://{browser_host}:{self.args.port}'

        backend_str = str(backend_dir)
        if backend_str not in sys.path:
            sys.path.insert(0, backend_str)  # 插到 sys.path 头部：保证优先 import backend 内的模块。

        original_argv = sys.argv
        original_cwd = os.getcwd()
        try:
            os.chdir(backend_dir)  # FastAPI 通常依赖相对路径（如 templates/）。
            from main import main  # 延迟 import：避免在 sys.path 修改前 import 失败。

            # 重写 sys.argv：把本命令的参数转换为 backend main.py 的参数
            sys.argv = [
                'main.py',
                '--host',
                self.args.host,
                '--port',
                str(self.args.port),
            ]
            if self.args.reload:
                sys.argv.append('--reload')

            if not self.args.no_browser and frontend_built:
                # 守护线程开浏览器：daemon=True 让进程退出时自动清理
                def open_browser():
                    time.sleep(1.5)  # 等服务器先起来；1.5 秒是 FastAPI 启动的经验值。
                    webbrowser.open(browser_url)

                browser_thread = threading.Thread(
                    target=open_browser, daemon=True)
                browser_thread.start()

            main()
        except KeyboardInterrupt:
            print('\nShutting down...')
            sys.exit(0)
        except Exception as e:
            print(f'Error starting WebUI: {e}')
            import traceback
            traceback.print_exc()
            sys.exit(1)
        finally:
            # 恢复环境：避免污染调用方（重要！否则后续命令会出现奇怪错误）
            sys.argv = original_argv
            os.chdir(original_cwd)

    def _build_frontend(self, frontend_dir: Path) -> bool:
        """中文学习注释：
        自动构建前端的辅助方法，返回构建成功与否。

        关键步骤：
        1. 探活 npm（5 秒超时）：避免在没装 Node 的环境长时间挂起；
        2. node_modules 不存在则 npm install（300 秒超时容纳依赖下载）；
        3. npm run build：执行打包，输出到 dist 目录。

        所有 subprocess 都用 capture/PIPE 捕获输出：避免子进程日志污染主流程。
        """
        import subprocess

        try:
            subprocess.run(['npm', '--version'],
                           capture_output=True,
                           check=True,
                           timeout=5)  # 短超时：探活足够。
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError,
                FileNotFoundError):
            return False

        node_modules = frontend_dir / 'node_modules'
        if not node_modules.exists():
            try:
                subprocess.run(['npm', 'install'],
                               cwd=frontend_dir,
                               check=True,
                               timeout=300,  # 5 分钟：容纳大型依赖下载。
                               stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE)
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                return False

        try:
            subprocess.run(['npm', 'run', 'build'],
                           cwd=frontend_dir,
                           check=True,
                           timeout=300,
                           stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE)
            return True
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
            return False
