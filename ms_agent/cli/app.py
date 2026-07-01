# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块定义 'ms-agent app' 子命令——启动 web 应用（gradio UI）。

为什么独立成模块：
- ms-agent 不仅是 CLI 工具，还提供两个开箱即用的 web app（doc_research / fin_research）；
- 把"启动 app"的命令行处理与具体 app 解耦：本模块只负责参数解析和路由；
- 与 RunCMD（跑单次 agent）、UICMD（UI 调试器）形成 CLI 三件套。

架构意义：
- 是 ms-agent 用户使用 web app 的入口，比手动 import 启动更友好；
- 通过 mutually_exclusive_group 强制 app_type 必填，避免误启动；
- gradio 服务参数（server_name/port/share）通过 CLI 透传，方便部署。
"""
import argparse

from .base import CLICommand


def subparser_func(args):
    """ Function which will be called for a specific sub parser.

    中文学习注释：argparse 子命令的桥接函数：把解析后的 args 传给 AppCMD。
    """
    return AppCMD(args)


class AppCMD(CLICommand):
    """The app webui class.

    中文学习注释：
    AppCMD 是 'ms-agent app' 命令的实现，遵循 CLICommand 协议（define_args + execute）。

    字段含义：
    - name='app'：子命令名，在 cli.py 中通过 RunCMD/AppCMD/UICMD 注册；
    - args：argparse 解析后的 Namespace，包含 app_type/server_name/server_port/share。
    """

    name = 'app'

    def __init__(self, args):
        self.args = args

    @staticmethod
    def define_args(parsers: argparse.ArgumentParser):
        """
        Define args for the app command.

        中文学习注释：
        参数定义集中在 staticmethod，让 cli.py 在主 parser 上注册子命令时调用。

        关键设计：
        - mutually_exclusive_group(required=True)：保证 app_type 必填；
        - 默认 server_name='0.0.0.0'：监听所有网卡，便于跨机访问；
        - 默认 server_port=7860：gradio 默认端口，符合用户惯例；
        - --share：启用 gradio 公共分享链接（生产慎用，会暴露到公网）。
        """
        parser: argparse.ArgumentParser = parsers.add_parser(AppCMD.name)
        group = parser.add_mutually_exclusive_group(required=True)

        group.add_argument(
            '--app_type',
            type=str,
            default='doc_research',
            help=
            'The app type, supported values: `doc_research`, `fin_research`')

        parser.add_argument(
            '--server_name',
            type=str,
            default='0.0.0.0',
            help='The gradio server name to bind to.')

        parser.add_argument(
            '--server_port',
            type=int,
            default=7860,
            help='The gradio server port to bind to.')

        parser.add_argument(
            '--share',
            action='store_true',
            help='Whether to share the gradio app publicly.')

        # set_defaults(func=...)：把 subparser_func 挂到 args.func，让 cli.py 路由
        parser.set_defaults(func=subparser_func)

    def execute(self):
        """根据 app_type 启动对应的 gradio app。

        中文学习注释：
        懒导入：app 模块（doc_research / fin_research）很大，按需 import 避免影响其他子命令启动速度。
        """

        if self.args.app_type == 'doc_research':
            from ms_agent.app.doc_research import launch_server as launch_doc_research
            launch_doc_research(
                server_name=self.args.server_name,
                server_port=self.args.server_port,
                share=self.args.share)
        elif self.args.app_type == 'fin_research':
            from ms_agent.app.fin_research import launch_server as launch_fin_research
            launch_fin_research(
                server_name=self.args.server_name,
                server_port=self.args.server_port,
                share=self.args.share)
        else:
            raise ValueError(f'Unsupported app type: {self.args.app_type}')
