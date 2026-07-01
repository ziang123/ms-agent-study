"""
中文学习注释（模块概览）：
本模块是 ms-agent CLI 的主入口，负责解析子命令并分派到对应处理器。

为什么独立成模块：
- ms-agent 提供多个子命令（run / app / ui），每个有独立的参数和处理逻辑；
- 把"主入口 + 子命令分派"集中在此，避免散落到各处；
- 通过 argparse subparsers 实现 git 风格的子命令体系。

架构意义：
- 是 setup.py 中 entry_points 注册的 ms-agent 命令；
- 是用户与 ms-agent 框架交互的第一入口；
- 子命令各自定义参数，通过 args.func 路由到具体 Cmd 类的 execute 方法。
"""
import argparse

from ms_agent.cli.app import AppCMD
from ms_agent.cli.run import RunCMD
from ms_agent.cli.ui import UICMD


def run_cmd():
    """This is the entrance of the all the cli commands.

    This cmd imports all other sub commands, for example, `run` and `app`.

    中文学习注释：
    CLI 的 main 入口函数。

    流程：
    1. 创建主 parser；
    2. 调每个子命令的 define_args 注册子 parser；
    3. parse_known_args：未知参数交给 config.py 处理（让用户传任意 OmegaConf 风格参数）；
    4. 如果没匹配到子命令，打印帮助；
    5. 否则用 args.func 创建命令对象并 execute。

    为什么用 parse_known_args 而非 parse_args：
    - ms-agent 允许用户通过 CLI 传任意 config 字段（如 --model gpt-4），无法预先定义；
    - parse_known_args 把未识别参数留给后续处理，让 CLI 更灵活。
    """
    parser = argparse.ArgumentParser(
        'ModelScope-agent Command Line tool',
        usage='ms-agent <command> [<args>]')

    subparsers = parser.add_subparsers(
        help='ModelScope-agent commands helpers')

    # 注册三个子命令：run（跑 agent）、app（启 web app）、ui（启 UI）
    RunCMD.define_args(subparsers)
    AppCMD.define_args(subparsers)
    UICMD.define_args(subparsers)

    # unknown args will be handled in config.py
    # 中文学习注释：未识别参数（如 --model、--output_dir 等）交给 OmegaConf 处理，实现"任意 config 字段"
    args, _ = parser.parse_known_args()

    if not hasattr(args, 'func'):
        # 没匹配到子命令：打印帮助提示用户用 ms-agent run / app / ui
        parser.print_help()
        exit(1)
    cmd = args.func(args)
    cmd.execute()


if __name__ == '__main__':
    # 支持 python -m ms_agent.cli.cli 直接运行
    run_cmd()
