"""
中文学习注释（模块概览）：
本模块定义所有 CLI 子命令的抽象基类 CLICommand。

为什么独立成模块：
- 让多个子命令（run/app 等）共享同一抽象，便于 CLI 主入口统一调度；
- 强制每个子命令实现 define_args + execute 两个方法，避免遗漏；
- 是 ms-agent CLI 的"协议契约"。

架构意义：
- 在 CLI 子系统中位于"命令模式"的 Command 抽象位置；
- 主入口 cli.py 通过遍历所有 CLICommand 子类，自动注册子命令；
- 添加新子命令只需新建一个继承 CLICommand 的类，无需改动主入口。
"""
from abc import ABC, abstractmethod
from argparse import ArgumentParser


class CLICommand(ABC):
    """The base class for CLI command classes.

    Derive from this class if there is a new command line tool.

    中文学习注释：
    所有 CLI 子命令的抽象基类，强制子类实现两个方法：

    1. define_args（静态方法）：定义本命令的命令行参数；
       - 接收 ArgumentParser，子类通过 add_argument 注册参数；
       - 静态方法是因为主入口在还没创建实例之前就需要调用它来注册子解析器。

    2. execute（实例方法）：实际执行命令；
       - 在解析参数完成后被调用；
       - 子类负责把 args 转化为业务调用。

    设计模式：典型的 Command Pattern + Template Method Pattern。
    """

    @staticmethod
    @abstractmethod
    def define_args(parsers: ArgumentParser):
        """注册本命令的命令行参数。

        中文学习注释：
        子类必须实现：通过 parsers.add_argument(...) 添加 CLI 参数。
        例如：parsers.add_argument('--model', type=str)
        """
        raise NotImplementedError()

    @abstractmethod
    def execute(self):
        """执行本命令的业务逻辑。

        中文学习注释：
        子类必须实现：解析后的参数已经在 self.args 上（由具体子类约定），
        execute 负责把参数转化为业务调用并输出结果。
        """
        raise NotImplementedError()
