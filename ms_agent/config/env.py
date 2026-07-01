# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
Env 是 .env 文件 + 系统环境变量的统一加载器。
设计意义：
- 让用户把 API_KEY、URL、TOKEN 等敏感配置写入 .env 而非 yaml，避免泄露到 git；
- ms-agent 启动时统一读取 .env → 注入 os.environ，所有模块通过 os.getenv 即可访问；
- 用户传入的 envs 字典与 os.environ 合并，优先级：envs > os.environ > .env 文件。
"""
import os
from copy import copy
from typing import Dict, Optional

from dotenv import load_dotenv


class Env:
    """环境变量加载工具类。

    中文学习注释：
    无实例工厂类，仅暴露两个 staticmethod：
    - load_dotenv_into_environ：把 .env 文件载入到 os.environ；
    - load_env：在 load_dotenv 基础上合并用户字典并返回。
    """

    @staticmethod
    def load_dotenv_into_environ(dotenv_path: Optional[str] = None) -> None:
        """Load key=value pairs from a .env file into ``os.environ``.

        Does not override variables already set in the process environment.

        If ``dotenv_path`` is given, loads that file; it must exist.
        If ``dotenv_path`` is None, loads ``<cwd>/.env`` when that file exists;
        a missing default file is a no-op.

        中文学习注释：
        关键设计：override=False。
        意味着进程已有的环境变量优先级高于 .env 文件——
        允许 CI/容器通过环境变量覆盖本地 .env，避免无意中污染线上配置。

        路径处理：
        - 显式 dotenv_path：必须存在，否则抛 FileNotFoundError；
        - 缺省：从 cwd/.env 加载，文件不存在时静默 no-op（开发体验友好）。
        """
        if dotenv_path is not None:
            path = os.path.abspath(os.path.expanduser(dotenv_path))
            if not os.path.isfile(path):
                raise FileNotFoundError(f'Env file not found: {path}')
            load_dotenv(path, override=False)
        else:
            default = os.path.join(os.getcwd(), '.env')
            if os.path.isfile(default):
                load_dotenv(default, override=False)

    @staticmethod
    def load_env(envs: Dict[str, str] = None,
                 dotenv_path: Optional[str] = None) -> Dict[str, str]:
        """Load .env into the process env, then merge with ``envs`` and return.

        中文学习注释：
        三层合并：
        1. .env 文件 → os.environ（不覆盖已有）；
        2. copy(os.environ) → _envs；
        3. _envs.update(envs)：用户字典覆盖前两层。

        返回的字典被 Config._update_config 用于：
        - 替换 yaml 中 <KEY> 占位符；
        - 命中同名字段直接覆盖。
        """
        Env.load_dotenv_into_environ(dotenv_path)
        _envs = copy(os.environ)
        _envs.update(envs or {})
        return _envs
