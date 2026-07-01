# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块是 utils 子包入口，集中导出框架级通用工具。

为什么独立成 utils 子包：
- ms-agent 各处都需要"日志 / 重试 / 提示词 / 历史读写"等基础能力；
- 散落到各业务模块会重复实现，集中在 utils 便于复用；
- 按功能拆分子模块（llm_utils / logger / prompt / utils）避免单文件过大。

架构意义：
- 在框架最底层，被所有业务模块依赖；
- 不依赖任何业务模块（避免循环 import）；
- 提供"框架级常量"如 MAX_CONTINUE_RUNS（agent 最大续跑次数）。
"""
from .llm_utils import async_retry, retry
from .logger import get_logger
from .prompt import get_fact_retrieval_prompt
from .utils import (assert_package_exist, enhance_error, read_history,
                    save_history, strtobool)

# 中文学习注释：MAX_CONTINUE_RUNS = 3 是 agent 在异常中断后自动续跑的最大次数
# 设为 3 是经验值：过多易导致死循环烧 token，过少又来不及恢复偶发故障
MAX_CONTINUE_RUNS = 3
