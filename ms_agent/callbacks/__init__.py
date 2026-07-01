# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（包概览）：
本包是 ms-agent 的"回调钩子"系统，让用户可以在 Agent 生命周期的关键节点插入自定义逻辑。

为什么独立成包：
- 解耦"核心执行流程"与"业务自定义钩子"：Agent 主流程不感知有哪些 callback；
- 通过 callbacks_mapping 注册中心，支持按名字加载内置 callback（input_callback 等）；
- 用户可继承 Callback 基类自实现，通过 trust_remote_code 加载自定义 .py 文件。

钩子点（详见 base.Callback 定义）：
- on_task_begin / on_task_end：任务开始/结束；
- on_generate_response：LLM 生成前；
- on_tool_call / after_tool_call：工具调用前后；
... 等等。

架构意义：
- 是"开放-封闭"原则的典型实现：Agent 主流程封闭，Callback 接口开放扩展；
- 与 callback Pattern / Observer Pattern 设计相似；
- 让框架核心保持简洁，业务定制通过 callback 完成。
"""
from .base import Callback
from .utils import callbacks_mapping
