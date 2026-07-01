# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（包概览）：
本包是 ms-agent 的命令行接口（CLI）入口实现。

为什么独立成包：
- CLI 与库 API 是两种不同的使用方式：库 API 编程式调用，CLI 终端交互；
- 把 CLI 解析、命令路由、终端 UI 等逻辑集中在 cli/，与库代码解耦；
- 通过 setup.py 的 entry_points 把 ms-agent 命令注册为可执行脚本。

架构组件：
- cli.py：主入口，解析命令行参数；
- run.py：实际执行 agent 的命令实现；
- app.py：app 子命令（启动 fin_research / doc_research 等高层应用）；
- ui.py：终端 UI 工具（彩色输出、进度条、表格等）；
- base.py：CLI 基础类。

架构意义：
- 提供"零代码使用 ms-agent"的入口：用户通过命令行就能体验框架；
- 是 README 示例的执行支撑。
"""
