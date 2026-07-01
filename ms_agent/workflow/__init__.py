# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块是 workflow 子系统的入口，负责把"工作流抽象 + 具体工作流类型 + 加载器"集中导出。

为什么独立成 workflow 包：
- ms-agent 中很多复杂任务无法用单 agent 一次完成（如深度研究、文档分析），需要"多步编排"；
- 把"如何拆分步骤、如何组合 agent"封装为 Workflow 抽象，让上层只需声明"我要跑哪个工作流"；
- ChainWorkflow（线性串联）、DagWorkflow（有向无环图编排）覆盖大多数业务场景。

架构意义：
- 与 agent 层的解耦：Workflow 调度 agent，但不关心 agent 内部细节；
- 与 deep_research 等业务层的桥梁：通过 ResearchWorkflow 等子类把通用编排能力落到具体场景；
- WorkflowLoader 提供"配置驱动的工作流构建"，对应 ms-agent 的 yaml 配置加载约定。
"""
from .base import Workflow
from .chain_workflow import ChainWorkflow
from .dag_workflow import DagWorkflow
from .loader import WorkflowLoader
