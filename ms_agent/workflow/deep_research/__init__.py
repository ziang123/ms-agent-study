"""
本模块是"深度研究"工作流的入口，导出所有研究方法论与具体工作流实现。

为什么独立成 deep_research 子包：
- 深度研究是 ms-agent 的核心业务场景之一，包含"问题拆解 + 多轮搜索 + 知识沉淀 + 报告生成"完整链路；
- 不同业务场景需要不同的方法论（BCG 矩阵、MECE、Pareto、SWOT、价值链等），抽象为 Principle 子类便于复用；
- 同时存在两套工作流实现（v1 / beta），便于 A/B 验证与渐进式升级。

架构意义：
- Principle：方法论模板，决定"如何拆解问题"；
- ResearchWorkflow / ResearchWorkflowBeta：编排器，决定"如何串联搜索-分析-总结"；
- 两者解耦：同一工作流可挂载不同 Principle，复用调度框架。
"""
from .principle import (BSGMatrixPrinciple, MECEPrinciple, ParetoPrinciple,
                        Principle, PyramidPrinciple, SWOTPrinciple,
                        ValueChainPrinciple)
from .research_workflow import ResearchWorkflow
from .research_workflow_beta import ResearchWorkflowBeta

__all__ = [
    'BSGMatrixPrinciple',
    'MECEPrinciple',
    'ParetoPrinciple',
    'Principle',
    'PyramidPrinciple',
    'ResearchWorkflow',
    'ResearchWorkflowBeta',
    'SWOTPrinciple',
    'ValueChainPrinciple',
]
