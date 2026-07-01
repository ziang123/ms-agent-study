"""
中文学习注释（包概览）：
本包封装了基于 ms-agent 框架构建的"高层应用"（Application Layer）。

为什么独立成包：
- 与 agent/、workflow/、tools/ 这些"框架基础设施"区分开；
- app/ 下是"开箱即用的端到端业务流程"：用户可以直接 import 使用，无需自己拼装组件；
- 当前包含两大场景：
    - fin_research.py：金融研究端到端 workflow（数据获取 → 分析 → 报告生成）；
    - doc_research.py：文档研究端到端 workflow（解析 → 检索 → 综合 → 报告）。

架构意义：
- 体现"框架 vs 应用"分层：app/ 演示如何把 Agent/Workflow/Tools 拼装成完整解决方案；
- 用户可以参考 app/ 的实现模式，构建自己的领域应用；
- 也是 ms-agent 框架能力的最直观展示窗口。
"""
