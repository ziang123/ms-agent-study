# flake8: noqa
"""
本模块定义"深度研究方法论"的抽象基类与多种经典商学院方法论的实现。

为什么独立成模块：
- 同一个研究流程可以选择不同方法论拆解问题（BCG 矩阵 / MECE / Pareto / 金字塔 / SWOT / 价值链）；
- 把方法论抽象为 Principle 类，让 ResearchWorkflow 在运行时通过依赖注入选择策略；
- 每个方法论自带"breakdown 提示词"，统一了"如何让 LLM 做结构化分析"的接口。

架构意义：
- 经典策略模式（Strategy Pattern）：研究流程不变，方法论可替换；
- 提示词与代码解耦：未来调优只需改提示词文本，不改流程代码；
- 三段式提示词模板：breakdown（拆解） → todo（清单） → convert_todo（结构化），覆盖典型研究链路。
"""


class Principle:
    """方法论基类：定义"研究方法论"的标准三段式提示词。


    Principle 是策略模式的抽象角色，子类只需重写 breakdown_prompt（拆解提示词）即可定制具体方法论。
    todo_prompt 与 convert_todo_prompt 是所有方法论共享的标准化阶段，无需子类重写。

    三段式职责：
    1. breakdown_prompt：让 LLM 用某种方法论自上而下拆解问题（输出 markdown）；
    2. todo_prompt：把拆解结果转成可执行的 todo list（含任务层级和勾选框）；
    3. convert_todo_prompt：把 markdown todo 列表转成结构化 JSON，便于后续自动调度。

    设计取舍：
    - 用普通 class 而非 Protocol/ABC：保持简单，子类只需 super().__init__() 即可继承公共阶段；
    - 默认值用 `or`：允许调用方传 None 由基类填默认值，也允许完全自定义。
    """

    def __init__(self, breakdown_prompt: str = None):
        # 默认 breakdown：通用"系统性分析方案"提示，作为兜底；具体方法论在子类覆盖
        self.breakdown_prompt: str = breakdown_prompt or """\n首先生成一份系统性的分析方案，自上而下breakdown，输出markdown格式：\n
                """

        # todo_prompt：标准化的 todo 列表格式，所有方法论共用
        # 形式约定 # Title / ## Main task / ## T1: ... 的目的：让 LLM 输出可机器解析的层级结构
        self.todo_prompt: str = """"\n基于上述breakdown，生成todo list，输出markdown格式，形式必须遵循：\n
                # Title

                ## Main task

                - [ ] xxx

                ---

                ## T1: xxx

                - [ ] T1.1 xxx
                - [ ] T1.2 xxx

                ## T2: xxx

                - [ ] T2.1 xxx
                \n
                """

        # convert_todo_prompt：把 markdown todo 转 JSON 的提示词
        # 字段固定为 main_goal/tasks/category/items 是与下游执行器（如 todolist_tool）的契约
        self.convert_todo_prompt: str = """
                \n\n将以上markdown格式的todo list转换成python的list格式，字段构成必须遵循以下json格式，且仅输出json数据：
                [
                    {
                        "main_goal": "",
                        "tasks": [
                            {
                                "category": "",
                                "items": [
                                    {"description": "", "completed": false},
                                    {"description": "", "completed": false},
                                    {"description": "", "completed": false}
                                ]
                            },
                            {
                                "category": "",
                                "items": [
                                    {"description": "", "completed": false},
                                    {"description": "", "completed": false}
                                ]
                            }
                        ]
                    }
                ]
                \n"""


class BSGMatrixPrinciple(Principle):
    """BCG 波士顿矩阵分析法。


    适合用"市场增长率 × 相对市场份额"二维矩阵分析业务/产品组合。
    典型场景：企业战略分析、产品组合优化（明星/现金牛/问题/瘦狗四象限）。
    """

    def __init__(self, breakdown_prompt: str = None):
        super().__init__(breakdown_prompt=breakdown_prompt)

        # 重写 breakdown：明确告诉 LLM 用 BCG 矩阵思考
        self.breakdown_prompt = breakdown_prompt or '\n首先使用Boston Matrix Analysis Principle(Boston Consulting Group matrix analysis)来拆解和分析上述问题，输出markdown格式：'


class ParetoPrinciple(Principle):
    """80/20 帕累托原则。


    适合"找出影响 80% 结果的 20% 关键因素"的场景。
    典型场景：质量管理、用户行为分析、成本优化中的关键问题识别。
    """

    def __init__(self, breakdown_prompt: str = None):
        super().__init__(breakdown_prompt=breakdown_prompt)

        self.breakdown_prompt = breakdown_prompt or '\n首先使用Pareto Principle(80/20 Rule)来拆解和分析上述问题，输出markdown格式：'


class MECEPrinciple(Principle):
    """MECE 原则（相互独立、完全穷尽）。


    麦肯锡咨询公司的核心方法论：把问题拆成"互斥且穷尽"的子问题，避免遗漏与重叠。
    适合复杂问题的结构化拆解，是大多数商业咨询的默认拆解范式。
    """

    def __init__(self, breakdown_prompt: str = None):
        super().__init__(breakdown_prompt=breakdown_prompt)

        self.breakdown_prompt = breakdown_prompt or '\n首先使用MECE原则(Mutually Exclusive and Collectively Exhaustive)来拆解和分析上述问题，输出markdown格式：'


class PyramidPrinciple(Principle):
    """金字塔原理（Barbara Minto）。


    "结论先行 + 论据自上而下展开"的结构化思考方法。
    适合需要"逐层论证"的复杂分析场景，最终输出适合做演示报告或写白皮书。
    """

    def __init__(self, breakdown_prompt: str = None):
        super().__init__(breakdown_prompt=breakdown_prompt)

        self.breakdown_prompt = breakdown_prompt or '\n首先使用金字塔原理(Pyramid Principle)来拆解和分析上述问题，输出markdown格式：'


class SWOTPrinciple(Principle):
    """SWOT 分析法（优势、劣势、机会、威胁）。


    经典战略分析框架，用四象限同时考虑"内部条件 × 外部环境"。
    适合企业战略评估、项目可行性分析。
    """

    def __init__(self, breakdown_prompt: str = None):
        super().__init__(breakdown_prompt=breakdown_prompt)

        self.breakdown_prompt = breakdown_prompt or '\n首先使用SWOT分析法(SWOT Analysis)来拆解和分析上述问题，输出markdown格式：'


class ValueChainPrinciple(Principle):
    """价值链分析（Michael Porter）。


    把企业活动拆为"主要活动 + 支持活动"，分析每个环节的价值贡献与成本结构。
    适合产业研究、企业内部价值流分析、竞争优势溯源。
    """

    def __init__(self, breakdown_prompt: str = None):
        super().__init__(breakdown_prompt=breakdown_prompt)

        self.breakdown_prompt = breakdown_prompt or '\n首先使用价值链分析(Value Chain Analysis)来拆解和分析上述问题，输出markdown格式：'
