# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块实现 SplitTask 工具——让父 LLMAgent 把复杂任务拆成多个子任务并启动子 agent 执行。

为什么独立成模块：
- 复杂任务（如"生成完整网站"）难以用单个 LLMAgent 一次完成；
- 拆成多个子任务（每个子任务负责一个文件 / 一个模块），并行或串行调度；
- 支持 parallel 和 sequential 两种执行模式，按场景选择。

架构意义：
- 在 ms-agent 工具栈中是"任务编排"的核心；
- 与 agent_delegate（capabilities 层）互补：split_task 偏"代码生成的多文件并行"，agent_delegate 偏"通用任务委派"；
- 通过 ThreadPoolExecutor 实现真正的并行（每个 agent 独立 event loop）。
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed

from ms_agent.llm.utils import Tool
from ms_agent.tools.base import ToolBase
from ms_agent.utils.utils import escape_yaml_string
from omegaconf import DictConfig


class SplitTask(ToolBase):
    """A tool special for task splitting

    中文学习注释：
    SplitTask 让 LLM 主动调用"拆分任务"，每个子任务由独立 LLMAgent 处理。

    典型使用场景：
    - 多文件代码生成：拆成"每个文件一个子任务"；
    - 多步骤分析：拆成"按主题划分的子分析"；
    - 资料汇总：拆成"按章节并行写"。

    字段含义：
    - tag_prefix：子 agent 的 tag 前缀（默认 'worker-'），便于日志区分；
    - round：当前是第几轮 split（递归 split 计数）。
    """

    def __init__(self, config: DictConfig, **kwargs):
        super().__init__(config)
        # 中文学习注释：tag_prefix 配置兼容两种来源：config 或 kwargs
        if hasattr(config, 'tools') and hasattr(config.tools, 'split_task'):
            self.tag_prefix = getattr(config.tools.split_task, 'tag_prefix',
                                      'worker-')
        else:
            self.tag_prefix = kwargs.get('tag_prefix', 'worker-')
        self.round = 0

    async def connect(self):
        """无外部连接需要建立。"""
        pass

    async def cleanup(self):
        """无资源清理。"""
        pass

    async def _get_tools_inner(self):
        """暴露给 LLM 的 split_to_sub_task 工具 schema。

        中文学习注释：
        参数 schema 设计：
        - tasks 是数组，每个元素是 {system, query} 的 dict；
        - system 字段：子 agent 的角色定义；
        - query 字段：子 agent 要解决的问题。

        description 中给了示例（"网站生成"），帮助 LLM 理解何时该用此工具。
        """
        return {
            'split_task': [
                Tool(
                    tool_name='split_to_sub_task',
                    server_name='split_task',
                    description=
                    'Split complex task into sub tasks and start them, for example, '
                    'split a website generation task into sub tasks, '
                    'you plan the framework, include code files and classes and functions, and give the detail '
                    'information to the system and query field of the subtask, then '
                    'let each subtask to write a single file',
                    parameters={
                        'type': 'object',
                        'properties': {
                            'tasks': {
                                'type':
                                'array',
                                'description':
                                'MANDATORY: Each element is a dict, which must contains two fields: '
                                '`system`(str) and `query`(str) to start one sub task.'
                            }
                        },
                        'required': ['tasks'],
                        'additionalProperties': False
                    })
            ]
        }

    async def call_tool(self, server_name: str, *, tool_name: str,
                        tool_args: dict):
        """
        1. LLMAgent will be used to start subtask
        2. config will be inherited from the parent task
        3. Supports both parallel and sequential execution modes

        中文学习注释：
        子任务执行流程：
        1. 每个 task 创建一个 LLMAgent（继承父 config，覆盖 system prompt）；
        2. 按 execution_mode 选并行/串行；
        3. 收集结果（每条截断到 2048 字符）；
        4. 拼成 'SplitTask0:result0\\nSplitTask1:result1\\n...' 给 LLM。

        关键设计：
        - 用 ThreadPoolExecutor + 各自 event loop 跑并行：避免 asyncio.gather 嵌套问题；
        - tag 用 r{round}-{prefix}{i} 命名：让日志能追踪每个子任务；
        - 截断 2048 字符：避免子任务结果过长撑爆父 agent context。
        """
        from ms_agent.agent import LLMAgent

        tasks = tool_args.get('tasks')
        execution_mode = tool_args.get(
            'execution_mode', 'sequential')  # 'parallel' or 'sequential'

        def run_agent_sync(i, task):
            """Synchronous wrapper for agent execution

            中文学习注释：
            把异步 agent.run 包装为同步：每个子任务在自己的 event loop 中跑。
            这样 ThreadPoolExecutor 才能真正并行（多个 event loop 互不阻塞）。
            """
            system = task['system']
            query = task['query']
            config = DictConfig(self.config)
            if not hasattr(config, 'prompt'):
                config.prompt = DictConfig({})
            # 中文学习注释：escape_yaml_string 防止 system prompt 中的特殊字符破坏 yaml 配置
            config.prompt.system = escape_yaml_string(system)
            trust_remote_code = getattr(config, 'trust_remote_code', False)
            agent = LLMAgent(
                config=config,
                trust_remote_code=trust_remote_code,
                tag=f'{config.tag}-r{self.round}-{self.tag_prefix}{i}',
                load_cache=getattr(config, 'load_cache', False))

            # Run async agent.run() in sync context
            # 中文学习注释：每个子任务独立 event loop，避免与父 loop 冲突
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                return loop.run_until_complete(agent.run(query))
            finally:
                loop.close()

        result = []
        if execution_mode == 'parallel':
            # Use ThreadPoolExecutor for parallel execution
            # 中文学习注释：并行模式：所有子任务同时跑，按完成顺序收集结果
            with ThreadPoolExecutor() as executor:
                futures = {
                    executor.submit(run_agent_sync, i, task): i
                    for i, task in enumerate(tasks)
                }

                # Collect results as they complete
                for future in as_completed(futures):
                    i = futures[future]
                    try:
                        r = future.result()
                        result.append((i, r))
                    except Exception as e:
                        # 单个子任务失败不影响其他：记录错误信息继续
                        result.append(
                            (i, f'Subtask{i} failed with error: {e}'))

                # Sort by task index to maintain order
                # 中文学习注释：按原始 index 排序，让结果顺序与输入对齐
                result.sort(key=lambda x: x[0])
                result = [r[1] for r in result]
        else:  # sequential
            # 串行模式：一个接一个跑，前面失败不影响后面
            for i, task in enumerate(tasks):
                try:
                    r = run_agent_sync(i, task)
                    result.append(r)
                except Exception as e:
                    result.append(f'Subtask{i} failed with error: {e}')

        # 中文学习注释：结果统一处理 - 提取 content 并截断
        res = []
        for messages in result:
            if isinstance(messages, list):
                content = messages[-1].content
                if len(content) > 2048:
                    # 截断 2048 字符避免单个子任务结果过长爆父 agent context
                    content = content[:2048]
            else:
                content = str(messages)
            res.append(content)

        self.round += 1

        # 拼成 'SplitTask0:result\\nSplitTask1:result\\n...' 格式
        # 中文学习注释：固定前缀让父 agent 容易解析每个子任务的结果
        formatted_result = ''
        for i in range(len(res)):
            formatted_result += f'SplitTask{i}:{res[i]}\n'

        return formatted_result
