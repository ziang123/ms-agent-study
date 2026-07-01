# Copyright (c) ModelScope Contributors. All rights reserved.
"""
ChainWorkflow 是 Workflow 的"线性管道"实现：
节点 A → 节点 B → 节点 C，每个节点的输出作为下一节点的输入。

适用场景：
- 一条端到端流水线（数据采集 → 数据清洗 → 报告生成）；
- 不需要分支或并行的简单多 Agent 任务。

与 DagWorkflow 的差异：
- ChainWorkflow 通过 `next` 字段强制只能一个后继；
- DagWorkflow 允许多个后继，形成并行/汇聚结构。
"""
import os

from ms_agent.agent.loader import AgentLoader
from ms_agent.utils import get_logger
from ms_agent.workflow.base import Workflow
from omegaconf import DictConfig

logger = get_logger()


class ChainWorkflow(Workflow):
    """A workflow implementation that executes tasks in a sequential chain.


    线性工作流：
    - build_workflow：从 config 中找出"无人指向我"的节点作为起点（拓扑排序起点），
      然后顺着 next 指针构造扁平有序列表 workflow_chains；
    - run：按顺序实例化每个节点的 Agent 并执行，前一个的输出作为后一个的输入。
    """

    WORKFLOW_NAME = 'ChainWorkflow'

    def build_workflow(self):
        """从 config 构造线性执行序列。

        起点检测策略：
        1. 收集所有"被 next 指向"的节点 → has_next 集合；
        2. 不在 has_next 中的节点即为起点（无前驱）；
        3. 从起点开始顺指针构造序列。

        约束：
        ChainWorkflow 不允许 next 是多元素列表（强制单后继），
        否则应使用 DagWorkflow。
        """
        if not self.config:
            return

        has_next = set()
        start_task = None
        for task_name, task_config in self.config.items():
            if 'next' in task_config:
                next_tasks = task_config['next']
                if isinstance(next_tasks, str):
                    has_next.add(next_tasks)
                else:
                    # 强约束：ChainWorkflow 只支持单后继。
                    assert len(
                        next_tasks
                    ) == 1, 'ChainWorkflow only supports one next task'
                    has_next.update(next_tasks)

        # 拓扑起点：未被任何 next 指向 → 视为起点。
        for task_name in self.config.keys():
            if task_name not in has_next:
                start_task = task_name
                break

        if start_task is None:
            raise ValueError('No start task found')

        result = []
        current_task = start_task

        # 沿 next 指针扁平化，最终得到 workflow_chains: List[task_name]。
        while current_task:
            result.append(current_task)
            next_task = None
            task_config = self.config[current_task]
            if 'next' in task_config:
                next_tasks = task_config['next']
                if isinstance(next_tasks, str):
                    next_task = next_tasks
                else:
                    next_task = next_tasks[0]

            current_task = next_task
        self.workflow_chains = result

    async def run(self, inputs, **kwargs):
        """
        Execute the chain of tasks sequentially.

        For each task in the built workflow chain:
        - Determine the agent type and instantiate it.
        - Run the agent with the provided inputs.
        - Pass the result as input to the next agent.

        Args:
            inputs (Any): Initial input data for the first task in the chain.
            **kwargs: Additional keyword arguments passed to each agent's run method.

        Returns:
            Any: The final output after executing all tasks in the chain.

    
        执行循环关键点：
        1. step_inputs 存档：记录每步的 (inputs, config)，便于"回跳"语义（agent 通过 next_flow 决定下一步索引）；
        2. AgentLoader.build：在循环内每步动态构造 Agent，避免常驻持有；
        3. engine.next_flow(idx)：Agent 可返回非 +1 的索引（例如 0 表示重跑当前步、跳到更早步），
           实现"循环反馈" workflow，例如 review-revise-approve 模式；
        4. assert next_idx - idx <= 1：禁止"跳过"未执行节点，只能向后推进 1 步或回退。
        """
        agent_config = None
        idx = 0
        # step_inputs is used for when you want to do a loop
        # 缓存每步的输入与 config，便于回退到先前节点重新执行（loop / retry）。
        step_inputs = {}
        while True:
            task = self.workflow_chains[idx]
            task_info = getattr(self.config, task)
            config = getattr(task_info, 'agent_config', agent_config)
            if not hasattr(task_info, 'agent'):
                task_info.agent = DictConfig({})
            init_args = getattr(task_info.agent, 'kwargs', {})
            # 强制注入 workflow 级参数：trust_remote_code/mcp/load_cache 由 Workflow 统一管控。
            init_args.pop('trust_remote_code', None)
            init_args['trust_remote_code'] = self.trust_remote_code
            init_args['mcp_server_file'] = self.mcp_server_file
            init_args['task'] = task
            init_args['load_cache'] = self.load_cache
            if isinstance(config, str):
                # config 为字符串时按相对路径解析为子目录的 yaml 文件。
                init_args['config_dir_or_id'] = os.path.join(
                    self.config.local_dir, config)
            else:
                init_args['config'] = config
            init_args['env'] = self.env
            if 'tag' not in init_args:
                init_args['tag'] = task
            engine = AgentLoader.build(**init_args)
            step_inputs[idx] = (inputs, config)
            logger.info(f'Executing step: {task}')
            outputs = await engine.run(inputs)
            # next_flow：Agent 控制流转，可前进也可回跳，形成"反馈循环"。
            next_idx = engine.next_flow(idx)
            assert next_idx - idx <= 1
            if next_idx == idx + 1:
                inputs = outputs
                agent_config = engine.config
            else:
                # 回跳：使用缓存中对应步的 inputs/config，确保上下文一致。
                inputs, agent_config = step_inputs[next_idx]
            idx = next_idx
            if idx >= len(self.workflow_chains):
                break
        return inputs
