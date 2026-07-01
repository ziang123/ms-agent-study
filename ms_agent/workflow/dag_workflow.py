# Copyright (c) Alibaba, Inc.
"""
DagWorkflow 是 Workflow 的"有向无环图"实现，支持多个 next 后继与多个父节点汇聚。
适用场景：
- collector → analyst1 / analyst2 / analyst3 → aggregator（一拆多 / 多合一）；
- DeepResearch 风格的"广度搜集 + 多视角分析 + 综合"流程。

核心算法：
- 用 Kahn 算法做拓扑排序，保证父节点先于子节点执行；
- parents 索引便于子节点收集多父输出。
"""
import os
from collections import defaultdict, deque
from typing import Any, Dict, List, Set

from ms_agent.agent.loader import AgentLoader
from ms_agent.utils import get_logger
from ms_agent.workflow.base import Workflow
from omegaconf import DictConfig

logger = get_logger()


class DagWorkflow(Workflow):
    """Workflow supporting multiple `next` tasks (DAG) with dynamic task execution.
    DAG 工作流的两阶段：
    1. build_workflow：解析 config 构造邻接表 + 入度表 + 拓扑序 + 父节点索引；
    2. run：按拓扑序执行每个节点，子节点的输入由所有父输出聚合而成。

    数据流向：
    config → graph(adjacency) + indegree → roots → Kahn 拓扑排序 → topo_order
        → run 阶段按 topo_order 顺序：每节点收集父输出 → AgentLoader.build → engine.run → outputs[task]
        → 最终返回所有终端节点（无后继）的结果字典。
    """

    WORKFLOW_NAME = 'DagWorkflow'

    def build_workflow(self):
        """构造 DAG 邻接表、入度、拓扑序、父节点索引。

        4 个数据结构同时构建：
        - graph：邻接表（父 → [子]）；
        - indegree：每个节点的入度（用于 Kahn 拓扑排序）；
        - roots：入度为 0 且有 next 字段的节点（执行起点）；
        - parents：父节点反查表（子 → [父]），run 阶段用于收集多父输出。

        Kahn 拓扑排序：
        - 入度为 0 的节点先入队；
        - 弹出一个节点 → 把其所有子节点入度 -1；
        - 子节点入度归 0 时入队 → 直到队列为空。
        """
        if not self.config:
            return

        # Build adjacency list graph and in-degree map
        self.graph: Dict[str, List[str]] = defaultdict(list)
        indegree: Dict[str, int] = defaultdict(int)
        tasks: Set[str] = set(self.config.keys())

        for task_name, task_config in self.config.items():
            if 'next' in task_config:
                next_tasks = task_config['next']
                if isinstance(next_tasks, str):
                    next_tasks = [next_tasks]
                for nxt in next_tasks:
                    self.graph[task_name].append(nxt)
                    indegree[nxt] += 1

        # 所有节点的并集：既包含有 next 的（在 graph keys），也包含被指向的（在 indegree keys）。
        self.nodes = set(list(self.graph.keys()) + list(indegree.keys()))

        # Find root tasks (indegree==0)
        # 起点：入度为 0 且自身有 next 字段的节点（避免把孤立节点也当起点）。
        self.roots = [
            t for t in tasks if 'next' in self.config[t] and indegree[t] == 0
        ]
        if not self.roots:
            raise ValueError('No root task found for DagWorkflow')

        # Precompute topological order (Kahn)
        # Kahn 算法标准实现：BFS 形态的拓扑排序。
        q = deque(self.roots)
        self.topo_order: List[str] = []
        while q:
            node = q.popleft()
            self.topo_order.append(node)
            for child in self.graph.get(node, []):
                indegree[child] -= 1
                if indegree[child] == 0:
                    q.append(child)

        # Build parent map for fast lookup
        # 反向索引：子节点 → 父节点列表，run 阶段 O(1) 查找。
        self.parents: Dict[str, List[str]] = defaultdict(list)
        for parent, children in self.graph.items():
            for child in children:
                self.parents[child].append(parent)

    async def run(self, inputs: Any, **kwargs):
        """Run tasks in topological order.

        Args:
            inputs: The initial input passed to root tasks (as the same object).

        Returns:
            Dict[str, Any]: mapping of terminal task name to its output.

        执行流程：
        1. 按 topo_order 顺序遍历节点，保证父先于子；
        2. 输入决策：
           - 根节点：直接用全局 inputs；
           - 非根节点：从 outputs 字典收集所有父节点结果；
             - 单父：直接传父输出；
             - 多父：传 List[父输出]，由子 Agent 自行处理多源融合。
        3. 节点结果存入 outputs，供后继使用。

        当前实现是顺序执行：
        虽然 DAG 理论上同层节点可并行，但出于 LLM API 限流与日志可读性考虑暂未并行；
        未来可改为按层 asyncio.gather 并行。
        """
        outputs: Dict[str, Any] = {}
        for task in self.topo_order:
            # Prepare input for task
            if task in self.roots:
                # 根节点：使用 workflow 的初始输入（用户最初的 prompt）。
                task_input = inputs
            else:
                # 非根：聚合所有父输出；多父时下游 Agent 拿到列表，自行决定融合方式。
                parent_outs = [outputs[p] for p in self.parents[task]]
                task_input = parent_outs if len(
                    parent_outs) > 1 else parent_outs[0]

            task_info: DictConfig = getattr(self.config, task)
            # DAG 节点的 agent_config 始终是路径字符串：相对 local_dir。
            agent_cfg_path = os.path.join(self.config.local_dir,
                                          task_info.agent_config)
            if not hasattr(task_info, 'agent'):
                task_info.agent = DictConfig({})
            init_args = getattr(task_info.agent, 'kwargs', {})
            # 注入 workflow 级参数：与 ChainWorkflow 保持一致的语义。
            init_args['trust_remote_code'] = self.trust_remote_code
            init_args['mcp_server_file'] = self.mcp_server_file
            init_args['task'] = task
            init_args['load_cache'] = self.load_cache
            init_args['config_dir_or_id'] = agent_cfg_path
            init_args['env'] = self.env
            if 'tag' not in init_args:
                init_args['tag'] = task
            engine = AgentLoader.build(**init_args)
            result = await engine.run(task_input)
            outputs[task] = result

        # Return results of terminal nodes (no outgoing edges)
        # 终端节点：无 next 后继的节点（不在 graph keys 中），返回它们的输出便于下游消费。
        terminals = [
            t for t in self.config.keys()
            if t not in self.graph and t in self.nodes
        ]
        return {t: outputs[t] for t in terminals}
