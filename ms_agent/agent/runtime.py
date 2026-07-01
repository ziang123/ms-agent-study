# Copyright (c) ModelScope Contributors. All rights reserved.
"""
本模块仅定义一个轻量 dataclass `Runtime`，承载 Agent 在单次会话内的"运行时状态"。

为什么独立成模块：
- 把"会话状态"与"配置"解耦：config 是声明式的、跨会话稳定；runtime 是命令式的、随轮次变化；
- 便于 save_history / read_history 把状态序列化到磁盘，崩溃续跑；
- 多 Agent 协作时，每个 Agent 持有独立 Runtime，避免互相污染。
"""
from dataclasses import dataclass
from typing import Optional

from ms_agent.llm import LLM


@dataclass
class Runtime:
    """Agent 运行时状态。
    四个字段含义：
    - should_stop：主循环终止标志；after_tool_call 检测到 assistant 无 tool_calls 时置 True；
    - llm：当前 Agent 持有的 LLM 实例引用，便于回调钩子直接访问；
    - tag：Agent 名称，DagWorkflow 多 Agent 调度时作为节点 id；
    - round：当前对话轮次，max_chat_round 兜底以防无限循环。

    持久化策略：
    to_dict / from_dict 仅保留 should_stop/tag/round，llm 不入库（LLM 由 prepare_llm 重建）。
    """

    should_stop: bool = False

    llm: LLM = None

    tag: Optional[str] = None

    round: int = 0

    def to_dict(self):
        """序列化为可 JSON 化的 dict，存入 history。

        故意排除 llm 字段：LLM 实例不可序列化，且会随配置在新进程中重新构造，
        每次 read_history 后 prepare_llm 会重新填充 self.llm。
        """
        return {
            'should_stop': self.should_stop,
            'tag': self.tag,
            'round': self.round,
        }

    def from_dict(self, data: dict):
        """反序列化：把磁盘读出的 dict 写回当前 Runtime 实例。

        实例化方法（非 classmethod）：保持 llm 字段不被覆盖，避免外部已注入的 LLM 实例丢失。
        """
        self.should_stop = data['should_stop']
        self.tag = data['tag']
        self.round = data['round']
