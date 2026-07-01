# Copyright (c) ModelScope Contributors. All rights reserved.
"""
InputCallback 是 Callback 的"人在回路"实现：
当 LLM 输出文本但没产生 tool_calls 时，弹出 stdin 等待用户继续追问。

设计意义：
默认 Agent 在 LLM 无 tool_calls 时会终止；接入 InputCallback 后，
Agent 变成"持续对话机器人"，与用户交替轮转直到用户输入空字符串退出。

适用场景：
- CLI 交互模式；
- 自动化任务中需要人工审批/补充信息时的中断点。
"""
from typing import List

from ms_agent.agent.runtime import Runtime
from ms_agent.callbacks import Callback
from ms_agent.llm.utils import Message
from ms_agent.utils import get_logger
from omegaconf import DictConfig

logger = get_logger()


class InputCallback(Callback):
    """Waiting for human inputs.


    继承 Callback，仅覆写 after_tool_call 钩子：
    - 命中条件：assistant 已回复且无后续 tool_calls；
    - 行为：阻塞 input() 等待用户输入；
    - 副作用：把用户输入作为 user 消息追加到 messages，让 LLMAgent 进入下一轮 step。

    通过覆写 runtime.should_stop 来"打开/关闭"循环：
    - 用户输入非空 → should_stop=False，循环继续；
    - 输入为空 → should_stop=True，循环终止。
    """

    def __init__(self, config: DictConfig):
        super().__init__(config)

    async def after_tool_call(self, runtime: Runtime, messages: List[Message]):
        """工具执行后的钩子：决定是否进入下一轮交互。

    
        早退条件：末条消息含 tool_calls，或角色是 tool/user。
        - tool_calls：LLM 还有工具要调用，让原有循环继续；
        - tool/user：当前不在"等待用户输入"状态，跳过。

        只有在 assistant 回复了纯文本（无 tool_calls）时才会触发用户输入逻辑，
        这正是默认 Agent 准备终止的瞬间——通过本回调把它"延寿"为持续对话。
        """
        if messages[-1].tool_calls or messages[-1].role in ('tool', 'user'):
            return

        # 阻塞循环直到用户输入非空内容；strip 防止空白被当作有效输入。
        while True:
            query = input('>>> ').strip()
            if query:
                break

        if not query:
            # 兜底分支：理论上 while 循环不会让空字符串通过，但保留以防 input() 被打断。
            runtime.should_stop = True
        else:
            # 用户输入有效内容 → 重置 should_stop 让主循环继续，并追加 user 消息。
            runtime.should_stop = False
            messages.append(Message(role='user', content=query))
