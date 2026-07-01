# Copyright (c) ModelScope Contributors. All rights reserved.
"""
Callback 是 ms-agent 的"生命周期钩子"机制，让用户在不修改 LLMAgent 源码的前提下，
向 Agent 执行流的关键节点插入业务逻辑。

5 个钩子点（按时间顺序）：
    on_task_begin → on_generate_response → on_tool_call → after_tool_call → on_task_end
                ↑                ↑              ↑              ↑              ↑
            run_loop 起点     LLM 调用前      LLM 响应后      工具执行后      run_loop 结束

典型用例：
- input_callback：on_task_begin 时弹出 input() 让用户填补缺失参数；
- 埋点：on_generate_response/after_tool_call 写日志/发指标；
- 自动审批：after_tool_call 检测危险操作 → 设置 runtime.should_stop=True 终止；
- 状态同步：on_task_end 把对话结果写入业务 DB。

钩子签名统一为 async def (runtime, messages)，messages 可被原地修改。
"""
from typing import List

from ms_agent.agent.runtime import Runtime
from ms_agent.llm.utils import Message
from omegaconf import DictConfig


class Callback:
    """Callback 抽象基类。

    所有钩子默认为空实现（pass），子类按需覆写。
    这种"全空默认 + 按需覆写"的模式让用户只关心自己感兴趣的节点，
    无需为每个生命周期事件都写代码。
    """

    def __init__(self, config: DictConfig):
        self.config = config

    async def on_task_begin(self, runtime: Runtime,
                            messages: List[Message]) -> None:
        """Called when a task begins.

        Args:
            runtime: The runtime.
            messages: The messages, you can modify it in-place.

        Returns:
            None.

        触发时机：run_loop 完成 prepare_* 装配后、首次 step 前。
        典型用法：
        - 注入额外的 system 指令；
        - 校验输入参数完整性；
        - 启动外部服务/连接。
        """
        pass

    async def on_generate_response(self, runtime: Runtime,
                                   messages: List[Message]):
        """Called before LLM generates response.

        Args:
            runtime: The runtime.
            messages: The messages, you can modify it in-place.

        Returns:
            None.

        触发时机：每个 step 内部，condense_memory 之后、LLM.generate 之前。
        典型用法：
        - 动态修改 messages（如压缩、过滤、增强 context）；
        - 注入运行时状态（如当前时间、用户身份）；
        - 限流：检查配额并在超限时设 runtime.should_stop=True。
        """
        pass

    async def on_tool_call(self, runtime: Runtime, messages: List[Message]):
        """Called after LLM generates response.

        Args:
            runtime: The runtime.
            messages: The messages, you can modify it in-place.

        Returns:
            None.

    
        触发时机：LLM 响应已生成、parallel_tool_call 之前。
        典型用法：
        - 拦截危险工具调用（如未授权的删除）；
        - 重写 tool_calls.arguments 以纠正模型错误；
        - 记录每次工具调用决策的审计日志。
        """
        pass

    async def after_tool_call(self, runtime: Runtime, messages: List[Message]):
        """Called after calling tools.

        Args:
            runtime: The runtime.
            messages: The messages, you can modify it in-place.

        Returns:
            None.

        触发时机：parallel_tool_call 完成、step 即将结束。
        典型用法：
        - 后处理工具结果（截断超长输出、格式化数据）；
        - 终止条件判断（默认实现：assistant 无 tool_calls → should_stop=True）；
        - 记录工具执行成败统计。
        """
        pass

    async def on_task_end(self, runtime: Runtime, messages: List[Message]):
        """Called when a task finishes.

        Args:
            runtime: The runtime.
            messages: The messages, you can modify it in-place.

        Returns:
            None.

        触发时机：run_loop 主循环结束、cleanup_tools 之前。
        典型用法：
        - 把最终消息写入业务 DB；
        - 通知下游系统任务完成；
        - 上报 token 使用量到计费系统。
        """
        pass
