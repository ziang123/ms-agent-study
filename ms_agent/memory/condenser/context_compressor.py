# Copyright (c) ModelScope Contributors. All rights reserved.

from typing import List, Optional

import json
from ms_agent.llm import LLM, Message
from ms_agent.memory import Memory
from ms_agent.utils.logger import logger

# Default summary prompt template (from opencode)
# 默认会话摘要 prompt：要求模型聚焦目标、限制约束、关键发现、进度、文件，便于后续 Agent 接力。
SUMMARY_PROMPT = """Summarize this conversation to help continue the work.

Focus on:
- Goal: What is the user trying to accomplish?
- Instructions: Important user requirements or constraints
- Discoveries: Notable findings during the conversation
- Accomplished: What's done, in progress, and remaining
- Relevant files: Files read, edited, or created

Keep it concise but comprehensive enough for another agent to continue."""


class ContextCompressor(Memory):
    """Context Compressor - Inspired by opencode's context compaction mechanism.

    Core concepts:
    1. Token overflow detection - Monitor token usage against context limits
    2. Tool output pruning - Compress old tool call outputs to save context
    3. Summary compaction - Use LLM to generate conversation summary

    Reference: opencode/packages/opencode/src/session/compaction.ts

    ContextCompressor 是 ms-agent 的"短期记忆压缩"组件，与 DefaultMemory 的"长期记忆"形成互补：
    - DefaultMemory 把历史抽取为可检索的事实，关注"跨会话复用"；
    - ContextCompressor 关注"单次会话内 token 不溢出"，是 Agent 长任务能稳定推进的关键。

    两级降级策略（借鉴 opencode）：
    第一级（无损）：prune_tool_outputs，把陈旧的 tool 输出替换为占位字符串；
    第二级（有损）：summarize，用 LLM 生成会话摘要并把历史替换成单条总结消息。
    """

    def __init__(self, config):
        super().__init__(config)
        # 优先读取 context_compressor 局部配置；缺省时退化到全局 memory 配置，便于灵活复用同一份参数。
        mem_config = getattr(config.memory, 'context_compressor', None)
        if mem_config is None:
            mem_config = config.memory

        # Token thresholds (inspired by opencode's PRUNE constants)
        # 各阈值含义：
        # - context_limit：模型上下文上限（与所选模型一致）；
        # - prune_protect：保护最近 N tokens 的 tool 输出不被压缩；
        # - prune_minimum：触发压缩的最小阈值（当前实现用作配置位，主要逻辑通过 reserved_buffer 控制）；
        # - reserved_buffer：为生成留出的 token 预算，避免恰好打满上限导致截断。
        self.context_limit = getattr(mem_config, 'context_limit', 128000)
        self.prune_protect = getattr(mem_config, 'prune_protect', 40000)
        self.prune_minimum = getattr(mem_config, 'prune_minimum', 20000)
        self.reserved_buffer = getattr(mem_config, 'reserved_buffer', 20000)

        # Summary prompt
        # 允许覆盖默认 prompt：业务方可定制摘要风格，例如要求列出代码改动或决策点。
        self.summary_prompt = getattr(mem_config, 'summary_prompt',
                                      SUMMARY_PROMPT)

        # LLM for summarization
        # 仅当 enable_summary=True 时初始化 LLM；初始化失败也仅警告，避免阻塞 Agent 启动。
        self.llm: Optional[LLM] = None
        if getattr(mem_config, 'enable_summary', True):
            try:
                self.llm = LLM.from_config(config)
            except Exception as e:
                logger.warning(f'Failed to init LLM for summary: {e}')

    def estimate_tokens(self, text: str) -> int:
        """Estimate token count from text.
        Simple heuristic: ~4 chars per token for mixed content.


        启发式估算：4 个字符约等于 1 个 token。
        虽然不如真正分词器精确，但完全本地、零依赖、无网络；
        在压缩判断这种"估算够用即可"的场景下是 ROI 最高的方案。
        """
        if not text:
            return 0
        return len(text) // 4

    def _estimate_message_tokens_from_content(self, msg: Message) -> int:
        """Heuristic token count from message body (no API usage fields).


        统计单条消息的 token：拆成 content / tool_calls / reasoning_content 三部分分别估算。
        - content 可能是字符串或多模态结构，非字符串时序列化为 JSON 再计数；
        - tool_calls 同样转 JSON；
        - reasoning_content 是模型思维链文本，需要单独纳入。
        """
        total = 0
        if msg.content:
            content = msg.content if isinstance(
                msg.content, str) else json.dumps(
                    msg.content, ensure_ascii=False)
            total += self.estimate_tokens(content)
        if msg.tool_calls:
            total += self.estimate_tokens(json.dumps(msg.tool_calls))
        if msg.reasoning_content:
            total += self.estimate_tokens(msg.reasoning_content)
        return total

    def estimate_message_tokens(self, msg: Message) -> int:
        """Tokens for one message: prefer ``Message`` usage, else content heuristic.


        优先使用 LLM API 返回的真实 usage 字段（prompt_tokens + completion_tokens），
        缺失时回退到内容启发式估算。这样能尽可能贴近真实 token 数。
        """
        pt = int(getattr(msg, 'prompt_tokens', 0) or 0)
        ct = int(getattr(msg, 'completion_tokens', 0) or 0)
        if pt or ct:
            return pt + ct
        return self._estimate_message_tokens_from_content(msg)

    def estimate_total_tokens(self, messages: List[Message]) -> int:
        """Total tokens for the conversation.


        优化点：从最后一条 assistant 消息向前找带 usage 的消息作为基准，
        然后只对其后的消息做内容估算并相加。
        这样能避免把每条消息都估算一遍，与真实 API usage 误差更小。
        """
        last_usage_idx = -1
        for i in range(len(messages) - 1, -1, -1):
            m = messages[i]
            if m.role != 'assistant':
                continue
            pt = int(getattr(m, 'prompt_tokens', 0) or 0)
            ct = int(getattr(m, 'completion_tokens', 0) or 0)
            if pt or ct:
                last_usage_idx = i
                break
        if last_usage_idx >= 0:
            m = messages[last_usage_idx]
            base = int(getattr(m, 'prompt_tokens', 0) or 0) + int(
                getattr(m, 'completion_tokens', 0) or 0)
            tail = sum(
                self._estimate_message_tokens_from_content(x)
                for x in messages[last_usage_idx + 1:])
            return base + tail
        # 完全没有 usage 字段时退化为对所有消息做内容估算。
        return sum(self.estimate_message_tokens(m) for m in messages)

    def is_overflow(self, messages: List[Message]) -> bool:
        """Check if messages exceed context limit.


        判断公式：total_tokens >= context_limit - reserved_buffer。
        减去 reserved_buffer 是为了给本轮模型生成留出余量，避免被截断。
        """
        total = self.estimate_total_tokens(messages)
        usable = self.context_limit - self.reserved_buffer
        return total >= usable

    def prune_tool_outputs(self, messages: List[Message]) -> List[Message]:
        """Prune old tool outputs to reduce context size.

        Strategy (from opencode):
        - Scan backwards through messages
        - Protect the most recent tool outputs (prune_protect tokens)
        - Truncate older tool outputs


        无损压缩第一级：从后往前扫描 tool 消息，累计 token 直到突破 prune_protect。
        - 突破前的 tool 输出全部保留（最近、最相关）；
        - 突破后的 tool 输出整段替换为占位符。

        为什么只 prune tool？
        - tool 输出通常是 token 大头（网页全文、代码片段、文件内容）；
        - 对历史对话的语义影响远小于 user/assistant 消息；
        - 替换为占位符不会破坏对话连贯性，模型能识别"曾经做过工具调用"。
        """
        total_tool_tokens = 0
        pruned_count = 0

        for idx in range(len(messages) - 1, -1, -1):
            msg = messages[idx]
            if msg.role != 'tool' or not msg.content:
                continue
            content_str = msg.content if isinstance(
                msg.content, str) else json.dumps(
                    msg.content, ensure_ascii=False)
            tokens = self.estimate_tokens(content_str)
            total_tool_tokens += tokens

            if total_tool_tokens > self.prune_protect:
                # 累计已超过保护阈值：当前及更早的 tool 输出都被替换为占位字符串。
                msg.content = '[Output truncated to save context]'
                pruned_count += 1

        if pruned_count > 0:
            logger.info(f'Pruned {pruned_count} tool outputs')

        return messages

    def summarize(self, messages: List[Message]) -> Optional[str]:
        """Generate conversation summary using LLM.


        有损压缩第二级：用 LLM 生成会话摘要文本。
        实现要点：
        - 拼接所有非空消息（每条最多 2000 字）作为输入；
        - 提交 SUMMARY_PROMPT + 拼接文本，请求生成摘要；
        - LLM 失败时返回 None，让上层走降级路径（仅 prune）。
        """
        if not self.llm:
            return None

        conv_parts = []
        for msg in messages:
            role = msg.role.upper()
            content = msg.content if isinstance(msg.content, str) else str(
                msg.content)
            if content:
                # 单条消息截断到 2000 字符：避免 prompt 过长再次溢出，同时保留主要语义。
                conv_parts.append(f'{role}: {content[:2000]}')

        conversation = '\n'.join(conv_parts)
        query = f'{self.summary_prompt}\n\n---\n{conversation}'

        try:
            response = self.llm.generate([Message(role='user', content=query)],
                                         stream=False)
            return response.content
        except Exception as e:
            logger.error(f'Summary generation failed: {e}')
            return None

    def compress(self, messages: List[Message]) -> List[Message]:
        """Compress messages when context overflows.

        Steps:
        1. Try pruning tool outputs first
        2. If still overflow, generate summary and replace history

        三步降级：
        1. 未溢出：直接返回，零成本；
        2. 溢出但 prune 后即可装下：返回 pruned，无损；
        3. 仍溢出：用 LLM 生成摘要 + 保留 system + 保留最后一条 user，组成最小可继续的消息列表。

        为什么保留最后一条 user？
        - 摘要可能丢失"用户当前正在问的问题"；
        - 保留最后一条 user 让模型仍能针对当前问题作答。
        """
        if not self.is_overflow(messages):
            return messages

        logger.info('Context overflow detected, starting compression')

        # Step 1: Prune tool outputs
        # 先做无损 prune；多数情况下足以让 token 回到安全区。
        pruned = self.prune_tool_outputs(messages)
        if not self.is_overflow(pruned):
            return pruned

        # Step 2: Generate summary
        # prune 不够时降级为有损摘要；摘要失败时退回 pruned，避免完全丢失上下文。
        summary = self.summarize(messages)
        if not summary:
            logger.warning('Summary failed, returning pruned messages')
            return pruned

        # Keep system prompt and replace history with summary
        # 重建消息序列：system → summary → 当前 user 问题。
        result = []
        for msg in messages:
            if msg.role == 'system':
                result.append(msg)
                break

        result.append(
            Message(
                role='user',
                content=f'[Conversation Summary]\n{summary}\n\n'
                'Please continue based on this summary.'))

        # Keep the most recent user message if different
        # 保留最后一条 user：避免摘要把"当前任务问题"也吃掉，导致模型回答跑题。
        if messages and messages[-1].role == 'user':
            last_user = messages[-1]
            if last_user.content and last_user.content != result[-1].content:
                result.append(last_user)

        logger.info(
            f'Compressed {len(messages)} messages to {len(result)} messages')
        return result

    async def run(self, messages: List[Message]) -> List[Message]:
        """Main entry point for context compression.


        Memory 协议入口：被 LLMAgent.condense_memory 调用。
        通过 async 接口与其他 Memory 子类形成统一调度，但当前实现并不需要 await。
        """
        return self.compress(messages)
