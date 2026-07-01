"""
本模块实现 Diversity 记忆策略：在 LLM 处理查询前，通过"三轮关联词扩展"丰富上下文。

为什么独立成模块：
- 用户给出的需求往往简短，LLM 直接处理容易"思考不全面"；
- 通过 LLM 自我激发（关联词链式扩展）模拟"头脑风暴"，让最终建议更全面；
- 这是一种"前置增强"型记忆——不存历史信息，而是动态生成额外上下文。

架构意义：
- 在 ms-agent 记忆体系中位于：Memory（基类）→ Diversity（本模块实现）；
- 与"对话历史型"记忆并列，提供"内容扩展型"记忆策略；
- run() 把扩展出的建议追加到 system/user prompt，让后续 LLM 调用受益。

核心算法（三轮 prompt）：
1. div_system1：从原始 query 生成初始关键词（如"安全"、"独立模块"、"美观"）；
2. div_system2：基于一轮关键词生成相关词（如从"网站安全"扩展到"密码加密"等）；
3. div_system3：综合所有关键词给出对原始需求的具体建议。

每轮用 num_split 个并行子任务（temperature=1.0 提高多样性），结果合并后进入下一轮。
"""
import re
from copy import deepcopy
from typing import List

from ms_agent.utils import get_logger
from omegaconf import DictConfig

from ..llm import LLM, Message
from ..tools import SplitTask
from .base import Memory

logger = get_logger()


class Diversity(Memory):
    """
    Diversity 记忆类。

    设计要点：
    1. 三个 div_system_N prompt：每轮职责不同，prompt 工程的层次化范例；
    2. memory_called 标志：保证三轮扩展只跑一次（避免反复触发增加成本）；
    3. temperature=1.0：高随机性，扩展词更发散，符合"头脑风暴"语义；
    4. SplitTask + sequential 模式：让多个子任务在同一 LLM 上下文里串行，便于汇总结果。

    为什么不存对话历史：
    Diversity 只关注"如何丰富当前查询"，不需要长期记忆。
    """

    div_system1 = """You are an inspiration bot. You will be given an original requirement, and you need to provide keywords that you associate with it. The keywords must meet the following conditions:

1. The keywords you provide should be terms, such as "security", "independent module", "aesthetics", "style", "examples", etc.
2. The keywords you provide should have varying degrees of relevance to the original requirement, ranging from 100% relevant to 1% relevant
3. Keywords should cover all aspects, including technical, non-technical, design, scalability, scenarios, and more
4. You need to carefully consider both the task itself and the topic, as this is very helpful for completing tasks.
    For example:
    * Make a video of LLM: consider both how to make video and the LLM
    * Make a website of cloth, consider both the solution of making a website and cloth
5. You need to provide a total of 10 keywords, separated by commas and wrapped in <result></result> tags
6. Your keywords must be in the same language as the original requirement

Here is the original query:
""" # noqa

    div_system2 = """You are an inspiration bot. You will be given a series of keywords, and you need to provide related words that you associate with based on these keywords. The words must meet the following conditions:

1. For example, if given "website security", you can associate it with "password encryption", "horizontal vulnerabilities", "vertical vulnerabilities", "injection attacks", etc. "Attractiveness" can be associated with "humor", "memes", "accessibility", "examples", etc. "Explanation" can be associated with "audience", "origin", "principles", etc.
2. The words you provide should have varying degrees of relevance to the input keywords, ranging from 100% relevant to 1% relevant
3. You need to provide a total of 20 words (i.e., if the input is 25, you provide 20 words), separated by commas and wrapped in <result></result> tags
4. Your keywords must be in the same language as the input keywords

Here are the keywords:
""" # noqa

    div_system3 = """You are an inspiration bot. You will be given a series of keywords and an original requirement. You need to carefully analyze the relationship between the original requirement and the keywords, and provide your suggestions for completing the original requirement based on the keywords:

1. Some keywords may not be very helpful to the original requirement, or may belong to over-design or distractors - you need to ignore these words
2. You need to think deeply about the useful keywords to provide your suggestions
3. There is another architect to design the solution, your responsibility is to give extra points of the solution related to the keywords, so no need and do not give the design.
4. You need to carefully consider both the task itself and the topic, as this is very helpful for completing tasks.
    For example:
    * Make a video of LLM: consider both how to make video and the LLM
    * Make a website of cloth, consider both the solution of making a website and cloth
5. Your description of the original requirement will be added as prompts and suggestions to the subsequent development of the original requirement
6. Your description must be in the same language as the original requirement
7. Wrap your final suggestions with only one <result></result> wrapper

Here are the original query and the keywords:
""" # noqa

    def __init__(self, config):
        """
        构造期建立 LLM + SplitTask 两个核心组件。

        关键技巧：
        1. deepcopy 配置后修改：避免污染原始 config（防止影响主流程）；
        2. delattr memory/tools：让 LLM 实例不递归再走 memory（防无限循环）、不带工具（避免误调用）；
        3. temperature=1.0 强制覆盖：保证扩展轮次的高多样性；
        4. tag_prefix='diversity-'：让 SplitTask 输出能用 tag 区分，便于日志/调试。
        """
        super().__init__(config)
        self.llm = None
        self.split_task = None
        self.num_split = 5
        self.memory_called = False
        _config = deepcopy(config)
        _config.save_history = False  # 不保存扩展轮次的历史：防止污染主对话。
        delattr(_config, 'memory')  # 防止再触发 memory（无限递归）。
        delattr(_config, 'tools')  # 扩展轮次不需要工具（纯生成任务）。
        _config.generation_config.temperature = 1.0  # 高 temperature：扩展词要发散。
        self.llm = LLM.from_config(_config)
        self.split_task = SplitTask(_config, tag_prefix='diversity-')
        self.num_split = getattr(config, 'num_split', self.num_split)

    async def run(self, messages: List[Message]):
        """
        三轮关键词扩展的核心入口。

        关键步骤：
        1. 提取原始 query 与 system；
        2. 第一轮：num_split 个子任务并行从 query 生成关键词；
        3. 用正则提取 <result>...</result> 内容并去重；
        4. 第二轮：基于第一轮关键词扩展更多相关词；
        5. 第三轮：综合所有关键词与原始 query，让 LLM 给出具体建议；
        6. 把建议追加到 system（如果 system 与 query 不同）或 query（如果相同）。

        memory_called 守门：保证只执行一次，避免反复触发。
        """
        if self.memory_called:
            return messages
        query = None
        system = None
        for message in messages:
            if message.role == 'system':
                system = message.content
            if message.role == 'user':
                query = message.content
                if system is None:
                    system = query  # 没有 system 时把 query 当 system，下面用 system != query 判断是否需要追加。
                break

        assert query is not None
        # 第一轮：用 num_split 个并行任务从 query 生成关键词
        arguments = []
        for n in range(self.num_split):
            inputs = {
                'system': self.div_system1,
                'query': query,
            }
            arguments.append(inputs)

        arguments = {
            'tasks': arguments,
            'execution_mode': 'sequential',  # 顺序执行：让 LLM 看到前面任务的输出，避免重复关键词。
        }

        results = await self.split_task.call_tool(
            '', tool_name='', tool_args=arguments)
        pattern = r'<result>(.*?)</result>'
        all_keywords = []
        # 提取并去重所有关键词
        for keywords in re.findall(pattern, results, re.DOTALL):
            all_keywords.extend([
                keyword.strip() for keyword in keywords.split(',')
                if keyword.strip()
            ])

        # 第二轮：基于第一轮关键词扩展更多相关词
        arguments = []
        _query = ','.join(set(all_keywords))  # set 去重：避免相同关键词重复传给下轮。
        logger.info(f'Diversity first round keywords: {_query}')
        for n in range(self.num_split):
            inputs = {
                'system': self.div_system2,
                'query': _query,
            }
            arguments.append(inputs)

        arguments = {
            'tasks': arguments,
            'execution_mode': 'sequential',
        }

        results = await self.split_task.call_tool(
            '', tool_name='', tool_args=arguments)
        pattern = r'<result>(.*?)</result>'
        all_keywords = []
        for keywords in re.findall(pattern, results, re.DOTALL):
            all_keywords.extend([
                keyword.strip() for keyword in keywords.split(',')
                if keyword.strip()
            ])

        # 第三轮：综合关键词给出建议（不再 split，直接调用 LLM）
        _query = ','.join(set(all_keywords))
        logger.info(f'Diversity second round keywords: {_query}')
        _query = (f'Original query: {query}\n'
                  f'Keywords generated by LLMs: {all_keywords}')
        _messages = [
            Message(role='system', content=self.div_system3),
            Message(role='user', content=_query),
        ]
        response_message = self.llm.generate(_messages)
        pattern = r'<result>(.*?)</result>'
        suggestions = []
        for prompt in re.findall(pattern, response_message.content, re.DOTALL):
            suggestions.append(prompt)

        suggestions = '\n'.join(suggestions)
        logger.info(f'Diversity third round suggestions: {suggestions}')

        suggestions = (
            '\nNow Additional suggestions and findings are given to you, '
            'you need to consider these suggestions and carefully process the query:\n'
            f'{suggestions}')
        # 
        # 如果原本有 system，建议追加到 system（保持 user query 干净）；
        # 否则追加到 user query（因为 system 是从 query 复制的，追加到 query 即可）。
        if system != query:
            system = system + suggestions
            messages[0].content = system
        else:
            query = query + suggestions
            messages[1].content = query
        self.memory_called = True  # 标记已执行，防止重复触发。
        return messages
