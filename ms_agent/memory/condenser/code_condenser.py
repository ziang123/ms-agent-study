"""
本模块实现"代码缩略"型记忆策略：把 LLM 写的代码文件压缩为结构化索引（JSON）。

为什么独立成模块：
- LLM 在多轮对话中如果不停"重写大文件"，对话历史会爆炸式增长（一个 1000 行文件占用几千 token）；
- 用 LLM 把代码文件压缩为"结构索引 JSON"（保留类名、方法签名、imports 等关键信息）；
- 索引足以让后续 LLM 调用知道文件提供哪些 API，但 token 消耗可能减少 10-100 倍。

架构意义：
- 在 ms-agent 记忆体系中位于：Memory（基类）→ CodeCondenser（本模块）；
- 与 Diversity（前置增强）互补：CodeCondenser 是"后置压缩"型，处理已生成的代码；
- 与 RefineCondenser 等其他 condenser 并列，分别针对不同类型内容（代码/对话/文档）。

工作流程：
1. 检测消息中的代码（write_file 工具调用 或 ```代码块```）；
2. 用 LLM 把代码转为结构索引 JSON（system prompt 详细规定字段）；
3. 用文件锁缓存索引到 index_dir，避免重复生成；
4. 把消息中的代码内容替换为索引 + 提示语，节省 token。
"""
import os
from typing import List

import json
from ms_agent.llm import LLM, Message
from ms_agent.memory import Memory
from ms_agent.utils import get_logger
from ms_agent.utils.constants import (DEFAULT_INDEX_DIR, DEFAULT_LOCK_DIR,
                                      DEFAULT_OUTPUT_WRAPPER)
from ms_agent.utils.utils import extract_code_blocks, file_lock

logger = get_logger()


class CodeCondenser(Memory):
    """
    代码缩略 Memory 类。

    设计要点：
    1. 长 system prompt：详细规定"什么信息要保留 / 什么要省略"，配合示例让 LLM 输出稳定 JSON；
    2. 文件级缓存（index_dir）：同一份代码不重复请求 LLM，节省成本；
    3. file_lock 防并发：多 agent 同时生成索引时不会撕裂文件；
    4. 重试机制（3 次）：LLM 偶尔出错（JSON 不合法等），重试提升稳定性。

    适用场景：
    - 长会话编码任务（如多文件项目逐步实现）；
    - LLM 工具调用产生大量 write_file 时；
    - 不适合人类阅读，是给后续 LLM 调用看的"机读索引"。
    """

    system = """你是一个帮我简化代码并返回缩略信息的机器人。你缩略的文件会给与另一个LLM用来编写代码，因此你生成的缩略文件需要具有充足的供其他文件依赖的信息。

需要保留的信息：
1. 代码框架：类名、方法名、方法参数类型，返回值类型，类型定义的文件
    * 如果无法找到参数和返回值类型，则分析函数实现，给出该参数或输出结构需要/具有哪些字段
    * 注意考察注释部分是否包含有用信息
2. 导入信息：imports依赖
3. 输出信息：exports导出及导出类型，注意不要忽略`default`这类关键字，注意命名导出或默认导出方式
4. 结构体信息：不要缩略任何类或数据结构的名称、字段，如果一个文件包含很多数据结构定义，全部保留
5. 样式信息：如果是css样式代码，保留每个样式名称
6. json格式：保留结构即可
7. http等RPC协议定义信息
8. **以json格式**返回满足要求的缩略信息，不要返回下面结构之外的其他额外信息

* 例子：
    ```xx.ts原始文件
    import {...} from ...
    async function func(a: Record<string, any>): Promise<any> {
        const b = a['some-key'];
        return b;
    }
    export default func;
    ```

    缩略：
    ```xx.ts.index.json
    {
        "imports": [xx/xx.js, ..., ...]" # 文件列表
        "classes": [
            {
                "name": "ClassA", # 类名
                "functions": [ # 类中的方法列表
                    {
                        "name": "async func1", # 方法名
                        "inputs": [
                            {
                                "name": "arg1", # 入参名
                                "type": "Record<string, any>, keys: some-key, ...", # 类型，以及可观测的结构需求
                                "define": "xx/xx.js" # 可推测的定义文件
                            },
                            ...
                        ],
                        "outputs": [
                            {
                                "type": "Record<string, any>", # 类型，以及可观测的结构需求
                                "define": "xx/xx.js" # 可推测的定义文件
                            },
                            ...
                        ]
                    }
                ]
            }
        ],
        "functions": [...], # 结构和上面functions相同，用于列举不在类中的方法
        "styles": [ # css等类型的样式信息，保留所有id的结构、类型和名称
            {
                "name": "some-key", # class/id name
                "type": "component", # usage
                "description": "..."
            }
        ]
        "protocols": [
            {
                "type": "http",
                "url": "...", # http url信息
                "params": "query:str, limit:int", # http输入参数需求，包含param结构和header需求，如果是类结构，给出结构引用信息（例如UserRequest in api/user.xx）
                "responses": "{data:xxx, errorCode:xxx}, defined in xxx/xxx.js" # http具体输出结构和错误定义, 如果是类结构，给出结构引用信息
            }
        ],
        "structs": [ # 结构信息，包含定义的代码结构或json结构等
            {
                "name": "User", # 结构名称
                "fields": ... # 字段和类型列表
            },
            ...
        ],
        "exports": ["default ClassA", ...], # 输出信息
    }
    ```

你的优化目标：
1. 【优先】保留充足的信息供其它代码使用
2. 【其次】保留尽量少的token数量
""" # noqa

    def __init__(self, config):
        """
        构造期建立 LLM、配置索引目录与锁目录。

        关键设计：
        1. system 可被 mem_config.system 覆盖：让用户可以针对特定语言定制 prompt；
        2. index_dir / lock_dir 都基于 output_dir：保持工件局部化，便于清理；
        3. code_wrapper：识别代码块的标记符（默认是 ```），可配置以适配不同输出格式。
        """
        super().__init__(config)
        self.llm: LLM = LLM.from_config(self.config)
        mem_config = self.config.memory.code_condenser
        if getattr(mem_config, 'system', None):
            self.system = mem_config.system  # 用户自定义 prompt 优先。
        index_dir = getattr(config, 'index_cache_dir', DEFAULT_INDEX_DIR)
        self.index_dir = os.path.join(self.output_dir, index_dir)
        self.lock_dir = os.path.join(self.output_dir, DEFAULT_LOCK_DIR)
        self.code_wrapper = getattr(mem_config, 'code_wrapper',
                                    DEFAULT_OUTPUT_WRAPPER)

    def condense_code(self, message: Message):
        """
        缩略单条消息中的代码内容。

        两种代码来源：
        1. assistant 的 write_file 工具调用：从 arguments['content'] 提取代码；
        2. assistant 的 message.content 中的代码块：用 code_wrapper 提取。

        替换策略：用 prefix + index_content 替换原始代码，告诉后续 LLM"这是缩略版"。
        prefix 文案 "Your generated code was replaced by a index version" 让 LLM 知道发生了什么。
        """
        prefix = 'Your generated code was replaced by a index version:\n'
        if message.role == 'assistant':
            if message.tool_calls:
                for tool_call in message.tool_calls:
                    if 'write_file' in tool_call['tool_name']:
                        arguments = tool_call['arguments']
                        if isinstance(arguments, str):
                            arguments = json.loads(arguments)  # 字符串形式参数：先 parse 成 dict 再操作。
                        code_file = arguments['path']
                        content = arguments['content']
                        index_content = self.generate_index_file(
                            code_file, content)
                        arguments['content'] = f'{prefix}{index_content}'
                        tool_call['arguments'] = json.dumps(
                            arguments, ensure_ascii=False)  # 还原为字符串：保持原 tool_call 接口。
            elif self.code_wrapper[0] in message.content and self.code_wrapper[
                    1] in message.content:
                # 普通代码块场景（无 write_file，但消息内含代码）
                result, remaining_text = extract_code_blocks(
                    message.content, file_wrapper=self.code_wrapper)
                if result:
                    final_content = remaining_text + prefix
                    for code_block in result:
                        code_file = code_block['filename']
                        content = code_block['code']
                        index_content = self.generate_index_file(
                            code_file, content)
                        final_content += index_content + '\n'
                    message.content = final_content

    async def run(self, messages: List[Message]):
        """
        Memory 接口实现：遍历所有消息缩略代码。
        简单的对每条消息调用 condense_code，让单消息处理逻辑保持纯粹。
        """
        for message in messages:
            self.condense_code(message)
        return messages

    def generate_index_file(self, file: str, content: str = None):
        """
        生成单个文件的索引内容（带缓存）。

        关键步骤：
        1. file_lock 防并发：多 agent 并行处理同一文件时只会生成一次；
        2. 缓存命中：index_file 已存在则直接读取（节省 LLM 调用成本）；
        3. content 优先：如果调用方提供了内容（如 write_file 场景），用提供的；否则从源文件读；
        4. LLM 调用 + JSON 校验 + 重试：最多 3 次，最后一次仍失败抛异常。

        ```代码块剥离逻辑：LLM 输出常常用 ```json ... ``` 包裹，需要剥离才能 json.loads 验证。
        """
        os.makedirs(self.index_dir, exist_ok=True)
        index_file = os.path.join(self.index_dir, file)
        with file_lock(self.lock_dir, os.path.join('index', file)):
            if os.path.exists(index_file):
                with open(index_file, 'r') as f:
                    return f.read()  # 缓存命中：直接返回。

            source_file_path = os.path.join(self.output_dir, file)
            if content:
                file_content = content
            elif not os.path.exists(source_file_path):
                return ''  # 源文件不存在且未提供 content：返回空字符串而非抛异常（容错）。
            else:
                with open(source_file_path, 'r') as f:
                    file_content = f.read()

            query = f'The original source file {file}:\n{file_content}'
            messages = [
                Message(role='system', content=self.system),
                Message(role='user', content=query),
            ]
            content = None
            error = None
            # 3 次重试容忍 LLM 偶发的 JSON 格式错误。
            for i in range(3):
                try:
                    response_message = self.llm.generate(
                        messages, stream=False)
                    content = response_message.content.split('\n')
                    # 剥离 ```json``` 包裹：LLM 常输出 markdown 代码块格式
                    if '```' in content[0]:
                        content = content[1:]
                    if '```' in content[-1]:
                        content = content[:-1]
                    content = '\n'.join(content)
                    os.makedirs(os.path.dirname(index_file), exist_ok=True)
                    with open(index_file, 'w') as f:
                        f.write(content)
                    json.loads(
                        content
                    )  # try to load once to ensure the json format is ok
                    break  # 成功通过 JSON 校验，跳出重试循环。
                except Exception as e:
                    error = e
                    logger.error(
                        f'Code index file generate failed because of {e}')
            if content is None:
                raise error  # 3 次都失败：抛最后一次异常，让上层知道索引生成不可用。
            return content
