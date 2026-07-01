# flake8: noqa
# yapf: disable
"""
中文学习注释（模块概览）：
本模块实现"深度研究工作流"的 v1 版本，串联 LLM 拆解、todo 生成、搜索、知识抽取、报告合成五大阶段。

为什么独立成模块：
- 深度研究是 ms-agent 的核心业务场景之一，需要把"思考-搜索-理解-总结"标准化为可复用工作流；
- 把"通用流程编排"与"具体方法论（Principle）"解耦，让用户用同一个工作流跑不同的分析方法；
- v1 版本是稳定的基线实现，beta 版（research_workflow_beta.py）在此基础上探索更复杂的能力。

架构意义：
- 在 workflow 子系统中是"业务工作流"的代表案例；
- 与 Principle 配合：本类负责"怎么跑"，Principle 负责"用什么方法论拆解"；
- 与 RAG/搜索/Ray 集成：通过 extract_key_information 把搜索结果自动转成结构化知识。

关键设计：
- workdir_structure：固定输出目录结构（todo_list / search.json / resources / report.md），方便 reuse 和审计；
- _reuse 模式：跳过已存在的中间产物，加速调试和重复运行；
- _use_ray：可选的 Ray 加速（文档解析并行化），无 Ray 时降级到单进程；
- 三段式提示词驱动：breakdown → generate_todo → run（搜索+总结）。
"""
import copy
import os
import re
from typing import Any, Dict, List, Optional, Union

import json
from ms_agent.llm.openai import OpenAIChat
from ms_agent.utils import get_logger

logger = get_logger()


class ResearchWorkflow:
    """
    A workflow for conducting deep research tasks using LLMs and various tools.

    中文学习注释：
    深度研究工作流的入口类，封装"拆解-todo-搜索-抽取-总结"五段式流程。

    字段含义：
    - _client：OpenAIChat 客户端，所有 LLM 调用都走这里；
    - _principle：方法论（默认 MECE），决定 breakdown 提示词；
    - _search_engine：搜索引擎实例（exa/serpapi/arxiv 等），run() 中用于检索资源；
    - _reuse：是否复用已有中间产物，True 时跳过已存在的 todo / search.json；
    - _verbose：是否打印详细日志（中间提示词、context 内容等）；
    - _use_ray：是否用 Ray 并行化文档解析；
    - _todo_d：缓存当前 todo 的 markdown 与 python 版本；
    - _history：LLM 对话历史（user/assistant/tool 三种 role），跨 breakdown/generate_todo 共享。

    流程串联设计：
    breakdown → generate_todo → run，每步把 LLM 回复加进 _history，让后续步骤有上下文。
    """
    RESOURCES = 'resources'  # 资源目录名常量，避免散布字符串

    WORKFLOW_NAME = 'ResearchWorkflow'

    def __init__(
            self,
            client: OpenAIChat,
            principle: Optional['Principle'] = None,
            search_engine=None,
            workdir: str = None,
            reuse: bool = False,
            verbose: bool = False,
            **kwargs):
        """构造工作流实例：注入依赖、决定加速选项、建立工作目录。

        中文学习注释：
        principle 默认用 MECE（最通用的拆解方法），但允许按业务覆盖；
        Ray 加速通过环境变量与 kwargs 双通道控制：
        - kwargs.use_ray：代码内显式开启；
        - 环境变量 RAG_EXTRACT_USE_RAY=1：部署时统一开关。
        Ray 不可用时仅 warning 并降级，不让工作流挂掉。
        """
        from ms_agent.workflow.deep_research.principle import MECEPrinciple
        if principle is None:
            # 默认 MECE：最通用的"互斥且穷尽"拆解原则
            principle = MECEPrinciple()
        self._client = client
        self._principle = principle
        self._search_engine = search_engine
        self._reuse = reuse
        self._verbose = verbose
        # Ray 加速双通道：kwargs 优先 + 环境变量兜底
        self._use_ray = (
            kwargs.pop('use_ray', False)
            or str(os.environ.get('RAG_EXTRACT_USE_RAY', '0')).lower() in ('1', 'true', 'True')
        )
        if not self._use_ray:
            # 不用 Ray 时打 warning 提醒：文档解析会慢，但不阻断流程
            logger.warning(
                'Ray is not available, so document parsing may be slow.\n'
                'Installing Ray to speed up document parsing is recommended:\n'
                '    pip install "ray[default]"\n'
                'The program will run without acceleration.'
            )

        # _todo_d 同时持有 markdown 和 python 两种格式
        # 中文学习注释：markdown 给人看 + 写盘审计；python 给后续步骤程序化访问
        self._todo_d: Dict[str, Any] = {
            'markdown': None,
            'py': None,
        }

        # History messages： TODO: should be implemented in the `Agent` class
        ## User Message: {'role': 'user', 'content': 'xxx'}
        ## Assistant Message: {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'abc123', 'type': 'function', 'function': {'name': 'get_current_weather', 'arguments': '{\"location\": \"Hangzhou, China\", \"unit\": \"celsius\"}'}}]}
        ## Tool Message: {'role': 'tool', 'tool_call_id': 'abc123', 'content': '{\"temperature\": 25, \"unit\": \"celsius\", \"description\": \"clear\"}'}
        # 中文学习注释：手动维护对话历史是为了让 breakdown 的输出可作为 generate_todo 的上下文
        self._history: List[Dict[str, Any]] = []

        self.default_system = 'You are a helpful assistant.'

        # Construct output directory for current workflow
        self.workdir = workdir
        self.report_prefix = kwargs.get('report_prefix', '')
        # 中文学习注释：workdir_structure 在构造期就建立目录，确保后续写入不会因目录不存在报错
        self.workdir_structure: Dict[
            str, str] = self._construct_workdir_structure(workdir, report_prefix=self.report_prefix)

        if self._verbose:
            logger.info(f'Workflow workdir structure: {self.workdir_structure}')

        # Init pdf parser  Note: unused
        # self.parser_workdir = self.workdir_structure['resources_dir']

    @staticmethod
    def _construct_workdir_structure(workdir: str, report_prefix: str = '') -> Dict[str, str]:
        """
        Construct the directory structure for the workflow outputs.

        your_workdir/
            ├── todo_list.md
            ├── search.json
            ├── resources/
                └── abc123.png
                └── xyz456.txt
                └── efg789.pdf
            ├── report.md

        中文学习注释：
        固定的输出目录结构便于：
        1. reuse 模式按文件路径判断是否已有中间产物；
        2. 用户审计/手动检查 / 复用某些产物；
        3. 多次研究互不干扰（每次 workdir 不同）。

        report_prefix 允许在同一目录生成多个报告（如 '2024_q1_report.md', '2024_q2_report.md'）。
        """
        # TODO: tbd ...
        if not workdir:
            # 兜底默认目录：避免用户忘传时直接报错
            workdir = './outputs/workflow/default'
            logger.warning(f'Using default workdir: {workdir}')

        todo_list_md: str = os.path.join(workdir, 'todo_list.md')
        todo_list_json: str = os.path.join(workdir, 'todo_list.json')

        search_json: str = os.path.join(workdir, 'search.json')
        resources_dir: str = os.path.join(workdir, ResearchWorkflow.RESOURCES)
        report_path: str = os.path.join(workdir, report_prefix + 'report.md')
        # 提前 mkdir 确保后续写入不会失败
        os.makedirs(workdir, exist_ok=True)
        os.makedirs(resources_dir, exist_ok=True)

        return {
            'todo_list_md': todo_list_md,
            'todo_list_json': todo_list_json,
            'search': search_json,
            'resources_dir': resources_dir,
            'report_md': report_path,
        }

    def _chat(self,
              messages: List[Dict[str, Any]],
              tools: List[Dict[str, Any]] = None,
              **kwargs):
        """统一的 LLM 调用入口：自动处理 stream/non-stream 两种模式。

        中文学习注释：
        stream 模式下：
        - 逐 chunk 收集（用 deepcopy 防止下游修改污染原 chunk）；
        - 全部收集完后用 aggregate_stream_chunks 合并成完整 message；
        - 这样上层不必关心 streaming 细节，得到的就是一个完整 dict。

        non-stream 模式直接返回结果，无需聚合。
        """

        stream: bool = kwargs.get('stream', True)

        if stream:
            stream_chunks = self._client.chat_stream(
                messages=messages, tools=tools, **kwargs)
            chunk_list = []
            for chunk in stream_chunks:
                # deepcopy 关键：避免下游聚合修改原 chunk 引用导致状态错乱
                chunk_new = copy.deepcopy(
                    chunk)  # Ensure we do not modify the original chunk
                chunk_list.append(chunk_new)

            aggregated_chunks = self._client.aggregate_stream_chunks(chunk_list)

            return aggregated_chunks
        else:
            return self._client.chat(messages=messages, tools=tools, **kwargs)

    def breakdown(self, user_prompt: str, **kwargs) -> None:
        """
        Generate a breakdown of the task into a systematic analysis plan.

        中文学习注释：
        第一步：让 LLM 用 Principle 的方法论拆解用户问题，输出 markdown 分析方案。

        关键设计：
        - reuse 模式下若已有 todo_list_md 直接跳过（避免重复花 token）；
        - 提示词构造：user_prompt + principle.breakdown_prompt（方法论提示词追加在用户问题后）；
        - 不解析返回内容到 _todo_d，仅写入 _history，留给后续 generate_todo 继续展开。

        为什么不直接解析：
        breakdown 的输出是分析框架（如"业务背景-市场分析-竞品对比-风险评估"），
        不是可执行 todo；让 LLM 在 generate_todo 阶段再展开为具体任务列表。
        """

        if self._reuse:
            if os.path.exists(self.workdir_structure['todo_list_md']):
                logger.info(
                    f"Skip breakdown, using existing todo list for `reuse` mode: {self.workdir_structure['todo_list_md']}"
                )
                return

        messages = [{
            'role': 'system',
            'content': self.default_system,
        }, {
            'role':
                'user',
            'content':
                f'{user_prompt}{self._principle.breakdown_prompt}'
        }]
        self._history.extend(messages)

        round_d: Dict[str, Any] = self._chat(messages=messages, **kwargs)

        assistant_msg: Dict[str, Any] = self._client.convert_message(
            role='assistant',
            round_message=round_d,
        )
        self._history.append(assistant_msg)

        # # Add todo content
        # todo_content: str = assistant_msg.get('content', '').strip()
        # assert todo_content, "todo content cannot be empty."
        # self._todo_d['markdown'] = todo_content

    def generate_todo(self, **kwargs) -> None:
        """
        Generate a `todo-list` based on the breakdown.

        中文学习注释：
        第二步：把 breakdown 输出展开为可执行 todo 列表（markdown + python 两种格式）。

        两阶段 LLM 调用：
        1. 用 todo_prompt 让 LLM 输出 markdown todo（人友好）；
        2. 用 convert_todo_prompt 把 markdown 转 JSON（机器友好）。

        为什么分两次：
        - 一次性要求"既输出 markdown 又输出 JSON"会让 LLM 摇摆质量差；
        - 分两次每次任务单一，更稳定；
        - markdown 用于报告/审计，python 用于后续程序化处理。

        reuse 模式：若 _load_todo_file 成功，直接复用磁盘上的版本，跳过 LLM 调用。
        """

        if self._reuse and self._load_todo_file():
            # Load existing todolist file if it exists
            print(
                f">>Loaded existing todo list from {self.workdir_structure['todo_list_md']}"
            )
            return

        # 第一阶段：基于 _history[-1]（breakdown 的输出）生成 markdown todo
        # 中文学习注释：只取最后一条 _history 而非全部，避免上下文太长且 token 浪费
        messages: List[Dict[str, Any]] = [self._history[-1]]
        user_todo_msg: Dict[str, Any] = {
            'role': 'user',
            'content': f'{self._principle.todo_prompt}'
        }
        self._history.append(user_todo_msg)
        messages.append(user_todo_msg)

        round_d: Dict[str, Any] = self._chat(
            messages=messages, tools=None, **kwargs)

        assistant_msg: Dict[str, Any] = self._client.convert_message(
            role='assistant',
            round_message=round_d,
        )
        self._history.append(assistant_msg)

        todo_content: str = round_d['content']
        assert todo_content.strip(), 'Todo content cannot be empty.'
        self._todo_d['markdown'] = todo_content
        logger.info(f'>>todo_content: {todo_content}')

        # Convert `todo-list` to Python list format
        # 第二阶段：把 markdown todo 转 JSON（更易程序化处理）
        messages_new: List[Dict[str, Any]] = [{
            'role':
                'user',
            'content':
                f'{todo_content}{self._principle.convert_todo_prompt}'
        }]
        round_d_new: Dict[str, Any] = self._chat(
            messages=messages_new, tools=None, **kwargs)
        todo_py_content: str = round_d_new['content']
        assert todo_py_content.strip(
        ), 'Converted todo content py-format cannot be empty.'
        # 中文学习注释：parse_json_from_content 同时支持 ```json 包裹和裸 JSON
        todo_py_list: List[Dict[str,
        Any]] = self.parse_json_from_content(todo_py_content)
        self._todo_d['py'] = todo_py_list

        self._dump_todo_file()

    def search(self, search_request: 'SearchRequest') -> str:
        """执行搜索并把结果写入磁盘。

        中文学习注释：
        薄封装：调 _search_engine.search → 写入 search.json 文件。

        reuse 模式逻辑：
        - 若已存在 search.json，直接返回路径（跳过实际搜索）；
        - 若不存在，仍走完整搜索流程并写盘。

        filter_search_res 是预留扩展点：未来可加"按 url 域名过滤""按内容长度过滤"等业务规则。
        """
        from ms_agent.tools.search.exa.schema import dump_batch_search_results
        from ms_agent.tools.search.search_base import SearchRequest, SearchResult
        if self._reuse:
            # Load existing search results if they exist
            if os.path.exists(self.workdir_structure['search']):
                logger.info(
                    f"Loaded existing search results from {self.workdir_structure['search']}"
                )
                return self.workdir_structure['search']
            else:
                logger.warning(
                    f"Warning: Search results file not found for `reuse` mode: {self.workdir_structure['search']}"
                )

        # Perform search using the provided search request
        def search_single_request(search_request: SearchRequest):
            return self._search_engine.search(search_request=search_request)

        def filter_search_res(single_res: SearchResult):

            # TODO: Implement filtering logic
            # 中文学习注释：预留过滤钩子，目前直接返回原结果；未来可加业务规则
            return single_res

        search_results: List[SearchResult] = [search_single_request(search_request)]
        search_results = [
            filter_search_res(single_res) for single_res in search_results
        ]

        # TODO: Implement a more robust way to handle multiple search results
        dump_batch_search_results(results=search_results, file_path=self.workdir_structure['search'])

        return self.workdir_structure['search']

    @staticmethod
    def parse_json_from_content(text_content: str) -> Union[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Parses the given text content to extract JSON format data.
        It can parse JSON embedded within triple backticks (```json...```)
        or stand-alone JSON text.

        Args:
            text_content (str): The text content containing JSON format data.

        Returns:
            list: A dict or list of dictionaries representing the parsed JSON data.

        中文学习注释：
        LLM 经常用 ```json ... ``` 包裹 JSON 输出，本方法兼容两种格式：
        1. 包裹形式：用正则提取代码块内的 JSON；
        2. 裸 JSON：直接当成 JSON 解析。

        re.DOTALL 让 . 匹配换行：JSON 通常多行，必须能跨行匹配。
        失败时抛 ValueError：调用方可决定是重试还是抛给上层。
        """
        # Try to find JSON embedded in ```json...```
        pattern = r'```json(.*?)```'
        matches = re.findall(pattern, text_content, re.DOTALL)

        json_string = ''
        if matches:
            # If matches are found, use the first one
            # 中文学习注释：取第一个匹配；LLM 偶尔会输出多个 json 块，第一个通常是主答案
            json_string = matches[0].strip()
        else:
            # If no ```json...``` block is found, assume the entire content is JSON
            json_string = text_content.strip()

        if not json_string:
            return []

        try:
            items = json.loads(json_string)
            return items
        except json.JSONDecodeError as e:
            raise ValueError(f'Failed to parse JSON content. Error: {e}')

    def _dump_todo_file(self):
        """把 _todo_d 中的 markdown 和 python 双格式写入磁盘。

        中文学习注释：
        双格式存盘的设计动机：
        - markdown：人审计 + reuse 时人能改；
        - JSON：程序加载更可靠（避免重新解析 markdown 的歧义）。
        ensure_ascii=False：中文不转义，让人能直接读 JSON。
        """

        md_content: str = self._todo_d.get('markdown', '')
        with open(
                self.workdir_structure['todo_list_md'], 'w',
                encoding='utf-8') as f_md:
            f_md.write(md_content)

        with open(
                self.workdir_structure['todo_list_json'], 'w',
                encoding='utf-8') as f_json:
            json.dump(
                self._todo_d.get('py', []),
                f_json,
                ensure_ascii=False,
                indent=2)

        logger.info(
            f"Todo list saved to {self.workdir_structure['todo_list_md']} and {self.workdir_structure['todo_list_json']}"
        )

    def _load_todo_file(self) -> bool:
        """
        Load the todo list from the markdown file and parse it into a Python list.

        中文学习注释：
        reuse 路径的加载器：把磁盘上的 markdown + JSON 同时读回 _todo_d。

        要求两个文件都存在才算"复用成功"：
        - 任一缺失就返回 False，调用方走重新生成路径；
        - 避免出现"markdown 是新版、JSON 是旧版"的不一致状态。
        """
        if not os.path.exists(
                self.workdir_structure['todo_list_md']) or not os.path.exists(
            self.workdir_structure['todo_list_json']):
            logger.warning(
                f"Warning: Todo list markdown file not found: {self.workdir_structure['todo_list_md']}"
            )
            return False

        with open(
                self.workdir_structure['todo_list_md'], 'r',
                encoding='utf-8') as f_md:
            md_content = f_md.read()

        with open(
                self.workdir_structure['todo_list_json'], 'r',
                encoding='utf-8') as f_json:
            try:
                py_content = json.load(f_json)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Error decoding JSON from {self.workdir_structure['todo_list_json']}: {e}"
                )

        self._todo_d['markdown'] = md_content
        self._todo_d['py'] = py_content

        return True

    def run(self,
            user_prompt: str,
            urls_or_files: Optional[List[str]] = None,
            **kwargs) -> None:
        """
        工作流主入口：搜索/抽取/总结/写盘的完整链路。

        中文学习注释：
        分两种输入模式：
        1. 提供 urls_or_files：直接用这些资源（跳过搜索）；
        2. 不提供：用 LLM 改写 prompt → 触发搜索 → 用搜索结果作为资源。

        资源处理流程：
        - 文本文件（.txt）特殊处理：直接读全文当 key information；
        - 其他文件/URL：通过 extract_key_information 走 RAG 流程（PDF 解析 + 关键信息抽取）。

        最终生成步骤：
        1. 把所有 key info 拼成 context；
        2. 用 prompt_sum 让 LLM 总结成 markdown 报告；
        3. 把 <resource_info>placeholder</resource_info> 替换成实际图片/资源链接；
        4. 写盘 report.md。

        资源占位符替换是关键技巧：
        - LLM 不知道实际文件路径，只看到占位符（保持上下文位置）；
        - 总结后用 dict 替换映射回真实路径，避免 LLM 自己生成假路径。
        """
        from ms_agent.rag.extraction_manager import extract_key_information
        from ms_agent.rag.schema import KeyInformation
        from ms_agent.tools.search.search_base import SearchResult
        from ms_agent.tools.search.search_request import get_search_request_generator
        from ms_agent.utils.utils import remove_resource_info, text_hash
        special_resources: List = []
        if urls_or_files:
            # If urls_or_files is provided, then disable search and use the provided resources directly
            # 中文学习注释：.txt 文件特殊处理（直接读全文），其他走 RAG 流程
            special_resources: List[str] = [file for file in urls_or_files if file.endswith('.txt')]
            prepared_resources: List[str] = [
                file for file in urls_or_files if file not in special_resources
            ]
        else:
            # 没传资源：用搜索引擎自动检索
            engine_type = getattr(self._search_engine, 'engine_type', None)
            try:
                search_request_generator = get_search_request_generator(
                    engine_type=engine_type, user_prompt=user_prompt)
            except ValueError as e:
                raise ValueError(f'Error creating search request generator: {e}') from e

            # 让 LLM 把用户原始 prompt 改写成搜索引擎友好的 query（如关键词提取 + 排除无关词）
            prompt_rewrite: str = search_request_generator.get_rewrite_prompt()
            messages_rewrite = [{'role': 'user', 'content': prompt_rewrite}]
            # 中文学习注释：temperature=0.0 让改写稳定可重现，避免 LLM 每次给出不同 query
            resp_d: Dict[str, Any] = self._chat(messages=messages_rewrite,
                                                temperature=0.0,
                                                stream=False)
            search_prompt: str = resp_d.get('content', '')
            logger.info(f'Rewritten Prompt: {search_prompt}')

            # Parse the rewritten prompt
            search_request_d: Dict[str, Any] = ResearchWorkflow.parse_json_from_content(search_prompt)
            if not search_request_d:
                raise ValueError('Rewritten search request cannot be empty!')

            if isinstance(search_request_d, list):
                # 兼容 LLM 输出 [{...}] 列表形式：取第一个
                search_request_d = search_request_d[0]

            search_request = search_request_generator.create_request(search_request_d)
            search_res_file: str = self.search(search_request=search_request)

            search_results: List[Dict[str, Any]] = SearchResult.load_from_disk(file_path=search_res_file)
            if not search_results:
                raise ValueError('Search results cannot be empty, workflow stopped!')

            prepared_resources = [res_d['url'] for res_d in search_results[0]['results']]

        if self._verbose:
            logger.info(f'Prepared resources: {prepared_resources}')

        # extract_key_information：RAG 主入口，并行解析文档并提取关键信息
        # 中文学习注释：Ray 加速 + 多 worker 配置都从环境变量读，方便部署调整
        key_info_list, all_ref_items = extract_key_information(
            urls_or_files=prepared_resources,
            use_ray=self._use_ray,
            verbose=self._verbose,
            ray_num_workers=int(os.environ.get('RAG_EXTRACT_RAY_NUM_WORKERS', '0')) or None,
            ray_cpus_per_task=float(os.environ.get('RAG_EXTRACT_RAY_CPUS_PER_TASK', '1')),
        )

        # txt 文件兜底：RAG 不擅长纯文本，直接读全文当 key information
        if len(special_resources) > 0 and all(file.endswith('.txt') for file in special_resources):
            logger.warning(
                'Some resources are text files, using the text content as key information instead.'
            )
            for file in special_resources:
                with open(file, 'r', encoding='utf-8') as f:
                    text_content = f.read()
                    key_info_list.append(
                        KeyInformation(text=text_content, resources=[]))

        if self._verbose:
            logger.info(f'Extracted key information items: {len(key_info_list)}')

        # Dump pictures/table to resources directory
        # 中文学习注释：把抽取到的图片/表格物化到 resources 目录，并建立 item_name → 相对路径映射
        # 后续在最终报告中把 <resource_info>item_name</resource_info> 替换为 ![](resources/xxx.png)
        resource_map: Dict[
            str, str] = {}  # item_name -> item_relative_path, e.g. {'2506.02718v1.pdf@2728311679401389578@#/pictures/0': 'resources/d5a93ca4.png'}
        for item_name, dict_item in all_ref_items.items():
            doc_item = dict_item.get('item', None)
            if hasattr(doc_item, 'image') and doc_item.image:
                # Get the item extension from mimetype such as `image/png`
                item_ext: str = doc_item.image.mimetype.split('/')[-1]
                # text_hash：把长 item_name 哈希成短文件名，避免文件名过长或字符冲突
                item_file_name: str = f'{text_hash(item_name)}.{item_ext}'
                item_path: str = os.path.join(self.workdir_structure['resources_dir'], f'{item_file_name}')
                doc_item.image.pil_image.save(item_path)

                resource_map[item_name] = os.path.join(ResearchWorkflow.RESOURCES, item_file_name)

        context: str = '\n'.join(
            [key_info.text for key_info in key_info_list if key_info.text])

        if not context.strip():
            logger.warning('No context extracted from the provided resources, workflow stopped!')
            return

        if self._verbose:
            logger.info(f'\n\nContext:\n{context}\n\n')

        # 总结提示词：要求保留图片占位符 + LaTeX 公式 + MECE 原则
        # 中文学习注释：lite 版本是兜底（context 为空时用），避免 LLM 拿空 context 也要总结
        prompt_sum: str = (f'结合用户输入：{user_prompt}，请帮我总结以下内容，生成一份markdown格式的报告；'
                           f'其中图片被表示为<resource_info>xxx</resource_info>之间的placeholder，要求尽量保留重要的图片和表格，保持图片或表格以及附近对应上下文的位置关系；'
                           f'公式使用LaTeX语法渲染；'
                           f'符合MECE原则（Mutually Exclusive and Collectively Exhaustive）；'
                           f'如果收集到的信息足够多，则尽量精简和结构化，保留其中最重要的信息，最终生成一份图文并茂的报告：\n\n')

        prompt_sum_lite: str = f'结合用户输入：{user_prompt}，生成一份markdown格式的报告，要求符合MECE原则（Mutually Exclusive and Collectively Exhaustive）'

        messages_sum = [
            {'role': 'system', 'content': self.default_system},
            {'role': 'user', 'content': f'{prompt_sum}{context}' if context.strip() else prompt_sum_lite}
        ]

        if self._verbose:
            logger.info(f'\n\nStart summarizing with messages: {messages_sum}')

        # temperature=0.3 兼顾稳定性和创造性：报告不能太死板，但也不能每次截然不同
        aggregated_chunks = self._chat(messages=messages_sum, temperature=0.3, **self._client._kwargs.get('generation_config', {}))
        resp_content: str = aggregated_chunks.get('content', '')
        # LLM 经常给报告外包 ```markdown ... ``` 代码块，去掉首尾标记
        resp_content = resp_content.lstrip('```markdown\n').rstrip('```')
        logger.info(f'\n\nSummary Content:\n{resp_content}')

        # Replace resource name with actual relative path
        # 中文学习注释：LLM 可能写成 ![desc](<resource_info>xxx</resource_info>)，先把图片 markdown 拆开，只留占位符
        replace_pattern = r'!\[[^\]]*\]\(<resource_info>(.*?)</resource_info>\)'
        resp_content = re.sub(replace_pattern, r'<resource_info>\1</resource_info>', resp_content)
        # 把每个占位符替换为实际图片/资源链接
        for item_name, item_relative_path in resource_map.items():
            resp_content = resp_content.replace(
                f'src="<resource_info>{item_name}</resource_info>"',
                f'src="{item_relative_path}"',
                1
            ).replace(
                f'<resource_info>{item_name}</resource_info>',
                f'![{os.path.basename(item_relative_path)}]({item_relative_path})<br>',
                1
            )

        if self._verbose:
            logger.info(f'\n\nFinal Report Content:\n{resp_content}')

        # Remove unused <resource_info> tags
        # TODO: 存在未经转换的<resource_info>，待处理
        # 中文学习注释：兜底清理：LLM 生成的占位符可能没在 resource_map 中（如指代了不存在的资源），统一清掉避免污染
        resp_content = remove_resource_info(resp_content)

        # Dump report to markdown file
        with open(self.workdir_structure['report_md'], 'w', encoding='utf-8') as f_report:
            f_report.write(resp_content)
        logger.info(f'Report saved to {self.workdir_structure["report_md"]}')
