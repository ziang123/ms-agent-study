"""
中文学习注释（模块概览）：
本模块实现 ms-agent 框架中的"待办列表"工具，提供给 LLM 用于跟踪复杂任务的进度。

为什么独立成模块：
- LLM 完成多步任务时容易"丢失上下文"——TodoList 让 LLM 把计划写到文件，每步引用更新；
- 文件持久化让计划在多轮对话间保留：即使会话重启也能恢复进度；
- 提供文件锁保证并发安全：多个 agent/进程同时操作同一计划时不会损坏文件。

架构意义：
- 在 ms-agent 工具体系中位于：ToolBase（基类）→ TodoListTool（本模块实现）；
- 提供三个工具：todo_write（创建/更新）、todo_read（读取）、todo_render_md（渲染 Markdown）；
- 与 DeepResearch 等复杂 agent 紧密集成：让 agent 能像"项目经理"一样规划工作流。

关键设计：
- 双格式存储：JSON 用于程序读写、Markdown 用于人类阅读；
- merge 模式 vs replace 模式：merge 允许 LLM 只更新某个字段（如只改 status），降低 token 消耗；
- additionalProperties=True：允许 DeepResearch 等扩展场景附加 evidence_ids、depends_on 等字段。
"""
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import json
from ms_agent.llm.utils import Tool
from ms_agent.tools.base import ToolBase
from ms_agent.utils.utils import file_lock, render_markdown_todo


def _now_iso() -> str:
    """中文学习注释：
    返回当前时间的 ISO 字符串。

    刻意不带时区：作为"工具内部时间戳"用于版本检测，时区无关；
    如果未来需要跨时区比较，再考虑改用 datetime.now(timezone.utc)。
    """
    # Keep it simple; no timezone conversions required for tool logic.
    return time.strftime('%Y-%m-%dT%H:%M:%S')


def _json_dumps(data: Any) -> str:
    """中文学习注释：JSON 序列化的统一封装。
    ensure_ascii=False：保留中文原字符；indent=2：人类可读优先于文件大小。
    """
    return json.dumps(data, ensure_ascii=False, indent=2)


def _ensure_dir(path: str) -> None:
    """中文学习注释：幂等创建目录。exist_ok=True 避免目录已存在时报错。"""
    os.makedirs(path, exist_ok=True)


def _safe_read_json(path: str) -> Optional[Any]:
    """中文学习注释：
    安全读 JSON：文件不存在返回 None 而非抛异常。
    让上层用 if data is None 判断"首次创建"场景，简化错误处理。
    """
    if not os.path.exists(path):
        return None
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _write_text(path: str, content: str) -> None:
    """中文学习注释：写文本前自动创建父目录，避免目录不存在时写文件失败。"""
    parent = os.path.dirname(path)
    if parent:
        _ensure_dir(parent)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)


def _validate_status(status: str) -> str:
    """中文学习注释：
    校验 status 必须在白名单内。

    集合白名单的好处：
    - 让 LLM 知道允许的取值（通过工具 schema 中的 enum）；
    - 拼写错误（如 'progress' 漏 'in_'）能被早期拦截。
    """
    allowed = {'pending', 'in_progress', 'completed', 'cancelled'}
    if status not in allowed:
        raise ValueError(
            f'Invalid todo status "{status}", must be one of {sorted(allowed)}.'
        )
    return status


def _validate_priority(priority: str) -> str:
    """中文学习注释：校验 priority。设计与 _validate_status 一致。"""
    allowed = {'high', 'medium', 'low'}
    if priority not in allowed:
        raise ValueError(
            f'Invalid todo priority "{priority}", must be one of {sorted(allowed)}.'
        )
    return priority


@dataclass
class _PlanPaths:
    """中文学习注释：
    计划文件路径的"值对象"，把三个相关路径打包传递。

    为什么单独定义：
    - 避免函数签名里堆三个 str 参数（容易写错顺序）；
    - 便于以后扩展（如增加备份路径、归档路径）。
    """
    plan_json: str
    plan_md: str
    lock_dir: str


class TodoListTool(ToolBase):
    """
    Todo list tool for ms-agent.

    Storage format:
    - {output_dir}/plan.json:
        {
          "schema_version": 1,
          "updated_at": "...",
          "todos": [ { "id": "...", "content": "...", "status": "...", "priority": "..." , ... } ]
        }

    中文学习注释：
    待办列表工具的主类，继承 ToolBase 接入 ms-agent 工具体系。

    设计要点：
    1. 文件存储而非内存：天然持久化，支持多 agent 共享、跨会话保留；
    2. schema_version 字段：便于未来格式升级时做迁移；
    3. updated_at 字段：让人类和工具能判断计划新鲜度；
    4. 配置驱动：plan_filename / plan_md_filename / lock_subdir 都可通过 tool_cfg 覆盖。

    存储约定：
    - plan.json 是权威源（program-readable）；
    - plan.md 是渲染产物（human-readable），由 todo_render_md 或 auto_render_md 生成；
    - .locks 子目录存放文件锁（避免污染计划目录）。
    """

    SERVER_NAME = 'todo_list'

    def __init__(self, config, **kwargs):
        super().__init__(config)
        tool_cfg = getattr(getattr(config, 'tools'), 'todo_list')  # 容错访问：用 getattr 避免 KeyError。
        self.exclude_func(tool_cfg)

        # 中文学习注释：所有配置都用 getattr + 默认值，让 tool_cfg 可以是 None。
        self._plan_filename = getattr(tool_cfg, 'plan_filename',
                                      'plan.json') if tool_cfg else 'plan.json'
        self._plan_md_filename = getattr(tool_cfg, 'plan_md_filename',
                                         'plan.md') if tool_cfg else 'plan.md'
        self._lock_subdir = getattr(tool_cfg, 'lock_subdir',
                                    '.locks') if tool_cfg else '.locks'
        self._auto_render_md = bool(getattr(tool_cfg, 'auto_render_md',
                                            True)) if tool_cfg else True

    async def connect(self) -> None:
        """中文学习注释：
        ToolBase 的连接钩子。文件型工具不需要连接外部服务，只需确保目录存在。
        """
        # Nothing to connect; file-based tool.
        _ensure_dir(self.output_dir)
        _ensure_dir(os.path.join(self.output_dir, self._lock_subdir))

    def _paths(self) -> _PlanPaths:
        """中文学习注释：构造路径值对象。集中此处便于单点修改路径策略。"""
        return _PlanPaths(
            plan_json=os.path.join(self.output_dir, self._plan_filename),
            plan_md=os.path.join(self.output_dir, self._plan_md_filename),
            lock_dir=os.path.join(self.output_dir, self._lock_subdir),
        )

    async def _get_tools_inner(self) -> Dict[str, Any]:
        tools: Dict[str, List[Tool]] = {
            self.SERVER_NAME: [
                Tool(
                    tool_name='todo_write',
                    server_name=self.SERVER_NAME,
                    description=
                    ('Create or update the structured todo list (plan.json) for this session/workdir. '
                     'Use merge=true to merge by id (partial updates allowed for existing ids); '
                     'merge=false replaces the list (full items required).'),
                    parameters={
                        'type': 'object',
                        'properties': {
                            'merge': {
                                'type':
                                'boolean',
                                'description':
                                ('If true, merge todo items into existing list by id (partial updates allowed). '
                                 'If false, replace the list entirely.'),
                                'default':
                                True,
                            },
                            'todos': {
                                'type': 'array',
                                'description':
                                'The updated/created todo list.',
                                'items': {
                                    'type': 'object',
                                    'properties': {
                                        'id': {
                                            'type':
                                            'string',
                                            'description':
                                            ('Unique identifier for the todo item. '
                                             'e.g. "T_1", "T_2", ...'),
                                        },
                                        'content': {
                                            'type':
                                            'string',
                                            'description':
                                            'Brief description of the task',
                                        },
                                        'status': {
                                            'type':
                                            'string',
                                            'enum': [
                                                'pending', 'in_progress',
                                                'completed', 'cancelled'
                                            ],
                                            'description':
                                            'Current status of the task',
                                        },
                                        'priority': {
                                            'type': 'string',
                                            'enum': ['high', 'medium', 'low'],
                                            'description':
                                            'Priority level of the task',
                                            'default': 'medium',
                                        },
                                    },
                                    'required': ['id'],
                                    # Allow DeepResearch to attach extra structured fields:
                                    # e.g. evidence_ids, depends_on, acceptance, agent, etc.
                                    'additionalProperties': True,
                                },
                                'minItems': 0,
                            },
                        },
                        'required': ['todos'],
                        'additionalProperties': False,
                    },
                ),
                Tool(
                    tool_name='todo_read',
                    server_name=self.SERVER_NAME,
                    description=
                    'Read the current todo list for this session/workdir.',
                    parameters={
                        'type': 'object',
                        'properties': {},
                        'required': [],
                        'additionalProperties': False,
                    },
                ),
                Tool(
                    tool_name='todo_render_md',
                    server_name=self.SERVER_NAME,
                    description=
                    'Render plan.md from plan.json (checkbox view).',
                    parameters={
                        'type': 'object',
                        'properties': {
                            'path': {
                                'type':
                                'string',
                                'description':
                                ('Optional relative output path for the markdown file. '
                                 'Defaults to plan.md in the workdir.'),
                            }
                        },
                        'required': [],
                        'additionalProperties': False,
                    },
                ),
            ]
        }
        return tools

    async def call_tool(self, server_name: str, *, tool_name: str,
                        tool_args: dict) -> str:
        """中文学习注释：
        统一工具分发入口。getattr(self, tool_name) 把字符串名字映射到方法，
        让一个 call_tool 入口能服务三个工具（todo_write/todo_read/todo_render_md），减少重复代码。
        """
        return await getattr(self, tool_name)(**(tool_args or {}))

    def _load_plan_locked(self, paths: _PlanPaths) -> Dict[str, Any]:
        """中文学习注释：
        在已加锁状态下加载 plan.json，做格式兼容与字段补全。

        兼容多种历史格式：
        1. None：文件不存在，返回空计划；
        2. list：早期纯列表格式，包装到 todos 字段；
        3. 非 dict：脏数据，重置为空；
        4. 缺字段：补 schema_version/updated_at/todos 默认值。

        这种"宽松加载"是文件存储的实用策略：用户/旧版本的格式都能被接纳。
        """
        data = _safe_read_json(paths.plan_json)
        if data is None:
            return {
                'schema_version': 1,
                'updated_at': _now_iso(),
                'todos': [],
            }
        # Backward compatibility: allow plain list storage
        if isinstance(data, list):
            return {
                'schema_version': 1,
                'updated_at': _now_iso(),
                'todos': data,
            }
        if not isinstance(data, dict):
            return {
                'schema_version': 1,
                'updated_at': _now_iso(),
                'todos': [],
            }
        if 'todos' not in data or not isinstance(data.get('todos'), list):
            data['todos'] = []
        if 'schema_version' not in data:
            data['schema_version'] = 1
        if 'updated_at' not in data:
            data['updated_at'] = _now_iso()
        return data

    def _save_plan_locked(self, paths: _PlanPaths, plan: Dict[str,
                                                              Any]) -> None:
        """中文学习注释：
        在已加锁状态下保存计划。
        每次保存都更新 updated_at：让外部观察者知道"这次写了什么时候"。
        """
        plan = dict(plan or {})  # 浅拷贝防止修改入参（防御性编程）。
        plan['schema_version'] = int(plan.get('schema_version', 1) or 1)
        plan['updated_at'] = _now_iso()
        _write_text(paths.plan_json, _json_dumps(plan))

    def _normalize_todos(self, todos: List[Dict[str,
                                                Any]]) -> List[Dict[str, Any]]:
        """中文学习注释：
        规范化 todo 列表（用于 replace 模式 / 全量校验）。

        规则：
        1. id 必填且非空；
        2. content 必填且非空；
        3. status / priority 必须在白名单内；
        4. 保留额外字段（如 evidence_ids、depends_on）：让扩展场景不被破坏。

        merged = dict(item) + 后续覆盖：保留原始 item 的所有字段，只确保规范字段被验证。
        """
        normalized: List[Dict[str, Any]] = []
        for idx, item in enumerate(todos or []):
            if not isinstance(item, dict):
                raise ValueError(f'todos[{idx}] must be an object.')
            todo_id = str(item.get('id', '')).strip()
            content = str(item.get('content', '')).strip()
            status = str(item.get('status', '')).strip()
            priority = str(item.get('priority', 'medium') or 'medium').strip()
            if not todo_id:
                raise ValueError(
                    f'todos[{idx}].id is required and must be non-empty.')
            if not content:
                raise ValueError(
                    f'todos[{idx}].content is required and must be non-empty.')
            _validate_status(status)
            _validate_priority(priority)
            # Keep extra fields as-is
            merged = dict(item)
            merged['id'] = todo_id
            merged['content'] = content
            merged['status'] = status
            merged['priority'] = priority
            normalized.append(merged)
        return normalized

    def _normalize_todo_updates(
        self,
        todos: List[Dict[str, Any]],
        *,
        existing_ids: set[str],
    ) -> List[Dict[str, Any]]:
        """
        Normalize partial updates for merge=true.

        Rules:
        - id is always required.
        - For existing ids, you may provide any subset of fields (e.g. status only).
        - For new ids, you must provide content and status (so the merged plan is valid).
        - If a field is provided, it is validated; missing fields are not touched.

        中文学习注释：
        merge 模式专用的部分更新规范化。

        关键差异（vs _normalize_todos）：
        1. 已存在的 id：允许只更新某个字段（如只改 status='completed'），节省 token；
        2. 新 id：仍要求 content 和 status（计划的最小有效单元）；
        3. 字段存在性检查：用 'in item' 而非 .get()，区分"未提供"和"显式提供 None"。

        这种"已存在/新建"区分让 LLM 可以高频小更新，是与 LLM 协作的高效模式。
        """
        normalized: List[Dict[str, Any]] = []
        for idx, item in enumerate(todos or []):
            if not isinstance(item, dict):
                raise ValueError(f'todos[{idx}] must be an object.')

            todo_id = str(item.get('id', '')).strip()
            if not todo_id:
                raise ValueError(
                    f'todos[{idx}].id is required and must be non-empty.')

            is_new = todo_id not in existing_ids

            # Start from original item to keep extra fields (e.g. depends_on).
            upd = dict(item)
            upd['id'] = todo_id

            if 'content' in item:
                content = str(item.get('content', '')).strip()
                if not content:
                    raise ValueError(
                        f'todos[{idx}].content is required and must be non-empty.'
                    )
                upd['content'] = content
            elif is_new:
                # 中文学习注释：新 id 必须有 content，否则计划文件会含"无内容"的 todo。
                raise ValueError(
                    f'todos[{idx}] is a new id "{todo_id}" so content is required.'
                )

            if 'status' in item:
                status = str(item.get('status', '')).strip()
                _validate_status(status)
                upd['status'] = status
            elif is_new:
                raise ValueError(
                    f'todos[{idx}] is a new id "{todo_id}" so status is required.'
                )

            if 'priority' in item:
                priority = str(item.get('priority', 'medium')
                               or 'medium').strip()
                _validate_priority(priority)
                upd['priority'] = priority

            normalized.append(upd)

        return normalized

    def _merge_todos(self, base: List[Dict[str, Any]],
                     updates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """中文学习注释：
        把更新合并到 base 列表，保留原顺序，新 id 追加到末尾。

        关键设计：
        1. base_by_id：转字典便于按 id 查找/更新；
        2. order：保留原列表的顺序（list 转 dict 会丢顺序）；
        3. dict.update：已存在 id 的字段被覆盖（部分更新语义）；
        4. seen 集合：防止 order 中重复 id 导致输出重复条目。

        这种"按 id 合并 + 保序"是 todo list 工具的核心算法。
        """
        base_by_id: Dict[str, Dict[str, Any]] = {
            str(t.get('id')): dict(t)
            for t in (base or []) if isinstance(t, dict) and t.get('id')
        }
        order: List[str] = [
            str(t.get('id')) for t in (base or [])
            if isinstance(t, dict) and t.get('id')
        ]
        for upd in updates or []:
            tid = str(upd.get('id'))
            if tid in base_by_id:
                base_by_id[tid].update(upd)  # 字段级更新：保留 base 中没被覆盖的字段。
            else:
                base_by_id[tid] = dict(upd)
                order.append(tid)
        # Preserve order; drop ids that disappeared due to corruption
        merged_list: List[Dict[str, Any]] = []
        seen = set()
        for tid in order:
            if tid in seen:
                continue
            if tid in base_by_id:
                merged_list.append(base_by_id[tid])
                seen.add(tid)
        return merged_list

    def _render_plan_md_text(self, plan: Dict[str, Any]) -> str:
        """中文学习注释：
        把计划渲染为 Markdown 复选框列表。

        渲染规则：
        - completed 状态用 [x]，其他用 [ ]；
        - 后缀附加 id/status/priority 元信息（用斜体），便于人类调试时定位条目；
        - 空列表显示 "(Empty)" 而非空文件，避免误以为文件损坏。
        """
        todos = plan.get('todos', []) if isinstance(plan, dict) else []
        if not todos:
            return '# Plan\n\n(Empty)\n'
        lines: List[str] = ['# Plan', '']
        for t in todos:
            if not isinstance(t, dict):
                continue
            status = t.get('status', 'pending')
            checkbox = 'x' if status == 'completed' else ' '
            tid = t.get('id', '')
            content = t.get('content', '')
            prio = t.get('priority', 'medium')
            suffix = f'  _(id: {tid}, status: {status}, priority: {prio})_'
            lines.append(f'- [{checkbox}] {content}{suffix}')
        lines.append('')
        return '\n'.join(lines)

    async def todo_write(self,
                         todos: List[Dict[str, Any]],
                         merge: bool = True) -> str:
        """中文学习注释：
        创建/更新 todo 列表的工具入口。

        关键步骤：
        1. file_lock 保证文件并发安全：多 agent 并发 write 时序列化；
        2. merge=True：用 _normalize_todo_updates 校验 + _merge_todos 合并；
        3. merge=False：用 _normalize_todos 全量校验 + 替换；
        4. auto_render_md：保存后自动更新 plan.md 并打印到终端，让人类同步看到变化。

        返回 JSON 字符串：opencode 风格的"工具状态 + 当前列表"，让 LLM 能直接读懂结果。
        """
        paths = self._paths()
        _ensure_dir(self.output_dir)
        _ensure_dir(paths.lock_dir)

        with file_lock(paths.lock_dir, self._plan_filename):
            plan = self._load_plan_locked(paths)
            existing = plan.get('todos', [])
            if merge:
                # For merge=true, allow partial updates for existing ids.
                existing_full = self._normalize_todos(existing)
                existing_ids = {str(t.get('id')) for t in existing_full}
                updates = self._normalize_todo_updates(
                    todos, existing_ids=existing_ids)
                merged = self._merge_todos(existing_full, updates)
                plan['todos'] = self._normalize_todos(merged)  # 合并后再次规范化：确保最终结果通过完整校验。
            else:
                # For merge=false (replace), require full items.
                plan['todos'] = self._normalize_todos(todos)
            self._save_plan_locked(paths, plan)

            if self._auto_render_md:
                md_text = self._render_plan_md_text(plan)
                _write_text(paths.plan_md, md_text)

                render_markdown_todo(
                    paths.plan_md, title='CURRENT PLAN', use_pager=False)  # 终端打印：让 CLI 用户实时看到计划变化。

        # Return a JSON list (opencode-style) so the model can easily read it.
        return _json_dumps({
            'status':
            'ok',
            'plan_path':
            os.path.relpath(paths.plan_json, self.output_dir),  # 相对路径：避免泄露绝对路径，提升日志可读性。
            'todos':
            plan.get('todos', []),
        })

    async def todo_read(self) -> str:
        """中文学习注释：
        读取当前计划。同样在 file_lock 内执行，避免读到正在被写入的中间状态。
        auto_render_md 在这里也触发：让 LLM 主动读计划时也能更新人类视图（双向同步）。
        """
        paths = self._paths()
        _ensure_dir(self.output_dir)
        _ensure_dir(paths.lock_dir)
        with file_lock(paths.lock_dir, self._plan_filename):
            plan = self._load_plan_locked(paths)
            if self._auto_render_md:
                render_markdown_todo(
                    paths.plan_md, title='CURRENT PLAN', use_pager=False)

        return _json_dumps(plan.get('todos', []))

    async def todo_render_md(self, path: Optional[str] = None) -> str:
        """中文学习注释：
        显式渲染 plan.md 工具。

        独立成工具的原因：
        - auto_render_md 关闭时让 LLM 仍能按需触发渲染；
        - 支持自定义输出路径（path 参数）：可用于导出到 README、docs 等位置；
        - 不返回 plan 内容，只返回成功提示（避免重复占用 LLM 上下文）。
        """
        paths = self._paths()
        _ensure_dir(self.output_dir)
        _ensure_dir(paths.lock_dir)
        out_path = paths.plan_md if not path else os.path.join(
            self.output_dir, path)

        with file_lock(paths.lock_dir, self._plan_filename):
            plan = self._load_plan_locked(paths)
            md_text = self._render_plan_md_text(plan)
            _write_text(out_path, md_text)
        return f'OK: rendered plan markdown to {os.path.relpath(out_path, self.output_dir)}'
