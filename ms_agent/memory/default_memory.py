# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import hashlib
import importlib
import os
import re
import traceback
from datetime import datetime
from functools import partial, wraps
from inspect import signature
from typing import Any, Dict, List, Optional, Tuple

import json
import json5
from ms_agent.llm.utils import Message
from ms_agent.memory import Memory
from ms_agent.utils import get_fact_retrieval_prompt
from ms_agent.utils.constants import (DEFAULT_OUTPUT_DIR, DEFAULT_SEARCH_LIMIT,
                                      DEFAULT_USER, get_service_config)
from ms_agent.utils.logger import logger
from omegaconf import DictConfig, OmegaConf


class MemoryMapping:
    """记忆条目的内存映射对象。

    MemoryMapping 把 mem0 中存储的一条记忆与"哪几条对话消息生成它"的来源信息绑定起来。
    重点字段：
    - memory_id：mem0 内部存储 id；
    - value：记忆内容（自然语言摘要）；
    - valid：当前是否生效；history_mode='overwrite' 时回滚旧记忆需要置 False；
    - enable_idxs：哪几个消息块（msg_id）参与生成了这条记忆；
    - disable_idx：让这条记忆失效的 msg_id（回滚定位用）。

    架构意义：
    通过 MemoryMapping 把 mem0 的"无状态记忆"扩展为"可回滚、可追溯"的版本化记忆。
    """
    memory_id: str = None
    memory: str = None
    valid: bool = None
    enable_idxs: List[int] = []
    disable_idx: int = -1

    def __init__(self, memory_id: str, value: str, enable_idxs: int
                 or List[int]):
        self.memory_id = memory_id  # mem0 中的记忆 id，是删除/更新的主键。
        self.value = value  # 实际记忆文本，注入 system prompt 时会作为一行 bullet。
        self.valid = True  # 默认有效：刚创建的记忆参与下次检索。
        if isinstance(enable_idxs, int):
            enable_idxs = [enable_idxs]
        self.enable_idxs = enable_idxs  # 记录哪些消息块产生了它，用于回滚时判断是否应一并失效。

    def udpate_idxs(self, enable_idxs: int or List[int]):
        """追加新的 enable_idxs：当同一条记忆在多个消息块中复用时调用。"""
        if isinstance(enable_idxs, int):
            enable_idxs = [enable_idxs]
        self.enable_idxs.extend(enable_idxs)

    def disable(self, disable_idx: int):
        """把记忆置为失效，并记录是哪个消息块导致的。

    
        典型场景：history_mode='overwrite' 时，新消息块覆盖了旧记忆，
        旧 mapping 被置为 invalid，但保留 disable_idx 便于回滚时判断该不该恢复。
        """
        self.valid = False
        self.disable_idx = disable_idx

    def try_enable(self, expired_disable_idx: int):
        """尝试根据"已失效的消息块"恢复记忆。

    
        当导致记忆失效的消息块本身被删除时，记忆应该恢复——
        相当于"撤销前一次覆盖"。
        """
        if expired_disable_idx == self.disable_idx:
            self.valid = True
            self.disable_idx = -1

    def get(self):
        """获取记忆值，便于下游统一访问。"""
        return self.value

    def to_dict(self) -> Dict:
        """序列化为 dict，用于落盘到 cache_messages.json。"""
        return {
            'memory_id': self.memory_id,
            'value': self.value,
            'valid': self.valid,
            'enable_idxs': self.enable_idxs.copy(
            ),  # Return a copy to prevent external modification
            'disable_idx': self.disable_idx
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'MemoryMapping':
        """从持久化文件反序列化为 MemoryMapping。

    
        兼容旧数据：disable_idx 在新版才有，旧缓存默认 -1。
        """
        instance = cls(
            memory_id=data['memory_id'],
            value=data['value'],
            enable_idxs=data['enable_idxs'])
        instance.valid = data['valid']
        instance.disable_idx = data.get('disable_idx',
                                        -1)  # Compatible with old data
        return instance


class DefaultMemory(Memory):
    """The memory refine tool

    DefaultMemory 是基于 mem0 的长期记忆实现，是 ms-agent 中最复杂的 Memory 子类。
    它做四件事：
    1. 把对话消息按 user 切块，给每块 SHA256 哈希做指纹；
    2. 增量同步：对比新旧消息块，只往 mem0 写"新增/变更"的部分；
    3. 检索：根据当前用户问题从 mem0 中召回相关记忆；
    4. 注入：把召回的记忆贴到 system prompt，让模型在下一轮看到。

    数据流向：
    Messages → split_into_blocks → hash 比对 → add/delete mem0 → search 召回 → inject 到 messages
    """

    def __init__(self, config: DictConfig):
        super().__init__(config)
        memory_config = config.memory.default_memory
        self.user_id: Optional[str] = getattr(memory_config, 'user_id',
                                              DEFAULT_USER)  # 用户标识：mem0 通过它做多用户隔离。
        self.agent_id: Optional[str] = getattr(memory_config, 'agent_id', None)  # 可选 Agent 标识，多 Agent 共享 user_id 时按 agent_id 二级隔离。
        self.run_id: Optional[str] = getattr(memory_config, 'run_id', None)  # 可选 run 标识，按会话/任务进一步隔离记忆。
        self.compress: Optional[bool] = getattr(config, 'compress', True)  # 是否让 mem0 用 LLM 抽事实并压缩记忆。
        self.is_retrieve: Optional[bool] = getattr(config, 'is_retrieve', True)  # 是否启用检索注入；关掉后 run() 会直接返回原 messages。
        self.path: Optional[str] = getattr(
            memory_config, 'path',
            os.path.join(DEFAULT_OUTPUT_DIR, '.default_memory'))  # 持久化目录，cache_messages.json 与 vector store 都落在这里。
        self.history_mode = getattr(memory_config, 'history_mode', 'add')  # 'add' 仅追加；'overwrite' 时新写入会"覆盖"同语义旧记忆。
        self.ignore_roles: List[str] = getattr(memory_config, 'ignore_roles',
                                               ['tool', 'system'])  # 哈希与写入时跳过的消息角色：默认忽略 tool/system 噪声。
        self.ignore_fields: List[str] = getattr(memory_config, 'ignore_fields',
                                                ['reasoning_content'])  # 哈希时忽略的字段，避免易变内容（如 reasoning）影响指纹稳定。
        self.search_limit: int = getattr(memory_config, 'search_limit',
                                         DEFAULT_SEARCH_LIMIT)  # 检索 top_k，控制召回量。
        # Add lock for thread safety in shared usage
        # 跨 Agent 共享场景（SharedMemoryManager）下，多个 Agent 可能并发写入，需异步锁保证一致性。
        self._lock = asyncio.Lock()
        self.memory = self._init_memory_obj()  # 初始化 mem0 实例：包含 embedder/llm/vector_store 三件套。
        self.load_cache()  # 启动时立即加载本地缓存，恢复 max_msg_id / cache_messages / memory_snapshot 三个状态字段。

    async def init_cache_messages(self):
        """启动时把缓存中的消息块同步到 mem0。

    
        load_cache 只恢复内存中的索引数据，但 mem0 后端的向量库需要保证消息真的存在。
        当 cache_messages 非空但 memory_snapshot 为空时，说明这是首次启动或库被外部清空，
        需要把缓存的消息批量重新写入 mem0。
        """
        if len(self.cache_messages) and not len(self.memory_snapshot):
            for id, messages in self.cache_messages.items():
                await self.add_single(messages, msg_id=id)

    def save_cache(self):
        """
        Save self.max_msg_id, self.cache_messages, and self.memory_snapshot to self.path/cache_messages.json

        把三个状态字段持久化为 JSON：
        - max_msg_id：当前最大的消息块 id，用于继续递增；
        - cache_messages：消息块 id → (Message 列表, hash) 字典，用于增量同步比对；
        - memory_snapshot：MemoryMapping 列表，用于回滚和失效追踪。
        """
        cache_file = os.path.join(self.path, 'cache_messages.json')

        os.makedirs(self.path, exist_ok=True)

        data = {
            'max_msg_id': self.max_msg_id,
            'cache_messages': {
                # str(k) 序列化避免 JSON 中 dict key 必须是字符串导致的兼容问题。
                str(k): ([msg.to_dict() for msg in msg_list], _hash)
                for k, (msg_list, _hash) in self.cache_messages.items()
            },
            'memory_snapshot': [mm.to_dict() for mm in self.memory_snapshot]
        }

        with open(cache_file, 'w', encoding='utf-8') as f:
            json5.dump(data, f, indent=2, ensure_ascii=False)

    def load_cache(self):
        """
        Load data from self.path/cache_messages.json into self.max_msg_id, self.cache_messages, and self.memory_snapshot

        启动恢复策略：
        - 文件不存在 → 三个状态字段初始化为空；
        - 文件存在但解析失败 → 警告并回退到空状态，避免半残数据破坏后续逻辑；
        - 成功解析 → 把 dict 数据反序列化为 Message / MemoryMapping 对象。
        """
        cache_file = os.path.join(self.path, 'cache_messages.json')

        if not os.path.exists(cache_file):
            self.max_msg_id = -1
            self.cache_messages = {}
            self.memory_snapshot = []
            return

        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                data = json5.load(f)

            self.max_msg_id = data.get('max_msg_id', -1)

            # 反序列化 cache_messages：把每条消息字典还原为 Message 对象。
            cache_messages = {}
            raw_cache_msgs = data.get('cache_messages', {})
            for k, (msg_list, timestamp) in raw_cache_msgs.items():
                msg_objs = [Message(**msg_dict) for msg_dict in msg_list]
                cache_messages[int(k)] = (msg_objs, timestamp)
            self.cache_messages = cache_messages

            # 反序列化 memory_snapshot：MemoryMapping 列表恢复 valid/disable_idx 等状态。
            self.memory_snapshot = [
                MemoryMapping.from_dict(d)
                for d in data.get('memory_snapshot', [])
            ]

        except (json.JSONDecodeError, KeyError, Exception) as e:
            # 容错：缓存损坏不应让 Agent 启动失败。
            logger.warning(f'Failed to load cache: {e}')
            self.max_msg_id = -1
            self.cache_messages = {}
            self.memory_snapshot = []

    def _delete_single(self, msg_id: int):
        """删除某个消息块对应的所有记忆条目。
        当对话回滚（用户修改历史消息或重置）时，需要把"由该消息块产生的记忆"删掉。
        逻辑要点：
        1. 从 cache_messages 中移除指定 msg_id；
        2. 遍历 memory_snapshot：
           - 若该记忆是被某 msg_id 标记为失效的，且当前 msg_id 即为失效来源，触发 try_enable 恢复；
           - 若 msg_id 在 enable_idxs 中：要么从来源列表移除（仍被其它块支撑），要么 mem0.delete 真删；
        3. 同步刷新 max_msg_id，保证 id 单调递增不出错。
        """
        messages_to_delete = self.cache_messages.get(msg_id, None)
        if messages_to_delete is None:
            return
        self.cache_messages.pop(msg_id, None)
        if msg_id == self.max_msg_id:
            # 当前删除的是最大块：把 max_msg_id 重新调整到剩余最大值。
            self.max_msg_id = max(self.cache_messages.keys())

        idx = 0
        while idx < len(self.memory_snapshot):

            enable_ids = self.memory_snapshot[idx].enable_idxs
            disable_id = self.memory_snapshot[idx].disable_idx
            if msg_id == disable_id:
                # 让记忆失效的源消息块本身被删除：尝试把记忆恢复有效，并把记忆重新写回 mem0 向量库。
                self.memory_snapshot[idx].try_enable(msg_id)
                metadata = {'user_id': self.user_id}
                if self.agent_id:
                    metadata['agent_id'] = self.agent_id
                if self.run_id:
                    metadata['run_id'] = self.run_id
                try:
                    self.memory._create_memory(
                        data=self.memory_snapshot[idx].value,
                        existing_embeddings={},
                        metadata=metadata)
                except Exception as e:
                    logger.warning(f'Failed to recover memory: {e}')
            if msg_id in enable_ids:
                # 当前记忆是由该消息块产生的之一：
                # - 多源支撑时仅从来源列表移除；
                # - 仅此一源时彻底从 mem0 删除并从 snapshot 中弹出。
                if len(enable_ids) > 1:
                    self.memory_snapshot[idx].enable_idxs.remove(msg_id)
                else:
                    self.memory.delete(self.memory_snapshot[idx].memory_id)
                    self.memory_snapshot.pop(idx)
                    idx -= 1  # After pop, the next item becomes the current idx

            idx += 1

    async def add_single(self,
                         messages: List[Message],
                         user_id: Optional[int] = None,
                         agent_id: Optional[int] = None,
                         run_id: Optional[int] = None,
                         memory_type: Optional[str] = None,
                         msg_id: Optional[int] = None) -> None:
        """把一个消息块写入 mem0，并更新本地缓存与 snapshot。

        关键路径：
        1. Message → dict（mem0 接口接受字典）；
        2. 在 _lock 保护下递增 msg_id 并落入 cache_messages；
        3. 调用 mem0.add 让其抽事实并存储；
        4. 若 history_mode='overwrite'：与 mem0 实际状态对比，更新 memory_snapshot 中的 valid 标志。
        """
        messages_dict = []
        for message in messages:
            if isinstance(message, Message):
                messages_dict.append(message.to_dict_clean())
            else:
                messages_dict.append(message)
        async with self._lock:
            # 给消息块分配单调递增的 msg_id，作为后续比对/回滚的主键。
            if msg_id is None:
                self.max_msg_id += 1
                msg_id = self.max_msg_id
            else:
                self.max_msg_id = max(msg_id, self.max_msg_id)
            self.cache_messages[msg_id] = messages, self._hash_block(messages)

            try:
                # 实际写入 mem0：mem0 内部会用 LLM 抽事实并保存到向量库。
                self.memory.add(
                    messages_dict,
                    user_id=user_id or self.user_id,
                    agent_id=agent_id or self.agent_id,
                    run_id=run_id or self.run_id,
                    memory_type=memory_type)
                logger.info('Add memory success.')
            except Exception as e:
                # mem0 写入失败仅警告：避免影响主对话流程。
                logger.warning(f'Failed to add memory: {e}')

            if self.history_mode == 'overwrite':
                # 覆盖模式下需要"对账"：拉取 mem0 当前所有记忆，与本地 snapshot 对比并标记差异。
                res = self.memory.get_all(
                    user_id=user_id or self.user_id,
                    agent_id=agent_id or self.agent_id,
                    run_id=run_id or self.run_id)  # sorted
                res = [(item['id'], item['memory']) for item in res['results']]
                if len(res):
                    logger.info('All memory info:')
                for item in res:
                    logger.info(item[1])
                valids = []
                unmatched = []
                for id, memory in res:
                    matched = False
                    for item in self.memory_snapshot:
                        if id == item.memory_id:
                            if item.value == memory and item.valid:
                                # 本地 snapshot 与 mem0 一致，标记仍然 valid。
                                matched = True
                                valids.append(id)
                                break
                            else:
                                if item.valid:
                                    # 同 id 但内容不同：mem0 中已被覆盖更新，本地 snapshot 需置为失效。
                                    item.disable(msg_id)
                    if not matched:
                        # mem0 中存在但本地 snapshot 没有：典型为新插入的记忆。
                        unmatched.append((id, memory))
                for item in self.memory_snapshot:
                    # snapshot 中存在但 mem0 已不再返回：标记失效。
                    if item.memory_id not in valids:
                        item.disable(msg_id)
                for (id, memory) in unmatched:
                    # 把新增记忆登记到 snapshot，并绑定来源消息块。
                    m = MemoryMapping(
                        memory_id=id, value=memory, enable_idxs=msg_id)
                    self.memory_snapshot.append(m)

    def search(self,
               query: str,
               meta_infos: List[Dict[str, Any]] = None) -> List[str]:
        """
        Search for relevant memories based on a query string and optional metadata filters.

        This method performs one or more searches against the internal memory store using
        provided metadata constraints (e.g., user_id, agent_id, run_id). Each entry in
        `meta_infos` defines a separate search context. If `meta_infos` is not provided,
        a default search is performed using the instance's attributes.

        Args:
            query (str): The input query string used for semantic or keyword-based retrieval.
            meta_infos (List[Dict[str, Any]], optional):
                A list of dictionaries specifying metadata filters for each search request.
                Each dictionary may include:
                    - user_id (str, optional): Filter memories by user ID.
                    - agent_id (str, optional): Filter memories by agent ID.
                    - run_id (str, optional): Filter memories by session/run ID.
                    - limit (int, optional): Maximum number of results to return per search.
                If None, a single default search is performed using instance-level values.

        Returns:
            List[str]: A flattened list of memory content strings from all search results.
                       Each string represents a relevant memory entry.

        Note:
            - For any missing field in a meta_info dict, the instance's corresponding attribute
              (self.user_id, self.agent_id, etc.) is used as fallback.

    
        search 支持"多上下文检索"：一次性从多个 (user_id, agent_id, run_id) 维度并行召回，
        返回结果合并为字符串列表。

        典型用例：
        - 单 Agent 模式：直接用实例上的 user_id 检索；
        - 多 Agent 协作：传入多个 meta_info 字典，例如同时检索"用户级 + 项目级 + 任务级"记忆。
        """
        if meta_infos is None:
            # 未指定 meta_infos 时使用实例字段构造单次默认检索。
            meta_infos = [{
                'user_id': self.user_id,
                'agent_id': self.agent_id,
                'run_id': self.run_id,
                'limit': self.search_limit,
            }]
        memories = []
        for meta_info in meta_infos:
            user_id = meta_info.get('user_id', None)
            agent_id = meta_info.get('agent_id', None)
            run_id = meta_info.get('run_id', None)
            limit = meta_info.get('limit', self.search_limit)
            relevant_memories = self.memory.search(
                query,
                user_id=user_id or self.user_id,
                agent_id=agent_id or self.agent_id,
                run_id=run_id or self.run_id,
                limit=limit)
            # 把每次检索的结果展平加入总列表，调用方拿到的是纯字符串列表。
            memories.extend(
                [entry['memory'] for entry in relevant_memories['results']])
        return memories

    def _split_into_blocks(self,
                           messages: List[Message]) -> List[List[Message]]:
        """
        Split messages into blocks where each block starts with a 'user' message
        and includes all following non-user messages until the next 'user' (exclusive).

        The very first messages before the first 'user' (e.g., system) are attached to the first user block.
        If no user message exists, all messages go into one block.

        以 user 消息为锚点切块，每块形如：
            [user, assistant, tool, assistant, ...]
        这样每个 block 表示"一轮对话"，是 mem0 抽事实的最小单元。

        边界处理：
        - 起始的 system 消息附加到第一个 user 块；
        - 没有 user 消息则全部归入一个块，避免空列表。
        """
        if not messages:
            return []

        blocks: List[List[Message]] = []
        current_block: List[Message] = []

        # 通过 have_user 标志区分"还没遇到任何 user"和"已经遇到过 user"两个阶段。
        have_user = False
        for msg in messages:
            if msg.role != 'user':
                current_block.append(msg)
            else:
                if have_user:
                    # 已经有过 user 消息：当前 user 视为新块起点，先把旧块封存。
                    blocks.append(current_block)
                    current_block = [msg]
                else:
                    # 第一次遇到 user：把它附加到包含 system 的首块尾部。
                    current_block.append(msg)
                    have_user = True

        if current_block:
            blocks.append(current_block)

        return blocks

    def _hash_block(self, block: List[Message]) -> str:
        """Compute sha256 hash of a message block for comparison

        用 SHA256 对消息块做"内容指纹"，目的是：
        - 快速判断块内容是否变化，减少不必要的 mem0 写入；
        - 仅纳入 allow_role / allow_fields，剔除 ignore_roles 与 ignore_fields，
          保证 reasoning_content 等易变字段不会污染指纹。
        """
        data = [message.to_dict_clean() for message in block]
        # allow_role 由"全角色集合 - ignore_roles"得到，确保只比较稳定角色。
        allow_role = ['user', 'system', 'assistant', 'tool']
        allow_role = [
            role for role in allow_role if role not in self.ignore_roles
        ]
        # allow_fields 同理：只比较 content/role/tool_calls/reasoning_content 中未被忽略的字段。
        allow_fields = ['reasoning_content', 'content', 'tool_calls', 'role']
        allow_fields = [
            field for field in allow_fields if field not in self.ignore_fields
        ]

        data = [{
            field: value
            for field, value in msg.items() if field in allow_fields
        } for msg in data if msg['role'] in allow_role]

        block_data = json5.dumps(data)
        return hashlib.sha256(block_data.encode('utf-8')).hexdigest()

    def _analyze_messages(
            self,
            messages: List[Message]) -> Tuple[List[List[Message]], List[int]]:
        """
        Analyze incoming messages against cache.

        Returns:
            should_add_messages: blocks to add (not in cache or hash changed)
            should_delete: list of msg_id to delete (in cache but not in new blocks)

    
        增量同步算法核心：
        1. 把新输入消息切块、计算每块哈希；
        2. 与 cache_messages 中已有块按位置逐一比对；
        3. 第一处不一致点 first_unmatched_idx 之后的所有新块视为"待新增"；
        4. cache 中相同位置之后的所有旧块视为"待删除"。

        类比：
        这相当于"基于内容寻址的版本控制"，避免对话被回滚后仍向 mem0 累计无效记忆。
        """
        new_blocks = self._split_into_blocks(messages)
        # 排序保证比对稳定，配合单调递增 msg_id 形成天然顺序。
        self.cache_messages = dict(sorted(self.cache_messages.items()))
        cache_messages = [(key, value)
                          for key, value in self.cache_messages.items()]

        first_unmatched_idx = -1

        for idx in range(len(new_blocks)):
            block_hash = self._hash_block(new_blocks[idx])

            # 同位置且哈希一致 → 该块未变化；继续比对下一块。
            if idx < len(cache_messages) and str(block_hash) == str(
                    cache_messages[idx][1][1]):
                continue

            # 第一处不一致：从这里开始全部视为新块。
            first_unmatched_idx = idx
            break

        # 若所有 new_blocks 都与 cache 对应位置一致：
        # - 没有需要新增的块；
        # - 但 cache 中可能有"多余尾部"，需要删除。
        if first_unmatched_idx == -1:
            should_add_messages = []
            should_delete = [
                item[0] for item in cache_messages[len(new_blocks):]
            ]
            return should_add_messages, should_delete

        # 出现不一致：把不一致点起的新块全部视为新增，cache 中同位置起的全部视为删除。
        should_add_messages = new_blocks[first_unmatched_idx:]
        should_delete = [
            item[0] for item in cache_messages[first_unmatched_idx:]
        ]

        return should_add_messages, should_delete

    def _get_user_message(self, block: List[Message]) -> Optional[Message]:
        """Helper: get the user message from a block, if exists

        在一个块中找到 user 消息（每块只有一条 user）。
        当前实现并未在主路径中调用，预留给后续 prompt 拼接或事实抽取扩展使用。
        """
        for msg in block:
            if msg.role == 'user':
                return msg
        return None

    async def add(
        self,
        messages: List[Message],
        user_id: Optional[List[str]] = None,
        agent_id: Optional[List[str]] = None,
        run_id: Optional[List[str]] = None,
        memory_type: Optional[List[str]] = None,
    ) -> None:
        """对外暴露的批量增量写入入口。

        数据流向：
        messages → _analyze_messages → (should_add_messages, should_delete)
            ↓                              ↓
        逐块 add_single                 history_mode='overwrite' 时逐 id 删除
            ↓
        save_cache() 落盘

        history_mode 策略：
        - 'add'：仅追加，新块走 add_single，旧块即使应删也保留；
        - 'overwrite'：先删除应删块，再写入新块，保证记忆与对话状态一致。
        """
        should_add_messages, should_delete = self._analyze_messages(messages)

        if should_delete:
            if self.history_mode == 'overwrite':
                # 覆盖模式下逐个删除冗余消息块对应的记忆。
                for msg_id in should_delete:
                    self._delete_single(msg_id=msg_id)
                # 删除完成后再次拉取 mem0 最新状态以打日志，便于调试回滚是否成功。
                res = self.memory.get_all(
                    user_id=user_id or self.user_id,
                    agent_id=agent_id or self.agent_id,
                    run_id=run_id or self.run_id)  # sorted
                res = [(item['id'], item['memory']) for item in res['results']]
                logger.info('Roll back success. All memory info:')
                for item in res:
                    logger.info(item[1])
        if should_add_messages:
            for messages in should_add_messages:
                # parse_messages 过滤掉 ignore_roles，确保只对相关角色做事实抽取。
                messages = self.parse_messages(messages)
                await self.add_single(
                    messages,
                    user_id=user_id,
                    agent_id=agent_id,
                    run_id=run_id,
                    memory_type=memory_type)
        # 任何变化都要立即落盘，避免进程崩溃后丢失同步状态。
        self.save_cache()

    def parse_messages(self, messages: List[Message]) -> List[Message]:
        """对消息块做角色过滤，决定哪些消息会进入 mem0。

        过滤规则：
        - user 消息总是保留（事实抽取的主要来源）；
        - system 仅在不在 ignore_roles 时保留；
        - assistant 必须有 content 才保留（避免空回复污染记忆）；
        - tool 仅在不在 ignore_roles 时保留。

        默认 ignore_roles=['tool', 'system']，因此通常只把 user/assistant 写入。
        """
        new_messages = []
        for msg in messages:
            role = getattr(msg, 'role', None)
            content = getattr(msg, 'content', None)

            if 'system' not in self.ignore_roles and role == 'system':
                new_messages.append(msg)
            if role == 'user':
                new_messages.append(msg)
            if 'assistant' not in self.ignore_roles and role == 'assistant' and content is not None:
                new_messages.append(msg)
            if 'tool' not in self.ignore_roles and role == 'tool':
                new_messages.append(msg)

        return new_messages

    def delete(self,
               user_id: Optional[str] = None,
               agent_id: Optional[str] = None,
               run_id: Optional[str] = None,
               memory_ids: Optional[List[str]] = None) -> Tuple[bool, str]:
        """删除指定记忆。

    
        两种模式：
        - memory_ids 为 None：清空 (user_id, agent_id, run_id) 维度下所有记忆；
        - 给定 memory_ids 列表：逐个删除并收集失败原因。

        返回 (success, msg)：success=False 时 msg 为 JSON 序列化的失败明细。
        """
        failed = {}
        if memory_ids is None:
            try:
                self.memory.delete_all(
                    user_id=user_id, agent_id=agent_id, run_id=run_id)
                return True, ''
            except Exception as e:
                return False, str(e) + '\n' + traceback.format_exc()
        for memory_id in memory_ids:
            try:
                self.memory.delete(memory_id=memory_id)
            except IndexError:
                # mem0 内部用 IndexError 表示记忆不存在；显式区分以提供更友好提示。
                failed[
                    memory_id] = 'This memory_id does not exist in the database.\n' + traceback.format_exc(
                    )  # noqa
            except Exception as e:
                failed[memory_id] = str(e) + '\n' + traceback.format_exc()
        if failed:
            return False, json.dumps(failed)
        else:
            return True, ''

    def get_all(self,
                user_id: Optional[str] = None,
                agent_id: Optional[str] = None,
                run_id: Optional[str] = None):
        """读取指定维度下所有记忆，失败时返回空列表，避免抛错影响主对话流程。"""
        try:
            res = self.memory.get_all(
                user_id=user_id or self.user_id,
                agent_id=agent_id,
                run_id=run_id)
            return res['results']
        except Exception:
            return []

    def _get_latest_user_message(self,
                                 messages: List[Message]) -> Optional[str]:
        """Get the latest user message content.

    
        从 messages 反向找第一条 user 消息的 content；
        run() 用它作为检索 query 的源——总是用"用户最新一句话"召回相关记忆。
        """
        for message in reversed(messages):
            if message.role == 'user' and hasattr(message, 'content'):
                return message.content
        return None

    def _inject_memories_into_messages(self, messages: List[Message],
                                       memories: List[str],
                                       keep_details) -> List[Message]:
        """Inject relevant memories into the system message.

    
        将检索到的 memories 注入到 system prompt 末尾，并可选地丢弃部分历史消息。

        三种分支：
        1. 已有 system 消息：直接拼接 memories 到 system content；
        2. 没有 system：合成最小可用 system（含通用回答指令 + memories）；
        3. keep_details=False：用 _analyze_messages 找出"已落入记忆的轮次"，把它们的原始消息从 messages 中剥离，仅靠 memory 摘要表达，
           大幅降低长对话的 token 占用。
        """
        memories_str = 'User Memories:\n' + '\n'.join(f'- {memory}'
                                                      for memory in memories)
        # Remove the messages section corresponding to memory, and add the related memory_str information

        if getattr(messages[0], 'role') == 'system':
            # 分支 1：把记忆作为 system prompt 的补充，模型在每轮都能看到。
            system_prompt = getattr(
                messages[0], 'content') + f'\nUser Memories: {memories_str}'
            remain_idx = 1
        else:
            # 分支 2：没有 system 时合成一个，避免 messages 缺少系统指令。
            system_prompt = f'\nYou are a helpful assistant. Answer the question based on query and memories.\n' \
                            f'User Memories: {memories_str}'
            remain_idx = 0
        if not keep_details:
            # 分支 3：把已沉淀进 mem0 的旧消息块裁掉，节省 token。
            should_add_messages, should_delete = self._analyze_messages(
                messages)
            remain_idx = max(
                remain_idx,
                len(messages)
                - sum([len(block) for block in should_add_messages]))

        new_messages = [Message(role='system', content=system_prompt)
                        ] + messages[remain_idx:]
        return new_messages

    async def run(
        self,
        messages: List[Message],
        meta_infos: List[Dict[str, Any]] = None,
        keep_details: bool = True,
    ):
        """Memory 协议入口：检索相关记忆并注入到消息序列。

    
        是 LLMAgent.condense_memory 调用的统一接口。
        - is_retrieve=False 时直接返回原 messages，便于按配置关闭注入；
        - 没有 user 消息时也直接返回，避免空 query 检索；
        - search 异常时降级为空列表，绝不让记忆故障打断对话。
        """
        if not self.is_retrieve:
            return messages

        query = self._get_latest_user_message(messages)
        if not query:
            return messages
        async with self._lock:
            try:
                memories = self.search(query, meta_infos)
            except Exception as search_error:
                logger.warning(f'Failed to search memories: {search_error}')
                memories = []
            if memories:
                messages = self._inject_memories_into_messages(
                    messages, memories, keep_details)
            return messages

    def _init_memory_obj(self):
        """初始化底层 mem0.Memory 实例。

        这是 DefaultMemory 与外部 mem0 框架的"适配器"。
        步骤：
        1. import mem0 并 monkey-patch 掉 telemetry capture；
        2. 构造 embedder 配置（默认 ModelScope/DashScope OpenAI 兼容接口）；
        3. 构造 LLM 配置（用于 mem0 内部抽事实/写入摘要）；
        4. 构造 vector_store 配置（默认 qdrant on_disk）；
        5. 把所有配置传给 mem0.Memory.from_config 创建实例；失败时返回 None 而不抛错。

        参数对齐：
        - 优先使用 config.memory.default_memory.embedder/vector_store 中的字段；
        - 缺省时回退到环境变量 + 默认值。
        """
        try:
            import mem0
        except ImportError as e:
            logger.error(
                f'Failed to import mem0: {e}. Please install mem0ai package via `pip install mem0ai`.'
            )
            raise

        # 静默 mem0 的遥测埋点：避免不必要的网络请求与隐私担忧。
        capture_event_origin = mem0.memory.main.capture_event

        @wraps(capture_event_origin)
        def patched_capture_event(event_name,
                                  memory_instance,
                                  additional_data=None):
            pass

        mem0.memory.main.capture_event = partial(patched_capture_event, )

        # ---------- embedding 配置 ----------
        embedder = None
        embedder_config = getattr(self.config.memory.default_memory,
                                  'embedder', OmegaConf.create({}))
        service = getattr(embedder_config, 'service', 'modelscope')
        api_key = getattr(embedder_config, 'api_key', None)
        emb_model = getattr(embedder_config, 'model',
                            'Qwen/Qwen3-Embedding-8B')
        embedding_dims = getattr(embedder_config, 'embedding_dims',
                                 None)  # for vector store config

        if self.is_retrieve:
            # 仅在启用检索时配置 embedder；纯写入模式可以省略以节省资源。
            embedder = OmegaConf.create({
                'provider': 'openai',
                'config': {
                    'api_key': api_key
                    or os.getenv(f'{service.upper()}_API_KEY'),
                    'openai_base_url': get_service_config(service).base_url,
                    'model': emb_model,
                    'embedding_dims': embedding_dims
                }
            })

        # ---------- LLM 配置 ----------
        # 用于 mem0 抽取事实、生成自然语言摘要；compress=False 时跳过初始化以节省 API 配额。
        llm = None
        if self.compress:
            llm_config = getattr(self.config, 'llm', None)
            if llm_config is not None:
                service = getattr(llm_config, 'service', 'modelscope')
                llm_model = getattr(llm_config, 'model',
                                    'Qwen/Qwen3-Coder-30B-A3B-Instruct')
                api_key = getattr(llm_config, f'{service}_api_key', None)
                openai_base_url = getattr(llm_config, f'{service}_base_url',
                                          None)
                gen_cfg = getattr(self.config, 'generation_config', None)
                max_tokens = getattr(gen_cfg, 'max_tokens', None)

                llm = {
                    'provider': 'openai',
                    'config': {
                        'model':
                        llm_model,
                        'api_key':
                        api_key or os.getenv(f'{service.upper()}_API_KEY'),
                        'openai_base_url':
                        openai_base_url
                        or get_service_config(service).base_url,
                    }
                }
                if max_tokens is not None:
                    llm['config']['max_tokens'] = max_tokens

        # ---------- vector_store 配置 ----------
        def sanitize_database_name(ori_name: str,
                                   default_name: str = 'default') -> str:
            """规范化向量库名称，避免特殊字符触发后端校验失败。

        
            - 仅保留字母数字下划线；
            - 合并连续下划线；
            - 数字开头加前缀 col_，因为某些向量库要求名称首字符不是数字。
            """
            if not ori_name or not isinstance(ori_name, str):
                return default_name
            sanitized = re.sub(r'[^a-zA-Z0-9_]', '_', ori_name)
            sanitized = re.sub(r'_+', '_', sanitized)
            sanitized = sanitized.strip('_')
            if not sanitized:
                return default_name
            if sanitized[0].isdigit():
                sanitized = f'col_{sanitized}'
            return sanitized

        vector_store_config = getattr(self.config.memory.default_memory,
                                      'vector_store', OmegaConf.create({}))
        vector_store_provider = getattr(vector_store_config, 'service',
                                        'qdrant')
        on_disk = getattr(vector_store_config, 'on_disk', True)
        path = getattr(vector_store_config, 'path', self.path)
        db_name = getattr(vector_store_config, 'db_name', None)
        url = getattr(vector_store_config, 'url', None)
        token = getattr(vector_store_config, 'token', None)
        collection_name = getattr(vector_store_config, 'collection_name', path)

        db_name = sanitize_database_name(db_name) if db_name else None
        collection_name = sanitize_database_name(
            collection_name) if collection_name else None

        # 通过反射检查目标向量库类的构造参数，避免传入不识别的字段触发报错。
        from mem0.memory.main import VectorStoreFactory
        class_type = VectorStoreFactory.provider_to_class.get(
            vector_store_provider)
        if class_type:
            module_path, class_name = class_type.rsplit('.', 1)
            module = importlib.import_module(module_path)
            vector_store_class = getattr(module, class_name)
            parameters = signature(vector_store_class.__init__).parameters

            config_raw = {
                'path': path,
                'on_disk': on_disk,
                'collection_name': collection_name,
                'url': url,
                'token': token,
                'db_name': db_name,
                'embedding_model_dims': embedding_dims
            }
            # 过滤掉 None 与目标类不接受的字段，得到最小可用配置。
            config_format = {
                key: value
                for key, value in config_raw.items()
                if value and key in parameters
            }
            vector_store = {
                'provider': vector_store_provider,
                'config': config_format
            }
        else:
            vector_store = {}

        mem0_config = {'is_infer': self.compress, 'vector_store': vector_store}
        if embedder:
            mem0_config['embedder'] = embedder
        if llm:
            mem0_config['llm'] = llm
        logger.info(f'Memory config: {mem0_config}')
        # Prompt content is too long, default logging reduces readability
        # 自定义事实抽取 prompt：允许业务方覆盖默认抽取风格，并自动追加当前日期作为时间锚点。
        custom_fact_extraction_prompt = getattr(
            self.config.memory.default_memory, 'fact_retrieval_prompt',
            getattr(self.config.memory.default_memory,
                    'custom_fact_extraction_prompt', None))
        if custom_fact_extraction_prompt is not None:
            mem0_config['custom_fact_extraction_prompt'] = (
                custom_fact_extraction_prompt
                + f'Today\'s date is {datetime.now().strftime("%Y-%m-%d")}.')
        try:
            memory = mem0.Memory.from_config(mem0_config)
            memory._telemetry_vector_store = None
        except Exception as e:
            logger.error(f'Failed to initialize Mem0 memory: {e}')
            # Don't raise here, just log and continue without memory
            # 关键设计：mem0 初始化失败不应阻止 Agent 运行，只是记忆功能不可用。
            memory = None
        return memory
