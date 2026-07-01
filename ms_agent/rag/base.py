# Copyright (c) ModelScope Contributors. All rights reserved.
from abc import ABC, abstractmethod
from typing import Any, List


class RAG(ABC):
    """The base class for rags

    RAG 是检索增强生成模块的统一抽象。
    它把一个 RAG 系统拆成三个动作：
    1. add_documents：把外部文档加入索引；
    2. retrieve：只返回检索命中的片段；
    3. query：检索后进一步让 LLM 生成回答。

    架构意义：
    LLMAgent 只依赖这个抽象，不依赖 LlamaIndex、FAISS、BM25 或具体向量库。
    因此未来可以把 LlamaIndexRAG 替换为 GraphRAG、ElasticsearchRAG、数据库 RAG，而 Agent 主流程无需改变。
    """

    def __init__(self, config):
        self.config = config  # RAG 的全局配置入口，具体实现通常读取 config.rag 下的 embedding、chunk_size、storage_dir 等字段。

    @abstractmethod
    async def add_documents(self, documents: List[str]) -> bool:
        """Add document to Rag

        Args:
            documents(`List[str]`): The content of the document

        Returns:
            success or not

    
        add_documents() 负责把原始文本转换为可检索索引。
        具体实现一般会完成：chunk 切分 → embedding 编码 → vector/index 构建 → 持久化存储。

        数据流向：
        原始文档字符串列表 → RAG 内部索引结构。
        """
        pass

    @abstractmethod
    async def query(self, query: str) -> str:
        """Search documents

        Args:
            query(`str`): The query to search for
        Returns:
            The query result

    
        query() 是"检索 + 生成"的高级接口。
        与 retrieve() 不同，它通常会调用 query_engine 或 LLM，把检索片段综合成最终自然语言回答。

        在 LLMAgent.do_rag() 中，传统 RAG 路径会直接用 query() 的结果替换用户消息内容。
        """
        pass

    @abstractmethod
    async def retrieve(self,
                       query: str,
                       limit: int = 5,
                       score_threshold: float = 0.7,
                       **filters) -> List[Any]:
        """Retrieve documents

        Args:
            query(`str`): The query to search for
            limit(`int`): The number of documents to return
            score_threshold(`float`): The score threshold
            **filters: Any extra filters

        Returns:
            List of documents

    
        retrieve() 是"只检索、不生成"的低层接口。
        它返回命中的文档片段、分数、metadata 等结构化结果，适合：
        - 外部调用者自己拼 prompt；
        - 前端展示检索证据；
        - 多阶段检索或 rerank 管线。

        limit 控制召回数量，score_threshold 控制最低相关性，filters 预留给 metadata 过滤。
        """
        pass
