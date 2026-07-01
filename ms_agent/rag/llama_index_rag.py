"""
本模块把 llama-index 框架适配为 ms-agent 的 RAG 抽象，提供"嵌入 + 索引 + 检索 + 问答"完整能力。

为什么独立成模块：
- llama-index 是成熟的 RAG 框架，但接口与 ms-agent 自定义抽象不同；
- 通过适配器模式把 llama-index 集成进来，避免重新实现 chunking/embedding/索引等组件；
- 同时保留 ms-agent 的 LLM 抽象（统一 API key、service 等配置），不引入第二套配置。

架构意义：
- 在 ms-agent RAG 体系中位于：RAG（抽象基类）→ LlamaIndexRAG（本模块实现）；
- 与其他 RAG 实现（如向量库直连）并列，由 config.rag.name 选择；
- 内部复用 ms-agent.LLM 实例，让 llama-index 的 query_engine 也走 ms-agent 配置的模型。

关键设计：
- MSCustomLLM 适配器：把 ms-agent.LLM 包装成 llama-index.CustomLLM 接口；
- retrieve_only 模式：仅向量检索，跳过 LLM 调用，节省成本；
- 持久化目录：索引保存到磁盘，避免每次重新构建（embedding 计算成本高）。
"""
import os
import shutil
from typing import Any, List, Optional

from ms_agent.utils import assert_package_exist
from omegaconf import DictConfig

from modelscope import snapshot_download
from ..llm import LLM, Message
from .base import RAG


class LlamaIndexRAG(RAG):
    """LlamaIndexRAG class to implement the RAG of llama-index

    The configuration needed in the config yaml:
        - name: LlamaIndexRAG
        - embedding: An embedding model, required, default `Qwen/Qwen3-Embedding-0.6B`
        - chunk_size: The chunk_size of splitting, default `512`
        - chunk_overlap: The overlap of each chunk, default `50`
        - retrieve_only: retrieve only will stop using the llm, only use embedding model,
            thus, query methods will not be available. Default `False`
        - storage_dir: The directory to store and load index files, default `./llama_index`
        If not retrieve_only, the llm model will be the same with the model configured in the `llm` fields.

     
    LlamaIndexRAG 把 llama-index 框架适配为 ms-agent 的 RAG 抽象。
    设计要点：
    1. 通过 RAG 抽象基类对外暴露 add_documents / retrieve / query 等异步接口；
    2. 内部用 llama-index 的 VectorStoreIndex + SentenceSplitter 完成"切片 + 向量化 + 索引"；
    3. retrieve_only 模式下不接入 LLM，仅作为"嵌入式向量检索器"用，节省 LLM 调用成本；
    4. 通过 MSCustomLLM 适配器，把 ms-agent 的 LLM 抽象桥接到 llama-index 的 CustomLLM 接口，
       从而让 llama-index 的 query_engine 也能复用 ms-agent 配置的模型与参数。

    数据流向：
    Documents → SentenceSplitter → embedding → VectorStoreIndex →
        retrieve / hybrid_search（向量召回 + 可选 BM25）→ RetrieverQueryEngine.query → LLM 生成最终答案
    """

    def __init__(self, config: DictConfig):
        super().__init__(config)

        self._validate_config(config)
        # 读取 RAG 关键参数：嵌入模型、切片大小、重叠、是否仅检索、持久化目录。
        self.embedding_model = getattr(config.rag, 'embedding',
                                       'Qwen/Qwen3-Embedding-0.6B')
        self.llm_model = getattr(config.rag, 'llm', None)
        self.chunk_size = getattr(config.rag, 'chunk_size', 512)
        self.chunk_overlap = getattr(config.rag, 'chunk_overlap', 50)
        self.retrieve_only = getattr(config.rag, 'retrieve_only', False)
        self.storage_dir = getattr(config.rag, 'storage_dir', './llama_index')
        self._validate_requirements()

        self._setup_embedding_model(config)

        from llama_index.core import Settings
        from llama_index.core.node_parser import SentenceSplitter
        # Set node parser
        # SentenceSplitter：按句子级切片，避免在词中间或代码中截断；chunk_overlap 保证上下文连续性。
        Settings.node_parser = SentenceSplitter(
            chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)

        # If retrieve only, don't set LLM
        # 仅检索模式：把 Settings.llm 置 None，llama-index 内部所有需要 LLM 的链路自动跳过。
        if self.retrieve_only:
            Settings.llm = None
        else:
            from llama_index.core.llms import CustomLLM
            from llama_index.core.base.llms.types import LLMMetadata
            from llama_index.core.llms.callbacks import llm_completion_callback
            from llama_index.core.base.llms.types import CompletionResponse
            # 复用 ms-agent 的 LLM 实例（带统一 service/api_key 配置），避免重复鉴权。
            self._llm_instance = LLM.from_config(self.config)

            class MSCustomLLM(CustomLLM):
                """适配器：把 ms-agent 的 LLM 接口套上 llama-index 的 CustomLLM 协议。

                 
                这是经典的 Adapter 设计模式：
                - llama-index 期望对象实现 metadata/complete/stream_complete；
                - ms-agent 的 LLM 暴露 generate(messages, stream)；
                - 通过这个内部类把后者包装成前者，使 llama-index 的所有内部逻辑无缝调用 ms-agent 模型。
                """

                @property
                def metadata(_self) -> LLMMetadata:
                    # 上报模型元数据给 llama-index：context_window 影响 prompt 拼接长度。
                    return LLMMetadata(
                        context_window=65536,  # TODO temp value
                        num_output=4096,
                        model_name=self.config.llm.model,
                    )

                @llm_completion_callback()
                def complete(_self, prompt: str,
                             **kwargs) -> CompletionResponse:
                    # 同步生成路径：单条 user 消息 → ms-agent LLM → 文本响应。
                    message: Message = self._llm_instance.generate(
                        messages=[Message(role='user', content=prompt)],
                        stream=False,
                        **kwargs)
                    return CompletionResponse(text=message.content)

                @llm_completion_callback()
                def stream_complete(_self,
                                    prompt: str,
                                    formatted: bool = False,
                                    **kwargs: Any):
                    # 流式生成：把 ms-agent 的迭代器逐 token 桥接给 llama-index。
                    for message in self._llm_instance.generate(
                            messages=[Message(role='user', content=prompt)],
                            stream=True,
                            **kwargs):
                        yield CompletionResponse(text=message.content)

            # 设置全局 Settings.llm，让 llama-index 的所有 query_engine 默认走该适配器。
            Settings.llm = MSCustomLLM()

        # 索引与查询引擎延迟创建：在 add_documents 之后才真正构造。
        self.index = None
        self.query_engine = None

    def _validate_requirements(self):
        assert_package_exist(
            'llama_index',
            'Please install llama_index to support llama-index-rag:\n'
            '> pip install -U llama-index-core llama-index-embeddings-huggingface '
            'llama-index-llms-openai llama-index-llms-replicate\n')

    def _validate_config(self, config: DictConfig):
        """Validate configuration parameters"""
        if not hasattr(config, 'rag') or not hasattr(config.rag, 'embedding'):
            raise ValueError(
                'Missing rag.embedding parameter in configuration')

        chunk_size = getattr(config.rag, 'chunk_size', 512)
        if chunk_size <= 0:
            raise ValueError('chunk_size must be greater than 0')

    def _setup_embedding_model(self, config: DictConfig):
        """初始化 HuggingFace 风格 embedding 模型。

         
        - 默认从 ModelScope 下载（snapshot_download），避免国内访问 HF 速度慢；
        - use_huggingface=True 时直接走 HF 路径，方便国外用户；
        - 设备固定 cpu：避免 GPU 资源竞争，对小尺寸 embedding 模型已足够。
        """
        from llama_index.core import (Settings)
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        try:
            use_hf = getattr(config, 'use_huggingface', False)
            if not use_hf:
                # 优先 ModelScope：在中国大陆网络下显著更快。
                self.embedding_model = snapshot_download(self.embedding_model)

            Settings.embed_model = HuggingFaceEmbedding(
                model_name=self.embedding_model, device='cpu')

        except Exception as e:
            raise RuntimeError(f'Failed to load embedding model: {e}')

    async def add_documents(self, documents: List[str]):
        """从字符串列表构建/重建索引。

         
        - 当前实现是"全量重建"，每次 add 都重新创建 VectorStoreIndex；
        - 适合小规模知识库；增量场景应使用 self.index.insert(...) 而非重建。
        """
        if not documents:
            raise ValueError('Document list cannot be empty')
        from llama_index.core import (Document, VectorStoreIndex)
        docs = [Document(text=doc) for doc in documents]
        self.index = VectorStoreIndex.from_documents(docs)
        if not self.retrieve_only:
            # 非检索模式：构造 query_engine，使 query() 可用。
            await self._setup_query_engine()

    async def add_documents_from_files(self, file_paths: List[str]):
        """从文件/目录路径列表构建索引。

         
        SimpleDirectoryReader 自动处理多种格式（pdf/md/docx 等），
        是 llama-index 提供的"开箱即用文件读取器"。
        - 文件 → input_files；目录 → input_dir；
        - 把所有读出的 Document 合并后建索引。
        """
        if not file_paths:
            raise ValueError('File path list cannot be empty')

        from llama_index.core import VectorStoreIndex
        from llama_index.core.readers import SimpleDirectoryReader
        documents = []
        for file_path in file_paths:
            if not os.path.exists(file_path):
                raise ValueError(f'File {file_path} does not exist')

            if os.path.isfile(file_path):
                reader = SimpleDirectoryReader(input_files=[file_path])
            else:
                reader = SimpleDirectoryReader(input_dir=file_path)

            docs = reader.load_data()
            documents.extend(docs)

        self.index = VectorStoreIndex.from_documents(documents)

        if not self.retrieve_only:
            await self._setup_query_engine()

    async def _setup_query_engine(self):
        """构造默认 query_engine：top_k=5，response_mode=compact。

         
        compact 模式：把多个召回 chunk 拼接到 prompt 后整体生成答案，
        相对 'tree_summarize' 节省 LLM 调用次数，适合多数 RAG 场景。
        """
        if self.index is None:
            return

        from llama_index.core import Settings
        # Check if LLM is set
        if Settings.llm is None and not self.retrieve_only:
            return

        self.query_engine = self.index.as_query_engine(
            similarity_top_k=5, response_mode='compact')

    async def _retrieve(self,
                        query: str,
                        limit: int = 5,
                        score_threshold: float = 0.0,
                        **filters) -> List[dict]:
        """纯向量召回：仅返回向量相似 chunk，不调用 LLM。

        retrieve_only 模式下的核心实现。
        - VectorIndexRetriever 完成 top-k 相似度检索；
        - score_threshold 过滤低质量召回，避免噪声；
        - 返回的 dict 列表是 ms-agent RAG 抽象的标准格式。
        """
        if self.index is None:
            return []

        if not query.strip():
            return []

        from llama_index.core.retrievers import VectorIndexRetriever
        retriever = VectorIndexRetriever(
            index=self.index, similarity_top_k=limit)

        nodes = retriever.retrieve(query)

        results = []
        for node in nodes:
            if node.score >= score_threshold:
                # 标准化字段：text/score/metadata/node_id 与 hybrid_retriever 输出格式对齐。
                results.append({
                    'text': node.node.text,
                    'score': float(node.score),
                    'metadata': node.node.metadata,
                    'node_id': node.node.node_id
                })

        return results

    async def retrieve(self,
                       query: str,
                       limit: int = 5,
                       score_threshold: float = 0.0,
                       **filters) -> List[dict]:
        """对外检索接口：按是否 retrieve_only 选择路径。

         
        - retrieve_only：直接走 _retrieve，零 LLM 成本；
        - 否则：构造 RetrieverQueryEngine + SimilarityPostprocessor 走带后处理的检索；
          response.source_nodes 即为最终召回，已经经过相似度过滤。
        """
        if self.retrieve_only:
            return await self._retrieve(query, limit, score_threshold,
                                        **filters)

        from llama_index.core import Settings
        from llama_index.core.postprocessor import SimilarityPostprocessor
        from llama_index.core.query_engine import RetrieverQueryEngine
        from llama_index.core.retrievers import VectorIndexRetriever
        if self.index is None or Settings.llm is None:
            return []

        retriever = VectorIndexRetriever(
            index=self.index, similarity_top_k=limit)

        # SimilarityPostprocessor：在生成前把低于 cutoff 的节点过滤掉，避免噪声进 prompt。
        postprocessor = SimilarityPostprocessor(
            similarity_cutoff=score_threshold)

        query_engine = RetrieverQueryEngine(
            retriever=retriever, node_postprocessors=[postprocessor])

        response = query_engine.query(query)

        results = []
        for node in response.source_nodes:
            results.append({
                'text': node.node.text,
                'score': float(node.score),
                'metadata': node.node.metadata,
                'node_id': node.node.node_id
            })

        return results

    async def hybrid_search(self, query: str, top_k: int = 5) -> List[dict]:
        """Hybrid retrieval: Vector retrieval + BM25

        混合检索（Hybrid Retrieval）是经典的"语义 + 关键词"互补方案：
        - 向量检索：召回语义相近但词面不同的内容；
        - BM25：召回精确关键词命中；
        - QueryFusionRetriever 融合两者，兼具语义泛化与术语精确。

        BM25 不可用时降级为纯向量检索，保证可运行性。
        """
        if self.index is None:
            return []

        from llama_index.core.retrievers import VectorIndexRetriever
        # Try to import BM25 related modules
        try:
            from llama_index.retrievers.bm25 import BM25Retriever
            from llama_index.core.retrievers import QueryFusionRetriever
            bm25_available = True
        except ImportError:
            bm25_available = False

        # Vector retriever
        vector_retriever = VectorIndexRetriever(
            index=self.index, similarity_top_k=top_k)

        if not bm25_available:
            # 没有 BM25 依赖：仅用向量召回。
            nodes = vector_retriever.retrieve(query)
        else:
            # Use hybrid retrieval
            try:
                bm25_retriever = BM25Retriever.from_defaults(
                    docstore=self.index.docstore, similarity_top_k=top_k)

                # QueryFusionRetriever：内部对多召回器结果做融合排序（默认 RRF）。
                fusion_retriever = QueryFusionRetriever(
                    retrievers=[vector_retriever, bm25_retriever],
                    similarity_top_k=top_k,
                    num_queries=1)

                nodes = fusion_retriever.retrieve(query)

            except Exception:  # noqa
                # 融合检索失败时静默降级，确保至少有结果返回。
                nodes = vector_retriever.retrieve(query)

        results = []
        for node in nodes:
            results.append({
                'text': node.node.text,
                'score': float(node.score),
                'metadata': node.node.metadata,
                'node_id': node.node.node_id
            })

        return results

    async def query(self, query: str) -> str:
        """RAG 问答入口：调用 query_engine.query 获取自然语言答案。

        - retrieve_only 模式下不应调用本方法，会显式抛错；
        - query_engine 未初始化时同样抛错，提示用户先 add_documents。
        """
        if self.query_engine is None:
            if self.retrieve_only:
                raise ValueError(
                    'Current mode is retrieve only, question answering not supported'
                )
            else:
                raise ValueError(
                    'Query engine not initialized, please add documents and set LLM first'
                )

        try:
            response = self.query_engine.query(query)
            return str(response)
        except Exception as e:
            # 查询失败时返回错误字符串，便于上层把错误展示给用户。
            return f'Query failed, error: {e}'

    async def save_index(self, persist_dir: Optional[str] = None):
        """Save index

         
        把 VectorStoreIndex 持久化到磁盘。
        持久化内容包括 docstore、向量、index_struct 等多个 JSON 文件。
        """
        if self.index is None:
            raise ValueError('No index to save, please add documents first')

        save_dir = persist_dir or self.storage_dir

        os.makedirs(save_dir, exist_ok=True)
        self.index.storage_context.persist(persist_dir=save_dir)

    async def load_index(self, persist_dir: Optional[str] = None):
        """Load index

         
        从持久化目录恢复索引：
        - StorageContext.from_defaults 自动识别 docstore/index_store/vector_store；
        - 加载后必须重建 query_engine（旧引用引用了已失效的索引对象）。
        """
        load_dir = persist_dir or self.storage_dir

        if not os.path.exists(load_dir):
            raise FileNotFoundError(
                f'Index directory does not exist: {load_dir}')

        from llama_index.core import (StorageContext, load_index_from_storage)
        storage_context = StorageContext.from_defaults(persist_dir=load_dir)
        self.index = load_index_from_storage(storage_context)

        # Re-setup query engine
        if not self.retrieve_only:
            await self._setup_query_engine()

    def get_index_info(self) -> dict:
        """Get index information

         
        诊断信息：返回索引状态与关键参数。
        not_initialized 表示未 add_documents，调用方可据此提示用户。
        """
        if self.index is None:
            return {'status': 'not_initialized'}

        doc_count = len(self.index.docstore.docs)
        return {
            'status': 'initialized',
            'document_count': doc_count,
            'retrieve_only': self.retrieve_only,
            'chunk_size': self.chunk_size,
            'chunk_overlap': self.chunk_overlap,
            'embedding_model': self.embedding_model
        }

    async def remove_all_documents(self):
        """Remove all documents from the index

         
        软重置：内存中清空 index/query_engine，并清理磁盘持久化目录。
        ignore_errors=True：避免文件锁/权限问题阻塞流程。
        """
        # Clear the index
        self.index = None

        # Clear the query engine
        self.query_engine = None

        # If storage directory exists, optionally clean it up
        if hasattr(self, 'storage_dir') and os.path.exists(self.storage_dir):
            shutil.rmtree(self.storage_dir, ignore_errors=True)
            os.makedirs(self.storage_dir, exist_ok=True)

    async def clear_storage(self, persist_dir: Optional[str] = None):
        """Clear the persistent storage directory

         
        硬重置：仅清除磁盘持久化目录，不影响内存中的 index/query_engine。
        与 remove_all_documents 形成"内存 vs. 磁盘"两种粒度的清理选项。
        """
        clear_dir = persist_dir or self.storage_dir
        if os.path.exists(clear_dir):
            shutil.rmtree(clear_dir)
            os.makedirs(clear_dir, exist_ok=True)
