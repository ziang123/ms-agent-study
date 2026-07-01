"""
中文学习注释（模块概览）：
本模块实现"零依赖混合检索器"，结合 FAISS 稠密向量检索与自实现 BM25 稀疏检索。

为什么独立成模块：
- LlamaIndexRAG 依赖大型框架，对接复杂；本模块只用 faiss + numpy + transformers，更轻量；
- 自实现 BM25 而非依赖 rank_bm25：可定制（如分词器替换）、可学习算法本身、零额外依赖；
- 提供"两路融合"能力：稠密召回（语义相似）+ 稀疏召回（关键词匹配），互补提升召回率。

架构意义：
- 在 ms-agent 检索体系中位于：retriever 层，可被 RAG/搜索/摘要等模块按需使用；
- 是"轻量级备选"——当用户不想引入 llama-index 时的简化方案；
- BM25Retriever 单独可用，HybridRetriever 在其上叠加向量检索。

关键设计：
- L2 归一化向量 + IndexFlatIP：内积等价于余弦相似度，简化实现；
- Z-score 归一化 + alpha 加权融合：把 dense 和 sparse 两路得分对齐到同尺度；
- 环境变量限制线程数：避免 faiss/transformers 在并发场景争抢 CPU。
"""
import asyncio
import math
import os
import threading
from typing import List, Tuple

import faiss
import numpy as np
from ms_agent.utils.tokenizer_util import TokenizerUtil
# hybrid_retriever 是 ms-agent 内置的"零依赖混合检索器"，与 LlamaIndexRAG 形成互补：
# - LlamaIndexRAG 依赖 llama-index 框架，功能完备但接入成本高；
# - HybridRetriever 直接基于 faiss + 自实现 BM25，轻量、可控、易于嵌入业务流。
# 检索原理：
# 1. Dense（FAISS）：用 SentenceTransformer 把文本编码为 L2 归一化向量，IndexFlatIP 内积 = 余弦相似度；
# 2. Sparse（BM25）：基于词频和文档长度的经典稀疏检索；
# 3. Z-score 归一化两路得分，按 alpha 加权融合后用 Sigmoid 映射到 [0,1]。
# 限制线程数：避免 faiss/transformers 在多 worker 环境下争抢 CPU。
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

class BM25Retriever:
    """
    Sparse retriever based on BM25 algorithm.

    BM25 公式核心：
        score(D, Q) = Σ IDF(qi) * (f(qi,D) * (k1+1)) / (f(qi,D) + k1*(1 - b + b*|D|/avgdl))
    - k1 控制词频饱和度（默认 1.5）
    - b 控制文档长度归一化强度（默认 0.75）
    - IDF 用 +0.5 平滑公式以避免边界问题。

    自实现而非依赖 rank_bm25：去依赖、可定制、便于学习算法本身。
    """

    def __init__(self,
                 tokenized_corpus: List[List[str]],
                 k1: float = 1.5,
                 b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(tokenized_corpus)
        self.tokenized_corpus = tokenized_corpus

        self.avgdl = 0  # 全局平均文档长度，用于 BM25 长度归一化。
        self.idf = {}  # token → IDF 分数。
        self.doc_len = []  # 每篇文档的长度。
        self.doc_term_freqs = []  # 每篇文档的词频字典。
        self._initialize(self.tokenized_corpus)

    def _initialize(self, tokenized_corpus: List[List[str]]):
        """Calculate IDF and average document length.

 
        预计算阶段做三件事：
        1. 累计文档长度，得到 avgdl；
        2. 统计每个 token 的 document frequency；
        3. 把 df 转成平滑后的 IDF；
        4. 缓存每篇文档的词频，避免每次评分都重新统计。
        """
        total_length = 0
        doc_count = len(tokenized_corpus)

        for doc_tokens in tokenized_corpus:
            length = len(doc_tokens)
            self.doc_len.append(length)
            total_length += length

            unique_tokens = set(doc_tokens)
            for token in unique_tokens:
                # 这里 idf 暂存的是 document frequency，下面再转 IDF 分数。
                self.idf[token] = self.idf.get(token, 0) + 1

        self.avgdl = total_length / doc_count if doc_count > 0 else 0

        for word, freq in self.idf.items():
            # 经典 BM25 IDF 平滑：log((N - df + 0.5) / (df + 0.5) + 1)，避免负值。
            self.idf[word] = math.log((self.corpus_size - freq + 0.5)
                                      / (freq + 0.5) + 1)

        for doc_tokens in tokenized_corpus:
            freqs = {}
            for token in doc_tokens:
                freqs[token] = freqs.get(token, 0) + 1
            self.doc_term_freqs.append(freqs)

    def get_scores(self, tokenized_query: List[str]) -> List[float]:
        """对所有文档评分，返回与 corpus 等长的得分列表。
 
        - 未出现在 idf 中的 query token 直接跳过（避免 KeyError 与无意义计算）；
        - 对每篇文档计算 BM25 公式：
            分子 = freq * (k1+1)
            分母 = freq + k1 * (1 - b + b * len/avgdl)
            贡献 = idf * (分子 / 分母)
        - 多个 token 贡献累加得到最终得分。
        """
        scores = [0.0] * self.corpus_size

        for token in tokenized_query:
            if token not in self.idf:
                continue
            idf_score = self.idf[token]
            for index, doc_freqs in enumerate(self.doc_term_freqs):
                freq = doc_freqs.get(token, 0)
                if freq == 0: continue  # noqa: E701
                doc_len = self.doc_len[index]
                numerator = freq * (self.k1 + 1)
                denominator = freq + self.k1 * (
                    1 - self.b + self.b * (doc_len / self.avgdl))  # noqa: W504
                scores[index] += idf_score * (numerator / denominator)
        return scores


class HybridRetriever:
    """
    Hybrid retriever combining Dense Retrieval (FAISS) and Sparse Retrieval (BM25).

     
    HybridRetriever 是 ms-agent 的"自包含混合检索器"，与上层 RAG 子系统并列：
    - 同构 corpus：仅持有一组字符串文档，不支持文档元数据；
    - 双索引：FAISS 内积索引 + 自实现 BM25；
    - 输出格式：List[(text, score)]，score ∈ [0,1]，便于直接用于排序/截断；
    - 线程安全：corpus 重置走互斥锁，避免并发污染索引。
    """

    def __init__(
            self,
            corpus: List[str] = None,
            embed_model:
        str = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',  # noqa
            tokenizer_model_id: str = 'Qwen/Qwen3-8B',
            bm25_k1: float = 1.5,
            bm25_b: float = 0.75):
        """
        Initialize Hybrid Retriever with both Dense and Sparse indices.

        Args:
            corpus: List of document strings to index. Optional, can be set later in function `search()`.
            embed_model: Model ID for the embedding model used in Dense Retrieval.
            tokenizer_model_id: Model ID for the tokenizer used in Sparse Retrieval.
            bm25_k1: BM25 k1 parameter.
            bm25_b: BM25 b parameter.

        Attributes:
            self.corpus: The list of documents.
            self.embed_model: SentenceTransformer model for embeddings.
            self.index: FAISS index for dense retrieval.
            self.tokenizer_util: TokenizerUtil instance for tokenization.
            self.bm25: BM25Retriever instance for sparse retrieval.

        Raises:
            ValueError: If the corpus is empty.

        Example:
            my_documents = [
                "Document 1 text...",
                "Document 2 text...",
                "Document 3 text...",
                # ... more documents ...
            ]

            # Case 1: Initialize with corpus
            retriever = HybridRetriever(corpus=my_documents)
            results = retriever.search(
                query="example query",
                top_k=5,
                min_score=0.6,
                alpha=0.7
            )

            # Case 2: Initialize without corpus, set later in search()
            retriever = HybridRetriever()
            results = retriever.search(
                query="example query",
                corpus=my_documents,
                top_k=5,
                min_score=0.6,
                alpha=0.7
            )
        """
        self.corpus = corpus

        # Lock for corpus re-initialization (prevent concurrent modification)
        # 写锁：search 时若传入新 corpus 触发重建索引，需要避免与并发查询冲突。
        self._corpus_lock = threading.Lock()

        # Initialize Tokenizer Utility
        # tokenizer 用于 BM25 切分；选择大模型 tokenizer（如 Qwen3）能保证中英文都切得合理。
        print(f'Loading Tokenizer: {tokenizer_model_id}...')
        self.tokenizer_util = TokenizerUtil(model_id=tokenizer_model_id)

        # Initialize Dense Retriever (FAISS)
        # ignore_patterns 跳过 onnx/openvino 等冗余权重文件，节省下载体积与磁盘占用。
        embed_model_path: str = self._load_model(
            model_id=embed_model,
            ignore_patterns=[
                'openvino/*', 'onnx/*', 'pytorch_model.bin', 'rust_model.ot',
                'tf_model.h5'
            ])

        from sentence_transformers import SentenceTransformer

        self.embed_model = SentenceTransformer(embed_model_path)
        self.index = None  # FAISS 索引延迟创建：corpus 非空时才构建。

        self._init_corpus(
            corpus=self.corpus,
            bm25_k1=bm25_k1,
            bm25_b=bm25_b,
        )

    @staticmethod
    def _load_model(model_id: str, ignore_patterns: List[str] = None) -> str:
        """从 ModelScope 下载嵌入模型并返回本地路径。

 
        snapshot_download 是 ModelScope SDK 的核心入口，等价于 HF 的 hf_hub_download；
        失败时把异常包装成 RuntimeError 抛出，便于调用方统一处理。
        """
        print(f'Loading embedding model: {model_id}...')
        from modelscope import snapshot_download

        try:
            return snapshot_download(
                model_id=model_id, ignore_patterns=ignore_patterns)
        except Exception as e:
            raise RuntimeError(f'Failed to load model {model_id}: {e}') from e

    def _init_corpus(self,
                     corpus: List[str],
                     bm25_k1: float = 1.5,
                     bm25_b: float = 0.75):
        """
        Initialize corpus and build both Dense and Sparse indices.

 
        构建索引的入口：
        1. 把 corpus 文本批量编码为向量并 L2 归一化，写入 FAISS 内积索引；
        2. 用 tokenizer 切分 corpus，构造 BM25 倒排数据；
        3. corpus 为空时直接 return，避免无意义初始化。
        """
        if not corpus or len(corpus) <= 0:
            return
        self.corpus = corpus
        self._build_dense_index(texts=self.corpus)

        # Initialize Sparse Retriever (BM25)
        print('Building BM25 index...')
        # 提前把 corpus 切分成 tokens 列表：避免每次查询都重复切分。
        self.tokenized_corpus = [
            self.tokenizer_util.segment(doc) for doc in self.corpus
        ]
        self.bm25 = BM25Retriever(
            tokenized_corpus=self.tokenized_corpus,
            k1=bm25_k1,
            b=bm25_b,
        )
        print('BM25 index built.')

    def _get_embeddings(self, texts: List[str]) -> np.ndarray:
        """批量编码文本为 float32 向量。

 
        统一转 float32：FAISS 要求输入是 float32，astype 强转可避免类型不匹配 SegFault。
        """
        embeddings = self.embed_model.encode(texts, convert_to_numpy=True)
        return embeddings.astype('float32')

    def _build_dense_index(self, texts: List[str]):
        """构建 FAISS 内积索引。

 
        - normalize_L2 把向量归一到单位长度；
        - 在单位向量上做内积 = 余弦相似度，所以用 IndexFlatIP；
        - IndexFlatIP 是暴力检索（无量化），适合小规模高精度场景。
        """
        embeddings = self._get_embeddings(texts)
        faiss.normalize_L2(embeddings)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        print(
            f'Successfully indexed {len(texts)} documents for Dense Retrieval.'
        )

    @staticmethod
    def _z_score_normalization(scores: List[float]) -> List[float]:
        """Apply Z-score normalization: z = (x - mean) / std.

 
        Z-score 把 dense/sparse 两路分数统一到"标准差倍数"尺度，
        消除两路绝对量纲差异（dense ∈ [-1,1]，BM25 可能 0~50），保证后续加权融合公平。
        """
        if not scores: return []  # noqa: E701
        arr = np.array(scores)
        std = np.std(arr)
        if std == 0: return [0.0] * len(scores)  # noqa: E701
        mean = np.mean(arr)
        return ((arr - mean) / std).tolist()

    @staticmethod
    def _sigmoid(x: float) -> float:
        """Map Z-score to [0, 1].

 
        Sigmoid 把无界 Z-score 平滑映射到 [0,1]，
        让 min_score 阈值能像"概率"一样直观地设置。
        """
        return 1 / (1 + math.exp(-x))

    def _validate_corpus(self, corpus: List[str] = None):
        """
        Validate and initialize corpus if needed.

 
        在锁内做"按需重建"：
        - 用户传入新 corpus 且与现有不同：触发 _init_corpus；
        - 否则若 self.corpus 为 None：抛错；
        - 索引未构建：抛错。

        通过锁防止两个线程同时重建导致状态错乱。
        """
        with self._corpus_lock:
            # Only re-initialize if new corpus is provided
            if corpus is not None and corpus != self.corpus:
                self._init_corpus(corpus=corpus)
            elif self.corpus is None:
                raise ValueError(
                    'Corpus is empty. Please provide a valid corpus for searching.'
                )
            if self.index is None:
                raise ValueError('Index not built.')

    def _compute_dense_scores(self, query: str) -> List[float]:
        """
        Compute dense retrieval scores using FAISS.

 
        - search_k = min(corpus_size, 500)：限制返回数避免大库高耗时；
        - 把 FAISS 返回的 (idx, score) 映射回与 corpus 等长的列表，未召回 idx 填 0。
          这样后续与 BM25 等长向量做融合时索引一致。
        """
        query_vec = self._get_embeddings([query])
        faiss.normalize_L2(query_vec)
        search_k: int = min(len(self.corpus), 500)
        dense_dists, dense_indices = self.index.search(x=query_vec, k=search_k)

        dense_scores_map = {
            idx: float(score)
            for idx, score in zip(dense_indices[0], dense_dists[0])
            if idx != -1
        }
        return [dense_scores_map.get(i, 0.0) for i in range(len(self.corpus))]

    def _compute_sparse_scores(self, query: str) -> List[float]:
        """
        Compute sparse retrieval scores using BM25.

 
        把 query 用同一 tokenizer 切分后送入 BM25Retriever 评分，
        保证 query 与 corpus 切分规则一致，避免同一词被切成不同形式。
        """
        return self.bm25.get_scores(self.tokenizer_util.segment(query))

    def _fuse_and_normalize_scores(
        self,
        raw_dense_scores: List[float],
        raw_bm25_scores: List[float],
        alpha: float,
    ) -> List[dict]:
        """
        Normalize scores using Z-score, fuse with weighted sum, and map to [0, 1].

 
        融合流程：
        1. Z-score 归一化两路得分；
        2. 加权求和：alpha * dense + (1-alpha) * bm25；
        3. Sigmoid 映射到 [0,1]；
        4. 按分数降序排列，返回 List[{text, score}]。

        alpha 含义：
        - 1.0：纯语义检索；
        - 0.0：纯关键词检索；
        - 0.5：平衡，常作为默认起点。
        """
        # Normalization (Z-score)
        norm_dense = self._z_score_normalization(raw_dense_scores)
        norm_bm25 = self._z_score_normalization(raw_bm25_scores)

        # Weighted Fusion & Range Normalization
        candidates = []
        for i in range(len(self.corpus)):
            # Weighted sum of Z-scores
            z_fused = (alpha * norm_dense[i]) + ((1.0 - alpha) * norm_bm25[i])
            # Normalize to [0, 1] using Sigmoid
            final_score = self._sigmoid(z_fused)
            candidates.append({'text': self.corpus[i], 'score': final_score})

        # Sort descending
        candidates.sort(key=lambda x: x['score'], reverse=True)
        return candidates

    def _filter_and_rank(
        self,
        candidates: List[dict],
        top_k: int,
        min_score: float,
    ) -> List[Tuple[str, float]]:
        """
        Filter candidates by minimum score and return top_k results.

 
        - total_score_sum=0 表示完全无召回：直接返回空列表，避免下游做无意义计算；
        - 顺序保持排序后顺序；min_score 过滤后再 [:top_k] 截断。
        """
        total_score_sum = sum(c['score'] for c in candidates)
        if total_score_sum == 0:
            return []

        final_results = []
        for item in candidates:
            current_score: float = item['score']
            if current_score < min_score:
                continue
            final_results.append((item['text'], current_score))

        return final_results[:top_k]

    def search(
        self,
        query: str,
        corpus: List[str] = None,
        top_k: int = 3,
        min_score: float = 0.7,
        alpha: float = 0.7,
    ) -> List[Tuple[str, float]]:
        """
        Perform hybrid search (Dense + Sparse) with Z-score normalization and weighted fusion.

 
        同步入口，串行调用：
        validate → dense → sparse → fuse → filter
        适合脚本场景或对延迟不敏感的小语料；大语料请使用 async_search。
        """
        # Validate and initialize corpus
        self._validate_corpus(corpus)

        # Compute dense and sparse scores
        raw_dense_scores = self._compute_dense_scores(query)
        raw_bm25_scores = self._compute_sparse_scores(query)

        # Fuse and normalize scores
        candidates = self._fuse_and_normalize_scores(raw_dense_scores,
                                                     raw_bm25_scores, alpha)

        # Filter and rank results
        return self._filter_and_rank(candidates, top_k, min_score)

    async def async_search(
        self,
        query: str,
        corpus: List[str] = None,
        top_k: int = 3,
        min_score: float = 0.7,
        alpha: float = 0.7,
    ) -> List[Tuple[str, float]]:
        """
        Perform async hybrid search (Dense + Sparse) with Z-score normalization and weighted fusion.

 
        异步入口，关键优化：
        - dense / sparse 计算是 CPU bound 但相互独立 → 用 asyncio.to_thread 把它们投到线程池并行执行；
        - asyncio.gather 等待两路结果，缩短一半实际耗时；
        - 后续融合/过滤是轻量操作，仍在主线程顺序执行。
        """
        # Validate and initialize corpus
        self._validate_corpus(corpus)

        # Compute dense and sparse scores concurrently
        # to_thread：把同步函数下发到默认线程池，避免阻塞 event loop。
        dense_task = asyncio.to_thread(self._compute_dense_scores, query)
        sparse_task = asyncio.to_thread(self._compute_sparse_scores, query)

        raw_dense_scores, raw_bm25_scores = await asyncio.gather(
            dense_task, sparse_task)

        # Fuse and normalize scores
        candidates = self._fuse_and_normalize_scores(raw_dense_scores,
                                                     raw_bm25_scores, alpha)

        # Filter and rank results
        return self._filter_and_rank(candidates, top_k, min_score)
