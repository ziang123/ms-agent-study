"""
中文学习注释（模块概览）：
本模块封装 docling 库的混合分块器（HybridChunker），把文档拆分为既符合 token 上限、又保留结构信息的 chunk。

为什么独立成模块：
- docling 是文档解析的强大库，但默认 chunker 不会在 chunk 中嵌入图片/表格的占位符；
- 自定义 ImgPlaceholderSerializerProvider 让图片在 chunk 文本中显示为 "<!-- image -->"，便于下游 RAG 引用；
- 集中管理 tokenizer 选择（默认 all-MiniLM-L6-v2，适合 embedding 场景）和 max_tokens 上限。

架构意义：
- 在 RAG 流水线中位于：DocLoader（解析为 DoclingDocument）→ HybridDocumentChunker（本模块）→ 向量化 → 检索；
- 核心价值：把多模态文档（含表格、图片、文本）切成"语义连贯且符合上下文窗口"的 chunk；
- 提供 find_*_with_label 系列辅助方法，便于按文档结构（标题、段落、表格）筛选 chunk。
"""
from typing import Iterable, Iterator, List, Union

from docling_core.transforms.chunker import BaseChunk, DocChunk
from docling_core.transforms.chunker.hierarchical_chunker import (
    ChunkingDocSerializer, ChunkingSerializerProvider)
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from docling_core.transforms.chunker.tokenizer.huggingface import \
    HuggingFaceTokenizer
from docling_core.transforms.serializer.markdown import MarkdownParams
from docling_core.types import DoclingDocument
from docling_core.types.doc import DocItemLabel
from ms_agent.utils.logger import get_logger
from rich.console import Console
from rich.panel import Panel

from modelscope import AutoTokenizer

logger = get_logger()

console = Console(
    width=200,  # for getting Markdown tables rendered nicely
)


class ImgPlaceholderSerializerProvider(ChunkingSerializerProvider):
    """
    中文学习注释：
    自定义序列化器提供器：让 chunk 输出 markdown 时把图片替换为占位符注释。

    为什么需要这个：
    1. 默认序列化器会忽略图片，导致 chunk 文本"丢失"了图片位置信息；
    2. 用 "<!-- image -->" 注释占位：既不污染人类阅读体验，又让下游能识别原文有图片存在；
    3. 通过继承 ChunkingSerializerProvider 而非直接修改 chunker：保持 docling 库的解耦设计。
    """

    def get_serializer(self, doc):
        return ChunkingDocSerializer(
            doc=doc,
            params=MarkdownParams(image_placeholder='<!-- image -->', ),
        )


# TODO: Add Table Serializer


class HybridDocumentChunker:
    """
    中文学习注释：
    混合分块器的薄包装，封装 docling HybridChunker 并提供便利方法。

    设计要点：
    1. tokenizer 选 all-MiniLM-L6-v2：embedding 模型常用 tokenizer，保证分块大小与下游 embedding 一致；
    2. max_tokens=1024：embedding 模型典型上下文窗口，超过会被截断；
    3. 注入自定义 serializer_provider：让 chunk 包含图片占位符；
    4. 静态方法 find_*_with_label：按 docling 文档元素类型（标题/段落/表格等）筛选 chunk，
       支撑"只检索表格"或"只检索摘要段落"等高级用法。
    """

    EMBED_MODEL_ID = 'sentence-transformers/all-MiniLM-L6-v2'  # 默认 embedding 模型 tokenizer，覆盖大多数英文场景。
    MAX_TOKENS = 1024  # 默认上限：兼顾 embedding 模型容量与 chunk 粒度。

    def __init__(self,
                 embed_model_id: str = EMBED_MODEL_ID,
                 max_tokens: int = MAX_TOKENS):
        """
        Hybrid chunker that splits interleaved picture, table, and text into chunks.

        中文学习注释：
        构造器只做"准备工作"：加载 tokenizer + 构造 chunker，不做实际分块。
        这样可以让一个 chunker 实例被多文档复用，减少 tokenizer 加载开销。
        """

        self.tokenizer: BaseTokenizer = HuggingFaceTokenizer(
            tokenizer=AutoTokenizer.from_pretrained(embed_model_id),
            max_tokens=max_tokens,
        )

        # TODO: for test1
        # self.chunker = HybridChunker(tokenizer=self.tokenizer)

        self.chunker = HybridChunker(
            tokenizer=self.tokenizer,
            serializer_provider=ImgPlaceholderSerializerProvider(),  # 注入自定义 serializer，让 chunk 保留图片位置。
        )

        logger.info(
            f'Hybrid chunker initialized with tokenizer {embed_model_id}, max_tokens={self.tokenizer.get_max_tokens()}'
        )

    @staticmethod
    def find_n_th_chunk_with_label(
            chunks: List[BaseChunk], n: int,
            label: DocItemLabel) -> tuple[int, BaseChunk]:
        """
        Find the n-th chunk with the specified label in an iterable of chunks.

        Args:
            chunks (List[BaseChunk]): An iterable of BaseChunk objects.
            n (int): The index of the chunk to find (0-based).
            label (DocItemLabel): The label to search for in the chunks.

        线性扫描查找第 n 个匹配某 label 的 chunk。

        典型用法：定位"第 3 个表格"用于人工核对或调试。
        返回 (index, chunk) 元组：index 让调用方知道在 chunks 中的绝对位置，便于切片或邻接访问。
        """
        num_found = -1
        for i, chunk in enumerate(chunks):
            doc_chunk = DocChunk.model_validate(chunk)  # model_validate：把任意 BaseChunk 规范化为带 meta 的 DocChunk。
            for it in doc_chunk.meta.doc_items:
                if it.label == label:
                    num_found += 1
                    if num_found == n:
                        return i, chunk
        return None, None  # 找不到时返回 None tuple，调用方需自行判空。

    @staticmethod
    def find_all_chunks_with_label(chunks: List[BaseChunk],
                                   label: DocItemLabel) -> List[BaseChunk]:
        """
        Find all chunks with the specified label in an iterable of chunks.

        Args:
            chunks (List[BaseChunk]): An iterable of BaseChunk objects.
            label (DocItemLabel): The label to search for in the chunks.

        Returns:
            List[BaseChunk]: A list of BaseChunk objects that match the label.

        中文学习注释：
        列表推导 + any：只要 chunk 内包含一个匹配 label 的 doc_item 就返回，
        因为 chunk 可能跨越多个 doc_item（混合分块器的特性）。
        """
        return [
            chunk for chunk in chunks
            if any(it.label == label
                   for it in DocChunk.model_validate(chunk).meta.doc_items)
        ]

    @staticmethod
    def find_all_chunks_with_labels(
            chunks: List[BaseChunk],
            labels: List[DocItemLabel]) -> List[BaseChunk]:
        """
        Find all chunks with any of the specified labels in an iterable of chunks.

        Args:
            chunks (List[BaseChunk]): An iterable of BaseChunk objects.
            labels (List[DocItemLabel]): The list of labels to search for in the chunks.

        Returns:
            List[BaseChunk]: A list of BaseChunk objects that match any of the labels.

        中文学习注释：
        多标签版本，支持"匹配标题或表格"这种 OR 语义。
        与 find_all_chunks_with_label 几乎相同，但用 `it.label in labels` 替代 `==` 实现集合判断。
        """
        return [
            chunk for chunk in chunks if any(
                it.label in labels
                for it in DocChunk.model_validate(chunk).meta.doc_items)
        ]

    def print_chunk(self, chunks: List[BaseChunk], chunk_pos: int) -> None:
        """
        Print the chunk at the specified position in a rich panel format.

        Args:
            chunks (List[BaseChunk]): An iterable of BaseChunk objects.
            chunk_pos (int): The position of the chunk to print.

        中文学习注释：
        调试辅助方法：用 rich.Panel 美化输出，让人工核对 chunk 内容更舒服。

        关键步骤：
        1. contextualize：在 chunk 文本前添加上下文（如所在标题），让 chunk 在隔离场景下也能被理解；
        2. count_tokens：精确统计 chunk 的 token 数，验证是否超 max_tokens；
        3. 用 self_ref 收集 doc_items 引用，便于回溯到原文位置。
        """
        chunk = chunks[chunk_pos]
        ctx_text = self.chunker.contextualize(chunk=chunk)
        num_tokens = self.tokenizer.count_tokens(text=ctx_text)
        doc_items_refs = [it.self_ref for it in chunk.meta.doc_items]
        title = f'{chunk_pos=} {num_tokens=} {doc_items_refs=}'
        console.print(Panel(ctx_text, title=title))

    def chunk(self, docs: Iterable[DoclingDocument]) -> Iterator[BaseChunk]:
        """
        Chunk the document using the `Hybrid Chunker`.

        Args:
            docs (Iterable[DoclingDocument]): An iterable of DoclingDocument objects to be chunked.

        Returns:
            Iterator[BaseChunk]: An iterator over the chunks of the document.

        中文学习注释：
        生成器实现：yield from 让上层可以流式消费 chunk，避免大文档时一次性加载所有 chunk 到内存。
        多文档场景下逐文档分块，每个文档的 chunks 按顺序产出。
        """
        for doc in docs:
            yield from self.chunker.chunk(dl_doc=doc)


if __name__ == '__main__':
    # 中文学习注释：模块自测脚本，演示 DocLoader → Chunker 流水线，覆盖正常 URL 与无效输入的容错。
    from ms_agent.tools.docling.doc_loader import DocLoader
    urls = [
        'https://arxiv.org/pdf/2408.09869',
        'https://arxiv.org/pdf/2502.15214',
        'https://github.com/modelscope/evalscope',
        'https://www.news.cn/talking/20250530/691e47a5d1a24c82bfa2371d1af40630/c.html',
        'aaa',
    ]

    doc_loader = DocLoader()
    docs: List[DoclingDocument] = doc_loader.load(urls_or_files=urls)

    doc_chunker = HybridDocumentChunker()
    chunks = doc_chunker.chunk(docs=docs)
    chunks = list(chunks)

    logger.info(f'Chunked {len(chunks)} chunks from {len(urls)} documents.')
