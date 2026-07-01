# flake8: noqa
# yapf: disable
from abc import ABC, abstractmethod
from typing import Any, Dict, List

from docling_core.transforms.chunker import BaseChunk
from docling_core.types import DoclingDocument
from docling_core.types.doc import DocItem, DocItemLabel
from ms_agent.rag.schema import KeyInformation
from ms_agent.tools.docling.chunker import HybridDocumentChunker
from ms_agent.tools.docling.doc_loader import DocLoader
from ms_agent.utils.logger import get_logger

logger = get_logger()


class KeyInformationExtraction(ABC):
    """
    Abstract base class for key information extraction.

    KeyInformationExtraction 是文档抽取层的统一抽象。
    它把"如何从一组 URL/文件中抽出结构化关键信息"作为单一抽象接口，
    实现层可以选择层级化抽取（Hierarchical）、单层抽取或自定义策略。
    """

    def __init__(self):
        ...

    @abstractmethod
    def extract(self):
        """
        Extract key information from the input.

    
        子类必须实现的核心方法：返回 List[KeyInformation]，每条对应一个文本片段 + 多模态资源。
        与 RAG 抽象一致：retrieve/query 负责检索，本方法负责"先把原始文档转成可检索单元"。
        """
        raise NotImplementedError('Subclasses must implement this method.')


class HierarchicalKeyInformationExtraction(KeyInformationExtraction):
    """文档层级化抽取实现：按图、表、标题分层切分。

    这是 ms-agent 中"广义 GraphRAG"思路的核心实现：
    - 把文档拆成层级结构（图/表 + 标题树），而非朴素 chunking；
    - 每个图/表都有跨文档稳定的资源 ID（filename@hash@self_ref），可视为图谱中的"实体节点"；
    - 文本中通过 <resource_info> 标签回链到资源，构成"文本-资源"图关系。
    """

    def __init__(self, urls_or_files: list[str], verbose: bool = False):
        super().__init__()

        self._verbose = verbose

        if self._verbose:
            logger.info(f'Got {len(urls_or_files)} urls or files, start loading documents ...')
        # DocLoader 负责把 URL/文件加载成 Docling 文档对象，是底层多格式解析器。
        doc_loader = DocLoader()
        self.docs: List[DoclingDocument] = doc_loader.load(
            urls_or_files=urls_or_files)
        # 资源映射：filename@hash@self_ref → {item, captions} 字典，便于按资源 ID 反查原始对象与说明。
        self.all_ref_items: Dict[str, Dict[str, Any]] = doc_loader.map_item_by_ref(
            self.docs)
        if self._verbose:
            logger.info(f'Loaded {len(self.docs)} documents with {len(self.all_ref_items)} reference items.')

        # HybridDocumentChunker：在 Docling chunker 上扩展的混合分块器，能保留图/表/标题的层级元数据。
        self.chunker = HybridDocumentChunker()
        self.chunks: List[BaseChunk] = list(self.chunker.chunk(docs=self.docs))
        if self._verbose:
            logger.info(f'Chunked {len(self.chunks)} chunks from the documents.')

    @staticmethod
    def _replace_resource_placeholders(text: str, resources: List[Dict[str, str]], placeholder: str = '<!-- image -->') -> str:
        """
        Replace placeholders in the text with actual resource ids in sequence.

        Args:
            text (str): The text containing placeholders like `<!-- image -->`.
                e.g. text = "<!-- image -->\n<!-- image -->\n<!-- image -->\nHello world."
            resources (List[Dict[str, str]]): A list of resources with 'id' keys to replace the placeholders.
                e.g. resources = [{'id': 'doc_file_name@binary_hash@self_ref1'}, {'id': 'doc_file_name@binary_hash@self_ref2'}, {'id': 'doc_file_name@binary_hash@self_ref3'}]

        Returns:
            str: The text with placeholders replaced by actual resource ids.

    
        把通用的 <!-- image --> 占位符替换成结构化标签 <resource_info>id</resource_info>caption。
        这样：
        - LLM 在阅读文本时能识别哪段文字与哪个资源绑定；
        - 资源 ID 可作为图谱节点 key，配合 caption 形成"文本-资源-标题"的轻量级关联结构。

        实现细节：
        replace 的第三个参数 1 表示"每次只替换一个占位符"，按顺序与 resources 列表一一对应。
        """

        # 按资源列表顺序提取需要替换的 id 与 caption。
        replace_values = [res['id'] for res in resources]
        captions = [res['caption'] for res in resources]

        # 每次替换一个占位符，与资源列表顺序对齐。
        for value, caption in zip(replace_values, captions):
            text = text.replace(placeholder, f'<resource_info>{value}</resource_info>' + caption, 1)

        return text

    def process_pictures_tables(self):
        """
        Get the nearest context for each picture and table in the document.

        从所有 chunks 中筛出包含图片或表格的 chunk。
        find_all_chunks_with_labels 会保持文档原序，以保证图/表与上下文对应关系不被打乱。

        TODO 注释：
        当前注释保留了历史代码片段（按图/按表分别处理），便于阅读演化思路；
        现在采用统一调用确保多模态资源与原文中位置关系一致。
        """
        target_chunks = []

        # # Deal with all pictures
        # target_chunks.extend(
        #     HybridDocumentChunker.find_all_chunks_with_label(
        #         chunks=self.chunks, label=DocItemLabel.PICTURE))

        # # Deal with all tables
        # target_chunks.extend(
        #     HybridDocumentChunker.find_all_chunks_with_label(
        #         chunks=self.chunks, label=DocItemLabel.TABLE))

        # 同时筛选 PICTURE 与 TABLE 标签：保留它们在文档中的相对顺序。
        target_chunks.extend(
            HybridDocumentChunker.find_all_chunks_with_labels(
                chunks=self.chunks, labels=[DocItemLabel.PICTURE, DocItemLabel.TABLE]))

        return target_chunks

    def process_headings(self):
        """
        Process headings in the document to create a hierarchical structure.

        当前为占位实现：仅筛出标题 chunk，尚未构建完整的标题树。
        预留意义：未来可用 LLM 决定哪些标题保留为"骨架节点"，从而真正向 GraphRAG 演化。
        """
        # TODO: to be finished
        target_chunks = []

        target_chunks.extend(
            HybridDocumentChunker.find_all_chunks_with_label(
                chunks=self.chunks, label=DocItemLabel.SECTION_HEADER))

        # TODO: add filter to determine which headings to keep (rule-based and llm-based)

        return target_chunks

    def extract(self) -> List[KeyInformation]:
        """层级化抽取主方法：把文档转换为 List[KeyInformation]。

    
        数据流向：
        DoclingDocument → HybridDocumentChunker.chunk → 按 PICTURE/TABLE 标签筛 chunk
            → 解析每个 chunk 中的资源引用 → 构造 resources 列表
            → 把 <!-- image --> 占位符替换为 <resource_info> 标签
            → 输出 KeyInformation(text + resources)

        架构意义：
        每个 KeyInformation 既包含可检索文本，又携带原始资源对象（PIL.Image 或 Table），
        让下游 RAG 在召回文本时能"附带"返回多模态资源；
        这是与典型 GraphRAG 最相似的部分——文本与资源通过稳定 ID 形成轻量图谱。
        """

        final_res: List[KeyInformation] = []

        # 第一层抽取：图 + 表（保持文档原序，不切散多模态资源）。
        key_chunks: List[BaseChunk] = self.process_pictures_tables()
        logger.info(f'Found {len(key_chunks)} key chunks with pictures and tables.')

        # 第二层抽取（占位）：标题层级，目前仅做筛选未参与 final_res。
        # TODO: TBD ...
        heading_chunks: List[BaseChunk] = self.process_headings()

        for key_chunk in key_chunks:

            # 构造该 chunk 关联的 resources 列表。
            # 资源 ID 由"文件名@二进制哈希@self_ref"组成，跨文档稳定可寻址，相当于图谱中的实体节点 key。
            resources = []
            for item in key_chunk.meta.doc_items:
                if item.label == DocItemLabel.PICTURE or item.label == DocItemLabel.TABLE:
                    item_ref_key = f'{key_chunk.meta.origin.filename}@{key_chunk.meta.origin.binary_hash}@{item.self_ref}'
                    if item_ref_key in self.all_ref_items:
                        resources.append({
                            'id': item_ref_key,
                            'content': self.all_ref_items[item_ref_key]['item'],
                            # caption 取第一条说明文字（如有），用于把资源与文本链接起来。
                            'caption': self.all_ref_items[item_ref_key]['captions'][0] if self.all_ref_items[item_ref_key]['captions'] else ''
                        })

            if len(resources) == 0:
                # 该 chunk 中未关联到任何已知资源时跳过，避免产生无效 KeyInformation。
                continue

            text: str = key_chunk.text
            # 把通用占位符替换成结构化资源标签，让 LLM 能精确引用资源 ID。
            replaced_text: str = self._replace_resource_placeholders(
                text=text,
                resources=resources,
                placeholder='<!-- image -->'    # TODO: Add table placeholder
            )

            # 把文本+资源打包为 KeyInformation 写入结果列表。
            final_res.append(
                KeyInformation(text=replaced_text, resources=resources)
            )

        return final_res


if __name__ == '__main__':
    # 中文学习注释：本段是模块自测入口，开发者用以验证抽取效果。
    urls_or_files = [
        # 'https://arxiv.org/pdf/2408.09869',
        # 'https://arxiv.org/pdf/2502.15214',
        'https://github.com/modelscope/evalscope',
        # 'https://www.news.cn/world/20250613/fa77beee47134689901e4e32ea108886/c.html',
        # 'aaa',
        # '/path/to/file.pdf',
    ]

    extractor = HierarchicalKeyInformationExtraction(
        urls_or_files=urls_or_files)
    key_chunk_res = extractor.extract()

    if len(key_chunk_res) > 0:
        print(key_chunk_res[0])
