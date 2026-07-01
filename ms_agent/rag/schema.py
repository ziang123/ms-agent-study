from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class KeyInformation:
    """
    Represents key information extracted from a document.

    text (str): The text of the key information.
        Note that this text may contain `image placeholder` such as `<!-- image -->`
        "<!-- image0 -->
         <!-- image1 -->
         <!-- table0 -->
         This is the document text."

    resources (List[str, Any]): A list of resources associated with the key information,
        including images, tables, or other relevant data.
        [{'id': 'doc_file_name@binary_hash@self_ref', 'content': PILImage.Image}, ...]


    KeyInformation 是文档关键信息抽取后的最小结构化单元。
    它不是单纯的文本 chunk，而是"文本描述 + 多模态资源引用"的组合。

    字段解释：
    - text：可直接送入 LLM 的文本片段，内部可能包含 <resource_info> 标签或图片/表格占位符。
    - resources：与该文本片段绑定的资源对象列表，例如图片、表格、Docling item。

    架构意义：
    这个结构把 RAG 从纯文本检索扩展到"文本-图片-表格"联合检索。
    对 GraphRAG/结构化 RAG 学习而言，resources 中的 id 可视为轻量级资源节点 ID，
    text 中的占位符则是从自然语言上下文回链到资源节点的边。
    """
    text: str  # 主文本内容：用于 embedding、检索匹配和最终 prompt 注入。

    resources: List[Dict[str, Any]]  # 与 text 绑定的多模态资源列表；每个资源通常包含 id/content/caption 等字段。
