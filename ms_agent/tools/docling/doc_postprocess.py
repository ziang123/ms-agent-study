"""
中文学习注释（模块概览）：
本模块对 Docling 解析后的文档做后处理，过滤无效图片等。

为什么独立成模块：
- Docling 解析 PDF 可能产生大量小图（icon / 装饰元素），对 RAG 价值低；
- 这些图既占存储又干扰 LLM 理解；
- 通过统一的后处理过滤，让下游收到的文档更干净。

架构意义：
- 在 docling 子工具集中是"最后一公里"清理；
- 与 doc_loader 配合：loader 负责解析，本模块负责清洗；
- 当前主要做图片过滤，未来可加表格清洗、公式归一化等。
"""
from typing import Union

from docling_core.types import DoclingDocument


class PostProcess:
    """文档后处理器：过滤无价值的解析产物。

    中文学习注释：
    PostProcess 是无状态工具类（实例化无意义），但保留 class 形式便于未来扩展配置。
    所有实际工作通过 staticmethod 实现。
    """

    # 图片大小阈值（200×200=40000 像素）：小于此尺寸的图片视为装饰性元素
    # 中文学习注释：经验值，PDF 中的 logo / 项目符号 / 小图标都低于此阈值；正文插图通常都更大
    MIN_PICTURE_SIZE = 200.0 * 200.0  # Minimum size for pictures in pixels

    def __init__(self):
        ...

    @staticmethod
    def filter(doc: DoclingDocument) -> Union[DoclingDocument, None]:
        """
        Filter documents based on specific criteria.

        中文学习注释：
        过滤策略：把太小的图片置 image=None（保留 PictureItem 元数据但去掉图像数据）。

        为什么不直接删 PictureItem：
        - PictureItem 还包含位置信息（页码、坐标），其他后续步骤可能依赖；
        - 仅清空图像数据可同时实现"节省存储"和"保留位置信息"。

        in-place 修改 doc：避免大文档拷贝开销；调用方需理解此副作用。
        """
        # Filter out pictures that are too small
        # kept_pictures: List[PictureItem] = []
        for pic_item in doc.pictures:
            if hasattr(pic_item, 'image') and pic_item.image is not None:
                if pic_item.image.size.height * pic_item.image.size.width < PostProcess.MIN_PICTURE_SIZE:
                    # 小图片：清空图像数据但保留 PictureItem 元数据
                    pic_item.image = None  # Remove image if too small

        return doc
