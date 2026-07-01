# flake8: noqa
# yapf: disable
"""
中文学习注释（模块概览）：
本模块是文档加载器的核心实现，把 URL/文件 → DoclingDocument 的解析流水线封装为 DocLoader 类。

为什么独立成模块：
- docling 库本身只解析单个文档，缺少"批量 + 校验 + 后处理"的工厂式封装；
- 集中处理 URL 校验、文件大小限制、并发预处理、模型下载补丁等基础设施；
- 把"如何把多种来源（PDF/HTML/网页/本地文件）变成统一 DoclingDocument 列表"的逻辑收敛在一处。

架构意义：
- 在 RAG 流水线中位于：URL/文件输入 → DocLoader.load → DoclingDocument 列表 → HybridDocumentChunker；
- 通过 @patch 装饰器在 load() 调用期间临时替换 docling 内部函数，实现 ModelScope 模型源 + HTML 增强；
- 多线程预处理（_preprocess）显著加速了批量场景下的 URL 校验。

关键设计：
- patch 装饰器堆叠：每个 @patch 对应一类增强（模型下载、HTML 处理、HTTP 超时），按需启用；
- _preprocess 用 ThreadPoolExecutor 并发校验 URL/文件，避免串行等待网络；
- 后处理（PostProcess.filter）在每个文档转换后运行，过滤无效文档。
"""
import ast
import os
from typing import Dict, Iterator, List, Optional, Tuple, Union
from unittest.mock import patch as mock_patch

from docling.backend.html_backend import HTMLDocumentBackend
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.settings import DEFAULT_PAGE_RANGE, PageRange
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.models.document_picture_classifier import \
    DocumentPictureClassifier
from docling.models.layout_model import LayoutModel
from docling.models.table_structure_model import TableStructureModel
from docling_core.types import DoclingDocument
from docling_core.types.doc import DocItem
from ms_agent.tools.docling.doc_postprocess import PostProcess
from ms_agent.tools.docling.patches import (download_models_ms,
                                            download_models_pic_classifier_ms,
                                            html_handle_figure,
                                            html_handle_image,
                                            patch_easyocr_models,
                                            requests_get_with_timeout)
from ms_agent.utils.logger import get_logger
from ms_agent.utils.patcher import patch
from ms_agent.utils.utils import normalize_url_or_file, txt_to_html

logger = get_logger()


class DocLoader:
    """中文学习注释：
    文档加载器主类，封装 docling DocumentConverter 并增加批量、校验、后处理能力。

    设计要点：
    1. 类属性 MAX_NUM_PAGES / MAX_FILE_SIZE：保护性默认值，防止超大文档拖死流水线；
    2. DOC_CONVERT_NUM_THREADS：通过环境变量可调，便于在不同硬件上调优；
    3. 构造期就建立 _converter：避免每次 load 都重建（含模型加载等重操作）；
    4. _verbose 控制日志详尽度：调试场景打印更多中间状态。
    """

    MAX_NUM_PAGES = 1000  # 单文档页数上限：防止解析超大 PDF 卡住流水线。
    MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB

    # Number of threads for document conversion
    DOC_CONVERT_NUM_THREADS = os.environ.get('DOC_CONVERT_NUM_THREADS', 16)  # 环境变量可调：CPU 核数多时可调高。

    def __init__(self, verbose: bool = False):
        """中文学习注释：
        构造器：建立 docling DocumentConverter 并配置 PDF 流水线。

        关键配置：
        1. accelerator：device='auto' 让 docling 自动选 GPU/CPU；
        2. cuda_use_flash_attention2=False：标 TODO，部分环境兼容性问题；
        3. PdfPipelineOptions：开启图片/表格生成，关闭代码/公式增强（成本高且非通用需求）；
        4. images_scale=2.0：图片放大 2 倍提升 OCR 质量。
        """

        self._verbose = verbose

        accelerator_options = AcceleratorOptions()
        accelerator_options.num_threads = self.DOC_CONVERT_NUM_THREADS
        accelerator_options.device = 'auto'
        accelerator_options.cuda_use_flash_attention2 = False  # TODO

        pdf_pipeline_options = PdfPipelineOptions()
        pdf_pipeline_options.generate_page_images = True  # 整页缩略图：用于 RAG 检索时返回视觉上下文。
        pdf_pipeline_options.generate_picture_images = True  # 单图提取：保留图片以备多模态分析。
        pdf_pipeline_options.generate_table_images = True  # 表格图：当结构化提取失败时仍保留视觉表征。
        pdf_pipeline_options.do_code_enrichment = False  # 代码增强默认关：成本高且非通用需求。
        pdf_pipeline_options.do_formula_enrichment = False  # 公式增强默认关：与代码增强同理。
        pdf_pipeline_options.do_picture_classification = True  # 图片分类开：让下游可按图类型路由处理。
        pdf_pipeline_options.do_picture_description = False  # 图片描述默认关：需调用大模型，成本高。
        pdf_pipeline_options.images_scale = 2.0  # 2x 放大：提升 OCR/视觉模型识别精度。
        pdf_pipeline_options.accelerator_options = accelerator_options  # type: ignore

        self._converter = DocumentConverter(
            format_options={
                InputFormat.PDF:
                PdfFormatOption(pipeline_options=pdf_pipeline_options)
            })  # 只配置 PDF：HTML 走 docling 默认（结合本模块的 patches 已经够用）。

    @staticmethod
    def _group_by_input_format(
            urls_or_files: list[str]) -> dict[InputFormat, list[str]]:
        """
        Group the provided URLs or files by their input format.
        This is a placeholder implementation and should be replaced with actual logic.

        TODO: to be implemented in the future, currently only supports PDF and HTML formats.

        中文学习注释：
        基于扩展名/前缀的简单文件类型分组。

        当前策略：
        - PDF：以 .pdf 结尾，或 arxiv.org/pdf/ 前缀；
        - HTML：以 http 开头但非 PDF，或 .html 结尾；
        - 其他：error 日志（不静默丢弃，便于发现问题）。

        TODO 标记：未来需要更智能的检测（content-type、文件签名）。
        """
        grouped = {InputFormat.PDF: [], InputFormat.HTML: []}
        for url_or_file in urls_or_files:
            if url_or_file.endswith('.pdf') or url_or_file.startswith(
                    'https://arxiv.org/pdf/'):
                grouped[InputFormat.PDF].append(url_or_file)
            elif url_or_file.startswith('http') or url_or_file.endswith(
                    '.html'):
                grouped[InputFormat.HTML].append(url_or_file)
            else:
                logger.error(
                    f'**Error: Unsupported file type for {url_or_file}')
        return grouped

    @staticmethod
    def _transform_dict(original_dict):
        """
        Transfer {'key': [val1, val2, ...]} to the format of {val1: 'key', val2: 'key', ...}

        Args:
            original_dict (dict): original dictionary to be transformed.

        Returns:
            dict: transformed dictionary with values as keys and original keys as values.

        中文学习注释：
        反转嵌套字典的小工具：把"键 → 值列表"反转为"值 → 键"。
        典型场景：分类映射的反向查找（如把"PDF: [url1, url2]"转为"url1: PDF, url2: PDF"）。
        """
        transformed_dict = {}
        for key, values_list in original_dict.items():
            for value in values_list:
                transformed_dict[value] = key
        return transformed_dict

    @staticmethod
    def get_item_ref_key(doc: DoclingDocument, item: DocItem) -> str:
        """
        Get the reference key for a DocItem in the format of 'doc_file_name@binary_hash@self_ref'.

        中文学习注释：
        构造 DocItem 的全局唯一引用键。

        三段式键设计：
        - filename：可读性，便于人工 debug；
        - binary_hash：内容指纹，区分同名不同内容；
        - self_ref：在文档内的位置（如 #/pictures/0）。

        组合保证跨文档/跨版本的唯一性，可作为缓存键或数据库主键。
        """
        return f'{doc.origin.filename}@{doc.origin.binary_hash}@{item.self_ref}'

    @staticmethod
    def get_caption_ref_key(doc: DoclingDocument, caption_ref: str) -> str:
        """
        Get the caption text for a given caption reference in the document.

        中文学习注释：
        从 caption_ref 反查实际的 caption 文本。

        关键步骤：
        1. caption_ref 形如 "#/texts/5"，取 split('/')[-1] 得到索引"5"；
        2. 转 int 后从 doc.texts 中按索引取文本；
        3. 任何异常（属性缺失/索引越界/类型错误）都降级返回原 caption_ref，避免阻断流程。

        防御性编程：caption_ref 来源不可信（docling 内部结构可能变化），多类型异常捕获。
        """
        if not caption_ref:
            return caption_ref

        try:
            # TODO: Support more caption reference formats
            ref_idx_str = getattr(caption_ref, 'cref', '').split('/')[-1]
            if not ref_idx_str:
                return ''

            ref_idx = int(ref_idx_str)
            caption = f'{doc.texts[ref_idx].text}'
            return caption
        except (AttributeError, ValueError, IndexError, TypeError) as e:
            logger.warning(
                f'Failed to get caption reference key for {caption_ref}: {e}')
            return caption_ref  # 失败回退原值：宁可粗糙也不阻断管道。

    @staticmethod
    def map_item_by_ref(docs: List[DoclingDocument]) -> Dict[str, DocItem]:
        """
        Get all pictures and tables in the document and map them by their self_ref,
        in the form of {doc_name@self_ref: item}

        中文学习注释：
        把所有文档的图片/表格按全局唯一键索引为字典。

        用途：
        1. RAG 检索时按引用键快速回查原始 item；
        2. captions 同时收集，让上层在引用图片/表格时一并获取语义说明；
        3. 跨文档统一索引：可对一批文档构建单一查找表。

        实现细节：
        - 同时遍历 doc.pictures 和 doc.tables（两类需要回查的"非文本"item）；
        - getattr(..., 'captions', []) 防御性访问：旧版 docling 可能没有 captions 属性。
        """
        ref_item_d: dict = {}
        # Deal with all pictures and tables
        for doc in docs:
            for pic_item in doc.pictures:
                captions_ref = pic_item.captions if getattr(
                    pic_item, 'captions', []) else []
                captions = [
                    DocLoader.get_caption_ref_key(doc, caption_ref)
                    for caption_ref in captions_ref
                ]
                ref_item_d[f'{DocLoader.get_item_ref_key(doc, pic_item)}'] = {
                    'item': pic_item,
                    'captions': captions
                }

            for tab_item in doc.tables:
                captions_ref = tab_item.captions if getattr(
                    tab_item, 'captions', []) else []
                captions = [
                    DocLoader.get_caption_ref_key(doc, caption_ref)
                    for caption_ref in captions_ref
                ]
                ref_item_d[f'{DocLoader.get_item_ref_key(doc, tab_item)}'] = {
                    'item': tab_item,
                    'captions': captions
                }

        return ref_item_d

    @staticmethod
    def _preprocess(url_or_files: List[str], max_file_size: int) -> List[str]:
        """
        Pre-process the URLs or files before conversion.

        Args:
            urls_or_files (List[str]): The list of URLs or files to preprocess.
            max_file_size (int): Maximum file size in bytes.

        Returns:
            List[str]: The pre-processed list of URLs or files.

        中文学习注释：
        预处理流水线：URL 校验 + 文件校验 + 顺序保持。

        关键设计：
        1. 用 ThreadPoolExecutor 并发校验：URL 校验涉及网络请求，串行很慢；
        2. 保留原始顺序：通过 (idx, url) 元组 + 最终按 idx 排序，确保结果与输入顺序一致；
        3. 失败时返回 None，主流程过滤 None 即可丢弃无效输入；
        4. URL 校验先 HEAD 后 GET：很多服务器只对 GET 响应，HEAD 失败时降级到 GET。

        max_workers 选择 min(8, cpu_count)：CPU 数 vs 8 取小值，防止线程过多反而拖慢。
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def check_url_valid(url: tuple[int, str]) -> tuple[int, str] | None:
            """
            Check if the URL is valid and accessible.

            中文学习注释：
            两阶段 URL 校验：
            1. urlparse 检查格式（无 netloc 直接拒绝，便于快速过滤明显错误）；
            2. HEAD 请求探活，失败回退到 GET stream（部分服务器不支持 HEAD）；
            3. 任何 RequestException 都视为无效（网络问题不阻断整体流程）。
            """
            import requests
            from urllib.parse import urlparse

            idx, _url = url
            try:
                # Parse URL to check if it's valid
                parsed_url = urlparse(_url)
                if not parsed_url.netloc:
                    logger.warning(f'Invalid URL format: {_url}')
                    return None

                # Try to send a HEAD request to check if the URL is accessible
                response = requests.head(_url, timeout=(10, 25))
                if response.status_code >= 400:
                    response = requests.get(
                        _url, stream=True, timeout=(10, 25))  # stream=True：避免下载完整内容，省带宽。
                    if response.status_code >= 400:
                        logger.warning(
                            f'URL returned error status {response.status_code}: {_url}'
                        )
                        return None
                return url
            except requests.RequestException as e2:
                logger.warning(f'Failed to access URL {_url}: {e2}')
                return None

        def check_file_valid(file: tuple[int, str]) -> tuple[int, str] | None:
            """
            Check if the file exists and is accessible.

            中文学习注释：
            文件校验三步：
            1. 存在性检查；
            2. 大小校验（防止超大文件压垮内存）；
            3. .txt 文件特殊处理：转 HTML 让 docling 走 HTML 流水线（docling 无原生 txt 支持）。

            分类异常处理（PermissionError/OSError/Exception）：让日志能精确定位问题。
            """
            idx, _file = file

            if not os.path.exists(_file):
                logger.warning(f'File does not exist: {_file}')
                return None

            try:
                if os.path.getsize(_file) > max_file_size:
                    logger.warning(
                        f'File size exceeds limit ({max_file_size} bytes): {_file}'
                    )
                    return None

                if _file.endswith('.txt'):
                    try:
                        _file = txt_to_html(_file)  # txt → html：复用 docling 的 HTML 解析器，避免单独写 txt 解析。
                    except Exception as e:
                        logger.warning(
                            f'Failed to convert text file {_file} to HTML: {e}'
                        )
                        return None
                return (idx, _file)
            except PermissionError as e:
                logger.warning(
                    f'Permission denied when accessing file {_file}: {e}')
                return None
            except OSError as e:
                logger.warning(f'OS error when processing file {_file}: {e}')
                return None
            except Exception as e:
                logger.warning(
                    f'Unexpected error when processing file {_file}: {e}')
                return None

        # Normalize URLs
        # 中文学习注释：先归一化所有输入（清理空格、协议补全），再分组校验。
        url_or_files = [
            normalize_url_or_file(url_or_file) for url_or_file in url_or_files
        ]
        http_urls = [(i, url) for i, url in enumerate(url_or_files)
                     if url and url.startswith('http')]
        file_paths = [(i, file) for i, file in enumerate(url_or_files)
                      if file and not file.startswith('http')]
        preprocessed = []
        max_workers = min(8, (os.cpu_count() or 4))  # CPU 数与 8 取小值，平衡并发度与开销。

        # Step1: Remove urls that cannot be processed
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(check_url_valid, url) for url in http_urls
            ]
            for future in as_completed(futures):
                result = future.result()
                if result:
                    preprocessed.append(result)

        # Step2: Add file paths that are valid
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(check_file_valid, file) for file in file_paths
            ]
            for future in as_completed(futures):
                result = future.result()
                if result:
                    preprocessed.append(result)

        # Restore the original order of URLs or files
        # 中文学习注释：as_completed 返回顺序不确定，按原始 idx 排序恢复输入顺序。
        preprocessed = sorted(preprocessed, key=lambda x: x[0])
        logger.info(
            f'Preprocessed {len(preprocessed)} URLs or files for conversion.')

        return [item[1] for item in preprocessed]

    @staticmethod
    def _postprocess(doc: DoclingDocument) -> Union[DoclingDocument, None]:
        """
        Post-process the document after conversion.

        doc (DoclingDocument): The document to post-process.
        Returns:
            DoclingDocument or None: The post-processed document, or None if it should be discarded.

        中文学习注释：
        薄包装：调用 PostProcess.filter 做实际处理。
        独立成静态方法的好处：上层 load 不需要 import PostProcess，依赖收敛。
        """
        doc = PostProcess.filter(doc)

        return doc

    @patch(LayoutModel, 'download_models', download_models_ms)
    @patch(TableStructureModel, 'download_models', download_models_ms)
    @patch(DocumentPictureClassifier, 'download_models',
           download_models_pic_classifier_ms)
    @patch(HTMLDocumentBackend, 'handle_image', html_handle_image)
    @patch(HTMLDocumentBackend, 'handle_figure', html_handle_figure)
    @mock_patch('docling_core.utils.file.requests.get',
                requests_get_with_timeout)
    def load(
            self,
            urls_or_files: list[str],
            max_num_pages: Optional[int] = None,
            max_file_size: Optional[int] = None,
            page_range: Optional[Tuple[int,
                                       int]] = None) -> List[DoclingDocument]:
        """中文学习注释：
        加载入口，被多个 @patch 装饰器堆叠。

        @patch 堆叠的作用：
        1. 模型下载补丁：把 docling 默认的 HF 下载替换为 ModelScope；
        2. HTML 处理补丁：增强图片识别（支持 data URI、相对 URL）；
        3. requests.get 补丁：强制超时，避免无限等待。

        这些 patch 仅在 load() 调用期间生效，调用结束自动还原（用 mock_patch/装饰器机制保证）。

        参数解析顺序：参数 → 环境变量 → 类属性默认值，三层 fallback 让用户灵活控制。
        page_range 支持字符串形式（来自环境变量），用 ast.literal_eval 安全解析。
        """

        # Patch easyocr model paths
        patch_easyocr_models()  # easyocr 模型 URL 替换为 ModelScope（每次 load 都跑一次，幂等）。

        # Resolve parameter values: use provided values, then env vars, then defaults
        # 中文学习注释：三层 fallback——参数优先，其次环境变量，最后类属性。
        resolved_max_num_pages = (
            max_num_pages if max_num_pages is not None else
            (int(os.environ.get('MAX_NUM_PAGES', 0)) if os.environ.get(
                'MAX_NUM_PAGES', 0) else DocLoader.MAX_NUM_PAGES))
        resolved_max_file_size = (
            max_file_size if max_file_size is not None else
            (int(os.environ.get('MAX_FILE_SIZE', 0)) if os.environ.get(
                'MAX_FILE_SIZE', 0) else DocLoader.MAX_FILE_SIZE))

        resolved_page_range = (
            page_range or os.environ.get('PAGE_RANGE', None)
            or DEFAULT_PAGE_RANGE)
        if isinstance(resolved_page_range, str):
            try:
                resolved_page_range = ast.literal_eval(resolved_page_range)  # ast.literal_eval：安全解析"(1, 10)"等字面量，比 eval 安全。
            except (ValueError, SyntaxError) as e:
                logger.warning(
                    f'Invalid PAGE_RANGE format: {resolved_page_range}, using default. Error: {e}'
                )
                resolved_page_range = DEFAULT_PAGE_RANGE

        urls_or_files: List[str] = self._preprocess(urls_or_files,
                                                    resolved_max_file_size)

        if self._verbose:
            logger.info(f'Preprocessed `urls_or_files`: {urls_or_files}')
            logger.info(f'Effective page range: {resolved_page_range}')

        # TODO: Support progress bar for document loading (with pather)
        results: Iterator[ConversionResult] = self._converter.convert_all(
            source=urls_or_files,
            max_num_pages=resolved_max_num_pages,
            max_file_size=resolved_max_file_size,
            page_range=resolved_page_range,
        )

        final_results = []
        # 中文学习注释：
        # 用 while + next 而非 for 循环：可以独立捕获每个文档的异常，
        # 单个文档失败不影响其他文档处理（容错关键）。
        while True:
            try:
                res: ConversionResult = next(results)
                if res is None or res.document is None:
                    continue

                # Post-process the document
                doc: DoclingDocument = self._postprocess(res.document)
                if doc is not None:
                    final_results.append(doc)

            except StopIteration:
                break  # 迭代器耗尽：正常结束循环。

            except Exception as e:
                logger.warning(f'Skipping document due to error: {e}')
                continue  # 单文档失败：跳过继续处理下一个。

        return final_results


if __name__ == '__main__':
    # 中文学习注释：模块自测：用 arxiv PDF 验证完整加载流程。
    urls = [
        'https://arxiv.org/pdf/2408.09869',
        # 'https://arxiv.org/pdf/2502.15214',
        # 'https://arxiv.org/pdf/2505.13400',  # todo: cannot convert
        # 'https://github.com/modelscope/evalscope',
        # 'https://www.news.cn/talking/20250530/691e47a5d1a24c82bfa2371d1af40630/c.html',
        # 'https://www.chinaxiantour.com/chengdu-travel-guide/how-to-eat-hot-pot.html',
        # 'https://www.chinahighlights.com/hangzhou/food-restaurant.htm',
        # 'aaa',
        # 'https://v.icbc.com.cn/userfiles/resources/icbcltd/download/2025/1.pdf'
    ]

    doc_loader = DocLoader()
    doc_results = doc_loader.load(urls_or_files=urls)
    print(doc_results)
