"""
中文学习注释（模块概览）：
本模块封装 MinerU（magic_pdf）做 PDF 解析，输出 markdown + 图片资源。

为什么独立成模块：
- MinerU 是中文 PDF 解析的优秀方案（OCR + 表格 + 公式联合处理）；
- 与 docling（IBM）形成互补：英文用 docling，中文用 MinerU；
- 把"读 PDF → OCR/文字识别 → 输出 markdown"完整链路封装。

架构意义：
- 在 mineru 子工具集中是核心实现；
- 输出标准化为 markdown：下游 RAG 流程统一处理，不关心 PDF 解析细节；
- 自动判断 OCR 还是文字提取：扫描件走 OCR，原生 PDF 走文字提取，性能与质量双优。
"""
import os

from magic_pdf.config.enums import SupportedPdfParseMethod
from magic_pdf.data.data_reader_writer import (FileBasedDataReader,
                                               FileBasedDataWriter)
from magic_pdf.data.dataset import PymuDocDataset
from magic_pdf.model.doc_analyze_by_custom_model import doc_analyze


class PdfParser:
    """MinerU PDF 解析器。

    中文学习注释：
    PdfParser 是 MinerU 流水线的封装：
    - 输入：PDF 文件路径；
    - 输出：markdown + 图片 + 中间产物（layout/spans/middle.json）。

    工作目录约定：
    - parser_workdir/：根目录；
    - parser_workdir/images/：抽取出的图片；
    - parser_workdir/{name}.md：主输出 markdown；
    - parser_workdir/{name}_*.pdf：调试用的可视化 PDF（layout / spans / model）。
    """

    def __init__(self, parser_workdir: str):

        # e.g. "your_workdir/resources/mineru"
        self._workdir = parser_workdir
        os.makedirs(self._workdir, exist_ok=True)

        # 中文学习注释：图片相对路径写到 markdown 里时用 'images/'
        # 这样 markdown 移动到其他目录时图片仍能解析（只要保持相对结构）
        self.relative_image_dir = 'images'
        self.markdown_dir = self._workdir

        # FileBasedDataWriter：MinerU 提供的写入器，自动处理目录创建、并发写入等
        self.img_writer = FileBasedDataWriter(
            os.path.join(self._workdir, self.relative_image_dir))
        self.md_writer = FileBasedDataWriter(self.markdown_dir)

        # FileBasedDataReader('') 表示"按绝对路径读取"
        self.data_reader = FileBasedDataReader('')

    def parse(self, f_path: str, reuse: bool = True) -> str:
        """
        Parse a PDF file and generate various outputs including layout, markdown, content_list, etc.

        Args:
            f_path (str): The path to the PDF file to be parsed.
            reuse (bool): If True, skips processing if the target files already exist.

        Returns:
            str: The path to the generated markdown file.

        中文学习注释：
        完整解析流程：
        1. reuse 检查：若 markdown 已存在直接返回（避免重复解析昂贵的 OCR）；
        2. 读 PDF 字节流；
        3. 自动判断解析模式：classify() 检测是扫描件还是原生 PDF；
        4. OCR 模式：用 ocr=True 调 doc_analyze + pipe_ocr_mode；
        5. 文字模式：ocr=False + pipe_txt_mode；
        6. 输出多种产物：markdown / content_list / middle.json / 调试 PDF。

        为什么自动判断模式：
        - 扫描件 PDF 不能直接提取文字，必须 OCR；
        - 原生 PDF 走 OCR 反而损失精度（OCR 不如直接读字符）；
        - classify() 通过文档元数据判断，无需用户指定。
        """

        # TODO:
        # 1. support file_list is a list of pdf urls
        # 2. parallel parsing

        print(f'Processing file: {f_path}')

        # 中文学习注释：用 splitext 拿不带后缀的文件名，作为所有输出文件的前缀
        file_name_no_suffix = os.path.splitext(os.path.basename(f_path))[0]
        entry_md_file = os.path.join(self.markdown_dir,
                                     f'{file_name_no_suffix}.md')

        if reuse and os.path.exists(entry_md_file):
            print(f'File {entry_md_file} already exists. Skipping processing.')
            return entry_md_file

        pdf_bytes = self.data_reader.read(f_path)

        ds = PymuDocDataset(pdf_bytes)

        # inference
        # 中文学习注释：classify() 自动判断是 OCR 还是文字 PDF
        if ds.classify() == SupportedPdfParseMethod.OCR:
            infer_result = ds.apply(doc_analyze, ocr=True)

            # pipeline
            pipe_result = infer_result.pipe_ocr_mode(self.img_writer)

        else:
            infer_result = ds.apply(doc_analyze, ocr=False)

            # pipeline
            pipe_result = infer_result.pipe_txt_mode(self.img_writer)

        # draw model result on each page
        # 中文学习注释：以下三个 draw_xxx 输出可视化 PDF，便于调试解析效果（非必须，但很有用）
        infer_result.draw_model(
            os.path.join(self.markdown_dir,
                         f'{file_name_no_suffix}_model.pdf'))

        # draw layout result on each page
        pipe_result.draw_layout(
            os.path.join(self.markdown_dir,
                         f'{file_name_no_suffix}_layout.pdf'))

        # draw spans result on each page
        pipe_result.draw_span(
            os.path.join(self.markdown_dir,
                         f'{file_name_no_suffix}_spans.pdf'))

        # dump markdown
        # 中文学习注释：主输出 markdown（含图片相对路径引用 images/xxx.png）
        pipe_result.dump_md(self.md_writer, f'{file_name_no_suffix}.md',
                            self.relative_image_dir)

        # dump content list
        # content_list.json：结构化的内容元素列表（每个段落/表格/图片各占一项），便于程序处理
        pipe_result.dump_content_list(
            self.md_writer, f'{file_name_no_suffix}_content_list.json',
            self.relative_image_dir)

        # dump middle json
        # middle.json：MinerU 内部中间结构，用于调试和高级用法
        pipe_result.dump_middle_json(self.md_writer,
                                     f'{file_name_no_suffix}_middle.json')

        print(f'Finished processing file: {f_path}')

        return entry_md_file
