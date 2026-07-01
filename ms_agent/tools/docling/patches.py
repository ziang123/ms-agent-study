# flake8: noqa
"""
中文学习注释（模块概览）：
本模块是 docling 库的"猴子补丁集合"，目的是修正/增强 docling 在中国大陆环境的可用性。

为什么独立成模块：
- docling 默认从 HuggingFace 下载模型，国内访问慢且不稳定，需要替换为 ModelScope；
- docling 默认的 HTML 图片处理对 src 不严格，且不支持 data: URI 内嵌图片，需要打补丁；
- docling 内部 HTTP 调用没有默认超时，可能挂起整个流水线，需要补丁强制超时。

架构意义：
- 不修改 docling 源码，通过运行时替换函数实现"局部修复"——这是与第三方库解耦协作的常见手法；
- 模型下载补丁让 docling 与 ModelScope 模型仓库无缝集成，是 ms-agent 框架本土化的关键；
- HTML 处理补丁支持更多图片来源（data URI、相对 URL），提升网页解析覆盖率。

补丁应用通常在 docling 初始化前调用，把模块函数赋值给 docling 内部对应的方法。
"""
import sys
from pathlib import Path

from bs4 import Tag
from docling_core.types import DoclingDocument
from docling_core.types.doc import DocItemLabel, ImageRef
from ms_agent.utils.logger import get_logger
from ms_agent.utils.utils import (load_image_from_uri_to_pil,
                                  load_image_from_url_to_pil, validate_url)

logger = get_logger()


def html_handle_figure(self, element: Tag, doc: DoclingDocument) -> None:
    """
    Patch the `docling.backend.html_backend.HTMLDocumentBackend.handle_figure` method.

    中文学习注释：
    替换 docling HTML 后端的 figure 处理函数，关键增强：
    1. 支持 data: URI（base64 内嵌图片），原版只处理 http URL；
    2. 支持相对 URL（通过 validate_url 解析为绝对 URL），让网页内引用的相对路径图也能加载；
    3. 提取 DPI 信息，写入 ImageRef，让后续渲染保持原图清晰度；
    4. 处理 figcaption 子元素并作为图片说明，保留语义结构。

    为什么用 self 作为第一个参数：
    这是猴子补丁的标准模式——函数会被绑定到 HTMLDocumentBackend 实例上，
    所以 self 必须存在以保持方法签名兼容。
    """
    logger.debug(
        f'Patching HTMLDocumentBackend.handle_figure for {doc.origin.filename}'
    )

    img_element: Tag = element.find('img')
    if isinstance(img_element, Tag):
        img_url = img_element.attrs.get('src', None)
    else:
        img_url = None

    if img_url:
        if img_url.startswith('data:'):
            img_pil = load_image_from_uri_to_pil(img_url)  # data: URI 直接转 PIL，无需网络请求。
        else:
            if not img_url.startswith('http'):
                img_url = validate_url(img_url=img_url, backend=self)  # 相对路径转绝对，需要 backend 提供 base URL 上下文。
            img_pil = load_image_from_url_to_pil(
                img_url) if img_url.startswith('http') else None
    else:
        img_pil = None

    dpi: int = int(img_pil.info.get('dpi', (96, 96))[0]) if img_pil else 96  # PIL info 缺 dpi 时回退 96（屏幕标准）。
    img_ref: ImageRef = None
    if img_pil:
        img_ref = ImageRef.from_pil(
            image=img_pil,
            dpi=dpi,
        )

    contains_captions = element.find(['figcaption'])
    if isinstance(contains_captions, Tag):
        texts = []
        for item in contains_captions:
            texts.append(item.text)

        fig_caption = doc.add_text(
            label=DocItemLabel.CAPTION,
            text=(''.join(texts)).strip(),  # 拼接 figcaption 内所有文本节点，去掉首尾空白。
            content_layer=self.content_layer,
        )
        doc.add_picture(
            annotations=[],
            image=img_ref,
            parent=self.parents[self.level],
            caption=fig_caption,
            content_layer=self.content_layer,
        )
    else:
        doc.add_picture(
            annotations=[],
            image=img_ref,
            parent=self.parents[self.level],
            caption=None,
            content_layer=self.content_layer,
        )


def html_handle_image(self, element: Tag, doc: DoclingDocument) -> None:
    """
    Patch the `docling.backend.html_backend.HTMLDocumentBackend.handle_image` method to use the custom.

    中文学习注释：
    与 html_handle_figure 类似，但处理裸 <img> 标签（不在 <figure> 内）。
    没有 figcaption 处理，因为 <img> 本身不带说明子元素。
    """
    logger.debug(
        f'Patching HTMLDocumentBackend.handle_image for {doc.origin.filename}')

    # Get the image from element
    img_url: str = element.attrs.get('src', None)

    if img_url:
        if img_url.startswith('data:'):
            img_pil = load_image_from_uri_to_pil(img_url)
        else:
            if not img_url.startswith('http'):
                img_url = validate_url(img_url=img_url, backend=self)
            img_pil = load_image_from_url_to_pil(img_url)
    else:
        img_pil = None

    dpi: int = int(img_pil.info.get('dpi', (96, 96))[0]) if img_pil else 96

    img_ref: ImageRef = None
    if img_pil:
        img_ref = ImageRef.from_pil(
            image=img_pil,
            dpi=dpi,
        )

    doc.add_picture(
        annotations=[],
        image=img_ref,
        parent=self.parents[self.level],
        caption=None,
        prov=None,
        content_layer=self.content_layer,
    )


def download_models_ms(
    local_dir=None,
    force: bool = False,
    progress: bool = False,
) -> Path:
    """中文学习注释：
    替换 docling 的模型下载函数，从 ModelScope 下载而非 HuggingFace。

    保持函数签名（local_dir/force/progress 等参数），即使部分参数未使用——这是猴子补丁的兼容性要求。
    snapshot_download 会自动处理缓存和断点续传，不需要手动实现 force 逻辑。
    """
    from modelscope import snapshot_download

    model_id: str = 'ms-agent/docling-models'
    logger.info(f'Downloading or reloading {model_id} from ModelScope Hub ...')
    download_path: str = snapshot_download(model_id=model_id)
    return Path(download_path)


def download_models_pic_classifier_ms(
    local_dir=None,
    force: bool = False,
    progress: bool = False,
) -> Path:
    """中文学习注释：图像分类模型的下载补丁，与 download_models_ms 同样的设计。"""
    from modelscope import snapshot_download

    model_id: str = 'ms-agent/DocumentFigureClassifier'
    logger.info(f'Downloading or reloading {model_id} from ModelScope Hub ...')
    download_path: str = snapshot_download(model_id=model_id)
    return Path(download_path)


def patch_easyocr_models():
    """
    Patch EasyOCR models URLs to use ModelScope Hub.

    中文学习注释：
    EasyOCR 默认从其官方仓库下载模型权重（国外服务器），在国内可能慢或失败。
    通过修改 detection_models / recognition_models 字典中的 URL，让 EasyOCR 从 ModelScope 下载。

    覆盖的语言/检测器：
    - 检测：craft / dbnet18 / dbnet50（分别是不同精度/速度权衡）；
    - 识别：英文（english_g2）、拉丁文、中文简体（zh_sim_g2）、日韩、印度文等。

    为什么必须先 patch 再用：
    EasyOCR 在首次实例化时根据这些字典下载模型，patch 必须在 import 后但实例化前应用。
    """
    from easyocr.config import detection_models, recognition_models

    logger.info('Patching EasyOCR models URLs for ModelScope...')

    # Patch detection models
    detection_models['craft'][
        'url'] = 'https://modelscope.cn/models/ms-agent/craft_mlt_25k/resolve/master/craft_mlt_25k.zip'
    detection_models['dbnet18'][
        'url'] = 'https://modelscope.cn/models/ms-agent/pretrained_ic15_res18/resolve/master/pretrained_ic15_res18.zip'
    detection_models['dbnet50'][
        'url'] = 'https://modelscope.cn/models/ms-agent/pretrained_ic15_res50/resolve/master/pretrained_ic15_res50.zip'

    # Patch recognition models
    recognition_models['gen2']['english_g2'][
        'url'] = 'https://modelscope.cn/models/ms-agent/english_g2/resolve/master/english_g2.zip'
    recognition_models['gen2']['latin_g2'][
        'url'] = 'https://modelscope.cn/models/ms-agent/latin_g2/resolve/master/latin_g2.zip'
    recognition_models['gen2']['zh_sim_g2'][
        'url'] = 'https://modelscope.cn/models/ms-agent/zh_sim_g2/resolve/master/zh_sim_g2.zip'
    recognition_models['gen2']['japanese_g2'][
        'url'] = 'https://modelscope.cn/models/ms-agent/japanese_g2/resolve/master/japanese_g2.zip'
    recognition_models['gen2']['korean_g2'][
        'url'] = 'https://modelscope.cn/models/ms-agent/korean_g2/resolve/master/korean_g2.zip'
    recognition_models['gen2']['telugu_g2'][
        'url'] = 'https://modelscope.cn/models/ms-agent/telugu_g2/resolve/master/telugu_g2.zip'
    recognition_models['gen2']['kannada_g2'][
        'url'] = 'https://modelscope.cn/models/ms-agent/kannada_g2/resolve/master/kannada_g2.zip'
    recognition_models['gen2']['cyrillic_g2'][
        'url'] = 'https://modelscope.cn/models/ms-agent/cyrillic_g2/resolve/master/cyrillic_g2.zip'


def requests_get_with_timeout(
    *args,
    _original_requests_get=sys.modules['requests'].get,
    **kwargs
):  # yapf: disable
    """
    Wrapper for requests.get that enforces a default timeout if none is provided.
    This is used to patch docling_core.utils.file.requests.get only.

    中文学习注释：
    给 requests.get 强加默认超时（连接 10 秒，读取 30 秒）。

    设计巧思：
    1. _original_requests_get 用默认参数捕获原始函数：在模块导入时计算一次，避免每次调用都查找；
    2. 这种"参数固定"方式比闭包简单，且能避免循环引用；
    3. 只在用户没传 timeout 或传了 None 时设置：尊重用户显式指定的超时配置。

    为什么需要：
    docling 内部的 requests.get 没设超时，遇到慢服务器会无限等待，
    导致整个文档处理流水线挂住。强制超时确保即使个别 URL 失败也不影响整体。
    """
    if 'timeout' not in kwargs or kwargs['timeout'] is None:
        kwargs['timeout'] = (10, 30)  # (connect_timeout, read_timeout)：连接快但读取允许慢一些。

    return _original_requests_get(*args, **kwargs)
