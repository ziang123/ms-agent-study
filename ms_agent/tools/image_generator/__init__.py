"""
中文学习注释（模块概览）：
本模块是图像生成子工具集的入口，统一暴露多种文生图后端。

为什么独立成子包：
- ms-agent 在多模态报告生成场景需要"插图"（统计图、概念图、装饰图）；
- 不同后端有不同特性：DS（DeepSeek 多模态）、Google（Imagen）、MS（ModelScope）等；
- 通过 ImageGenerator 基类统一接口，业务可按 config 切换。

架构意义：
- 与 audio_generator / video_generator 构成 ms-agent 多模态生成能力栈；
- 图像生成通常是异步耗时操作，封装在子包便于专门管理。
"""
from .ds_image_gen import DSImageGenerator
from .google_image_gen import GoogleImageGenerator
from .image_gen import ImageGenerator
from .ms_image_gen import MSImageGenerator
