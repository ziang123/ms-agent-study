"""
中文学习注释（模块概览）：
本模块定义 ImageGenerator 工具——把"图像生成"暴露为 LLM 可调用的标准 tool。

为什么独立成模块：
- ms-agent 的多模态生成栈需要"文生图"工具供 LLM 调用；
- 支持多个后端（modelscope / dashscope / google），让用户按 config 切换；
- 通过 ToolBase 继承获得统一的工具调用、并发限流。

架构意义：
- 与 audio_generator / video_generator 结构对称：三类多模态工具统一抽象；
- 比 audio/video 多支持一种后端（google）：因为图像 API 选择更丰富。
"""
import os
from typing import Any, Dict

from ms_agent.llm.utils import Tool
from ms_agent.tools.base import ToolBase


class ImageGenerator(ToolBase):
    """图像生成工具：把 T2I 模型暴露为 LLM 可调用 tool。

    中文学习注释：
    支持的三个后端：
    - modelscope：MSImageGenerator，使用 ModelScope 平台模型；
    - dashscope：DSImageGenerator，使用阿里 DashScope；
    - google：GoogleImageGenerator，使用 Google Imagen / Gemini。

    选择策略：通过 config.image_generator.type 字符串路由到具体实现。
    """

    def __init__(self, config):
        super().__init__(config)
        self.temp_dir = os.path.join(self.output_dir, '.temp',
                                     'image_generator')
        os.makedirs(self.temp_dir, exist_ok=True)
        image_generator = self.config.image_generator
        # 中文学习注释：按 config.type 路由 + 懒导入，避免一次性加载全部 SDK
        if image_generator.type == 'modelscope':
            from .ms_image_gen import MSImageGenerator
            self.generator = MSImageGenerator(self.config, self.temp_dir)
        elif image_generator.type == 'dashscope':
            from .ds_image_gen import DSImageGenerator
            self.generator = DSImageGenerator(self.config, self.temp_dir)
        elif image_generator.type == 'google':
            from .google_image_gen import GoogleImageGenerator
            self.generator = GoogleImageGenerator(self.config, self.temp_dir)
        else:
            raise NotImplementedError()

    async def connect(self) -> None:
        """ToolBase 协议要求的连接钩子，无需建立连接。"""
        pass

    async def _get_tools_inner(self) -> Dict[str, Any]:
        """暴露给 LLM 的工具 schema。

        中文学习注释：
        故意只暴露 positive_prompt 一个参数：
        - LLM 容易拼错复杂参数（如 negative_prompt 大多数场景用不上）；
        - negative_prompt 通过 generate_image 内部接受，但不暴露给 LLM；
        - 设计哲学："对 LLM 简单，对开发者灵活"。
        """
        return {
            'image_generator': [
                Tool(
                    tool_name='generate_image',
                    server_name='image_generator',
                    description=
                    'Generate an image with a positive prompt, and return the image file path.',
                    parameters={
                        'type': 'object',
                        'properties': {
                            'positive_prompt': {
                                'type': 'string',
                                'description':
                                'The prompt to generate the image.'
                            }
                        },
                        'required': ['positive_prompt'],
                        'additionalProperties': False
                    })
            ]
        }

    async def generate_image(self,
                             positive_prompt,
                             negative_prompt=None,
                             **kwargs):
        """薄封装：转发给内部 generator。

        中文学习注释：保留 negative_prompt 参数：开发者可手动调用，但 LLM 看不到。
        """
        return await self.generator.generate_image(positive_prompt,
                                                   negative_prompt, **kwargs)

    async def call_tool(self, server_name: str, *, tool_name: str,
                        tool_args: dict) -> str:
        """ToolBase 的执行入口：路由到 generate_image。"""
        return await self.generate_image(**tool_args)
