"""
中文学习注释（模块概览）：
本模块定义 VideoGenerator 工具——把"视频生成"暴露为 LLM 可调用的标准 tool。

为什么独立成模块：
- ms-agent 的多模态生成栈需要"文生视频"工具供 LLM 调用；
- 通过 ToolBase 继承获得 ToolManager 的统一管理；
- 当前主要支持 dashscope（DashScope DSVideoGenerator），未来可扩展。

架构意义：
- 与 audio_generator / image_generator 结构对称：三类多模态工具的统一抽象；
- 工具 schema 故意简单：只暴露 prompt + seconds 两个参数，避免 LLM 出错。
"""
import os
from typing import Any, Dict

from ms_agent.llm.utils import Tool
from ms_agent.tools.base import ToolBase


class VideoGenerator(ToolBase):
    """视频生成工具：把 T2V 模型暴露为 LLM 可调用 tool。

    中文学习注释：
    与 AudioGenerator / ImageGenerator 结构高度对称，遵循相同模式：
    - __init__ 中按 config.type 选择具体后端；
    - _get_tools_inner 暴露 LLM 可见的 schema；
    - call_tool 路由到 generate_video。
    """

    def __init__(self, config):
        super().__init__(config)
        self.temp_dir = os.path.join(self.output_dir, '.temp',
                                     'video_generator')
        os.makedirs(self.temp_dir, exist_ok=True)
        video_generator = self.config.video_generator
        if video_generator.type == 'dashscope':
            from .ds_video_gen import DSVideoGenerator
            self.generator = DSVideoGenerator(self.config, self.temp_dir)
        else:
            # 中文学习注释：未支持的后端显式 NotImplementedError，避免运行时才发现
            raise NotImplementedError()

    async def connect(self) -> None:
        """ToolBase 协议要求的连接钩子，无需建立连接。"""
        pass

    async def _get_tools_inner(self) -> Dict[str, Any]:
        """暴露给 LLM 的工具 schema。

        中文学习注释：
        seconds 参数注释为"4/8/12"是 dashscope T2V 的支持时长；
        硬编码在 description 中是为了让 LLM 直接看到，不传非法值。
        """
        return {
            'video_generator': [
                Tool(
                    tool_name='generate_video',
                    server_name='video_generator',
                    description=
                    'Generate a video with a positive prompt, and return the video file path.',
                    parameters={
                        'type': 'object',
                        'properties': {
                            'positive_prompt': {
                                'type': 'string',
                                'description':
                                'The prompt to generate the image.'
                            },
                            'seconds': {
                                'type':
                                'integer',
                                'description':
                                'The generated video seconds, supported is 4/8/12'
                            }
                        },
                        'required': ['positive_prompt'],
                        'additionalProperties': False
                    })
            ]
        }

    async def generate_video(self, positive_prompt, **kwargs):
        """薄封装：转发给内部 generator。"""
        return await self.generator.generate_video(positive_prompt, **kwargs)

    async def call_tool(self, server_name: str, *, tool_name: str,
                        tool_args: dict) -> str:
        """ToolBase 的执行入口：路由到 generate_video。"""
        return await self.generate_video(**tool_args)
