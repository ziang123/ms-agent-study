"""
中文学习注释（模块概览）：
本模块定义 AudioGenerator 工具——把"音频生成"暴露为 LLM 可调用的标准 tool。

为什么独立成模块：
- ms-agent 的多模态生成需要把"生成音频"作为 LLM 工具，让模型按需调用；
- 不同 TTS 后端（edge_tts / 自研等）通过 config.audio_generator.type 选择；
- 通过 ToolBase 继承获得统一的工具调用、并发限流能力。

架构意义：
- 在 audio_generator 子包中是"对外接口"，封装具体后端；
- 与 image_generator / video_generator 平行，三者结构高度对称（便于学习与扩展）。
"""
import os
from typing import Any, Dict

from ms_agent.llm.utils import Tool
from ms_agent.tools.base import ToolBase


class AudioGenerator(ToolBase):
    """音频生成工具：把 TTS 暴露为 LLM 可调用 tool。

    中文学习注释：
    继承 ToolBase 让本类自动获得 ToolManager 的注册、并发控制等能力。

    字段含义：
    - temp_dir：音频文件存储目录，按 output_dir/.temp/audio_generator 约定；
    - generator：实际 TTS 实现（如 EdgeTTSGenerator），按 config 选择。

    设计取舍：
    - 当前只支持 edge_tts，其他后端通过 NotImplementedError 显式拒绝（避免悄悄失败）；
    - 把 import 放分支内：避免未配置的后端的依赖被强制安装。
    """

    def __init__(self, config):
        super().__init__(config)
        # 中文学习注释：临时目录约定，与 image/video 一致便于运维
        self.temp_dir = os.path.join(self.output_dir, '.temp',
                                     'audio_generator')
        os.makedirs(self.temp_dir, exist_ok=True)
        audio_generator = self.config.audio_generator
        if audio_generator.type == 'edge_tts':
            from .edge_tts import EdgeTTSGenerator
            self.generator = EdgeTTSGenerator(self.config, self.temp_dir)
        else:
            # 未支持的后端立即报错，避免运行时才发现
            raise NotImplementedError()

    async def connect(self) -> None:
        """ToolBase 协议要求的连接钩子，无需建立连接。"""
        pass

    async def _get_tools_inner(self) -> Dict[str, Any]:
        """暴露给 LLM 的工具 schema。

        中文学习注释：
        参数 schema 故意简单：只接受 text 字符串，避免 LLM 拼复杂参数出错。
        其他参数（speaker/rate/pitch）通过 config 静态配置，不暴露给 LLM。
        """
        return {
            'audio_generator': [
                Tool(
                    tool_name='generate_audio',
                    server_name='audio_generator',
                    description=
                    'Generate audio with a prompt, and return the audio file path.',
                    parameters={
                        'type': 'object',
                        'properties': {
                            'text': {
                                'type': 'string',
                                'description': 'The text to generate speech'
                            },
                        },
                        'required': ['text'],
                        'additionalProperties': False
                    })
            ]
        }

    async def generate_audio(self, text, **kwargs):
        """薄封装：转发给内部 generator。"""
        return await self.generator.generate_audio(text, **kwargs)

    async def call_tool(self, server_name: str, *, tool_name: str,
                        tool_args: dict) -> str:
        """ToolBase 的执行入口：路由到 generate_audio。

        中文学习注释：
        本类只暴露一个 tool，所以无需按 tool_name 分发；
        如果未来加更多工具，需要在这里加 if/elif。
        """
        return await self.generate_audio(**tool_args)
