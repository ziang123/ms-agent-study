"""
中文学习注释（模块概览）：
本模块是音频生成子工具集的入口，统一暴露多种 TTS（文本转语音）实现。

为什么独立成子包：
- ms-agent 在多模态报告生成场景需要 TTS（如把研究报告转成播客）；
- 把不同 TTS 引擎（自研 AudioGenerator / 微软 EdgeTTS）封装成统一接口；
- 让上层无需关心引擎差异，按 config 切换即可。

架构意义：
- 与 image_generator / video_generator 平行：构成 ms-agent 的多模态生成能力栈；
- 通过统一基类（AudioGenerator）实现"生成-存储-引用"标准流程。
"""
from .audio_gen import AudioGenerator
from .edge_tts import EdgeTTSGenerator
