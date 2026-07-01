"""
中文学习注释（模块概览）：
本模块是视频生成子工具集的入口，封装多种文本转视频实现。

为什么独立成子包：
- ms-agent 在多模态报告生成场景需要"图文 + 解说 + 视频"，视频是关键一环；
- 不同后端（DSVideoGenerator 通用 / VideoGenerator 自研）有不同特性，统一暴露便于切换；
- 视频生成通常耗时长，封装在子包便于专门管理（异步、超时、进度跟踪）。

架构意义：
- 与 audio_generator / image_generator 构成 ms-agent 多模态生成能力栈；
- 输出标准化为本地文件路径，下游可直接嵌入报告或推送给前端播放。
"""
from .ds_video_gen import DSVideoGenerator
from .video_gen import VideoGenerator
