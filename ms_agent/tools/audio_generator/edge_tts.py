"""
中文学习注释（模块概览）：
本模块封装 Microsoft Edge TTS（免费 cloud TTS）的音频生成能力。

为什么独立成模块：
- AudioGenerator 子系统支持多后端，Edge TTS 是免费高质量选项；
- edge_tts 库走流式 stream API，与其他 TTS 调用方式不同；
- 集中处理 Edge TTS 特有的 voice/rate/pitch 参数。

架构意义：
- 与 audio_gen（自研 / 通用）并列，提供经济实惠的 TTS 选项；
- 默认中文男声（zh-CN-YunjianNeural）：覆盖最常见的中文播报场景。
"""
import os
import uuid


class EdgeTTSGenerator:
    """Microsoft Edge TTS 包装器。

    中文学习注释：
    薄封装：把 edge_tts 库的流式 API 包装为 generate_audio 异步方法。

    字段含义：
    - config：完整 ms-agent 配置（本类未使用但保留接口一致性）；
    - temp_dir：mp3 文件存储目录。

    为什么不在 __init__ 中 mkdir：
    - generate_audio 中再 mkdir 更灵活：用户可能动态改 temp_dir；
    - 与其他 generator 行为一致（懒创建）。
    """

    def __init__(self, config, temp_dir):
        self.config = config
        self.temp_dir = temp_dir

    async def generate_audio(self, text, **kwargs):
        """生成 mp3 音频并返回路径。

        中文学习注释：
        简单委托给 edge_tts_generate 静态方法，自己只负责 task_id 生成和路径计算。
        """
        # uuid 前 8 位文件名：避免长文本导致路径冲突或过长
        task_id = str(uuid.uuid4())[:8]
        output_file = os.path.join(self.temp_dir, f'{task_id}.mp3')
        await self.edge_tts_generate(text, output_file, **kwargs)
        return output_file

    @staticmethod
    async def edge_tts_generate(text,
                                output_file,
                                speaker='zh-CN-YunjianNeural',
                                rate='+0%',
                                pitch='+0Hz'):
        """实际调用 edge_tts 的核心逻辑。

        中文学习注释：
        参数说明：
        - speaker：voice id，默认中文男声（zh-CN-YunjianNeural 是 Edge TTS 中文最自然的）；
        - rate：语速调整（'+10%' 加速 10%，'-10%' 减速）；
        - pitch：音调调整（'+10Hz' / '-10Hz'）。

        关键技巧：
        1. 移除方括号：[/] 在某些 SSML 解析器中是控制符，会被吞掉或报错，统一去掉；
        2. 流式收集：edge_tts.stream() 返回多种类型的 chunk（audio/word boundary 等），只取 audio；
        3. assert 非空：edge_tts 偶尔返回空数据（网络故障），快速 fail 比写出空 mp3 强。
        """
        import edge_tts
        # 输出目录懒创建，避免要求调用方提前 mkdir
        output_dir = os.path.dirname(output_file) or '.'
        os.makedirs(output_dir, exist_ok=True)
        # 中文学习注释：方括号在 SSML 中是控制符，去掉避免被解析器吞掉
        text = text.replace('[', '').replace(']', '')
        communicate = edge_tts.Communicate(
            text=text, voice=speaker, rate=rate, pitch=pitch)

        # 流式收集 audio chunks：跳过非 audio 类型（如 word boundary 事件）
        audio_data = b''
        async for chunk in communicate.stream():
            if chunk['type'] == 'audio':
                audio_data += chunk['data']

        # 中文学习注释：fast-fail 检查，避免写出 0 字节的损坏 mp3
        assert len(
            audio_data
        ) > 0, 'Audio generation failed: no data received from edge_tts.'
        with open(output_file, 'wb') as f:
            f.write(audio_data)
