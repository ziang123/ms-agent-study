"""
中文学习注释（模块概览）：
本模块封装 Google Imagen / Gemini 多模态模型的图像生成能力。

为什么独立成模块：
- ImageGenerator 子系统支持多种后端（DS / MS / Google），每个独立模块；
- Google API 走 google.genai SDK，调用方式与 OpenAI / DashScope 不同；
- 集中处理 Google 特有的 client 初始化、response.parts 解析。

架构意义：
- 与 ds_image_gen / ms_image_gen 并列，构成多源图像生成栈；
- 通过 config.tools.image_generator 选择具体后端。
"""
import os
import uuid


class GoogleImageGenerator:
    """Google Imagen / Gemini 图像生成器。

    中文学习注释：
    薄封装：把 google.genai SDK 调用包装成 generate_image 异步方法。

    字段含义：
    - config：完整的 ms-agent 配置，按 config.tools.image_generator 取本组件配置；
    - temp_dir：图像存储目录，每次生成的图都用 uuid 命名避免冲突。

    设计取舍：
    - 仅实现 generate_image，无 generate_video 等其他模态（与基类约定一致）；
    - api_key 通过 config 注入而非环境变量：方便多 key 轮换（按 agent 配置不同 key）。
    """

    def __init__(self, config, temp_dir):
        self.config = config
        self.temp_dir = temp_dir
        # mkdir 兜底：避免后续保存时因目录不存在报错
        os.makedirs(self.temp_dir, exist_ok=True)

    async def generate_image(self,
                             positive_prompt,
                             negative_prompt=None,
                             **kwargs):
        """生成单张图像并保存到 temp_dir。

        中文学习注释：
        生成流程：
        1. 从 config 取 api_key 和 model；
        2. 用 uuid 生成短文件名（避免长 prompt 导致路径过长）；
        3. 调 generate_content；
        4. 遍历 response.parts 找第一个图像数据；
        5. 保存到 .png 并返回路径。

        注意：negative_prompt 暂未生效（Google API 当前不直接支持）。
        TODO 标记：标记本方法尚未充分测试。
        """
        # TODO not tested
        from google import genai
        image_generator = self.config.tools.image_generator
        api_key = image_generator.api_key
        model_id = image_generator.model
        assert api_key is not None
        # uuid 前 8 位：足够单进程内唯一，比完整 uuid 短易管理
        task_id = str(uuid.uuid4())[:8]
        output_file = os.path.join(self.temp_dir, f'{task_id}.png')
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_id,
            contents=[positive_prompt],
        )

        # response.parts 可能含多种类型（文本、图像），找第一个图像保存
        for part in response.parts:
            if part.inline_data is not None:
                image = part.as_image()
                image.save(output_file)
                return output_file

        # 没找到图像：返回错误信息（含原始 parts 便于调试）
        return f'No image returned, check response.parts: {response.parts}'
