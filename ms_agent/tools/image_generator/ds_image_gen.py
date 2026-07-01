"""
中文学习注释（模块概览）：
本模块封装阿里 DashScope 的图像生成（DS = DashScope）调用。

为什么独立成模块：
- DashScope 提供国内访问稳定的图像生成 API；
- 调用方式与 OpenAI / ModelScope 不同（用 chat/completions 接口走多模态 inline data）；
- 集中处理 DashScope 特有的 dashscope_extend_params / image_config 等参数。

架构意义：
- 与 ms_image_gen / google_image_gen 平行，构成 ImageGenerator 的多源后端栈；
- 用 aiohttp 异步 HTTP 调用，避免阻塞 agent 事件循环。
"""
import os
import uuid
from io import BytesIO

from PIL import Image


class DSImageGenerator:
    """DashScope 图像生成器。

    中文学习注释：
    薄封装：直接走 DashScope 的 chat/completions 接口（兼容 OpenAI 协议但带扩展字段）。

    特殊设计：
    - dashscope_extend_params + using_native_protocol：让 chat/completions 接口能返回图像；
    - aspect_ratio：控制输出图像的长宽比（'16:9' / '1:1' / '9:16' 等）。
    """

    def __init__(self, config, temp_dir):
        self.config = config
        self.temp_dir = temp_dir
        os.makedirs(self.temp_dir, exist_ok=True)

    async def generate_image(self,
                             positive_prompt,
                             negative_prompt=None,
                             size=None,
                             ratio=None,
                             **kwargs):
        """生成图像并保存到 temp_dir。

        中文学习注释：
        流程：
        1. 拼 base_url（用户可覆盖，否则用 DashScope 默认）；
        2. 构造请求体：DashScope 用扩展协议让 chat 接口返回 inline image；
        3. POST 拿到 inline image URL；
        4. GET 下载图像并保存为 PNG。

        异常处理：
        - resp.raise_for_status：HTTP 错误立刻抛；
        - KeyError 兜底：data 结构变化时返回原始 response 便于调试。
        """
        import aiohttp
        image_generator = self.config.tools.image_generator
        # 中文学习注释：strip('/') 防止 base_url 末尾多 / 导致拼接出 // 的非法 URL
        base_url = (
            getattr(image_generator, 'base_url', None)
            or 'https://dashscope.aliyuncs.com/compatible-mode').strip('/')
        api_key = image_generator.api_key
        model_id = image_generator.model
        assert api_key is not None
        task_id = str(uuid.uuid4())[:8]
        output_file = os.path.join(self.temp_dir, f'{task_id}.png')

        headers = {
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json',
        }

        base_url = f'{base_url}/v1/chat/completions'

        # 中文学习注释：DashScope 扩展协议——通过 chat/completions 接口返回多模态结果
        # provider='b' + using_native_protocol 是 DashScope 文档要求的关键字段
        request_body = {
            'model': model_id,
            'dashscope_extend_params': {
                'provider': 'b',
                'using_native_protocol': True
            },
            'stream': False,
            'contents': {
                'role': 'USER',
                'parts': {
                    'text': positive_prompt
                }
            },
            'generationConfig': {
                # responseModalities 声明要文本+图像（必填）
                'responseModalities': ['TEXT', 'IMAGE'],
                'image_config': {
                    'aspect_ratio': ratio,
                },
            }
        }

        # 中文学习注释：用 async with 保证 session 自动关闭，避免连接泄漏
        async with aiohttp.ClientSession() as session:
            async with session.post(
                    base_url, headers=headers, json=request_body) as resp:
                resp.raise_for_status()
                data = await resp.json()

                try:
                    # 取 candidates[0]→content→parts[-1]→inlineData→data：DashScope 嵌套较深
                    image_url = data['candidates'][0]['content']['parts'][-1][
                        'inlineData']['data']
                    async with session.get(image_url) as img_resp:
                        img_content = await img_resp.read()
                        # 用 PIL 解码并保存：兼容 PNG / JPEG，自动处理格式
                        image = Image.open(BytesIO(img_content))
                        image.save(output_file)
                        return output_file
                except KeyError:
                    # 接口变更或异常响应：返回原始 data 便于诊断
                    return f'No image data found in response: {data}'
