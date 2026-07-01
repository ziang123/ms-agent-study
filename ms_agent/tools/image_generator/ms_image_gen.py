"""
中文学习注释（模块概览）：
本模块封装 ModelScope 平台的图像生成 API（MS = ModelScope）。

为什么独立成模块：
- ModelScope 平台聚合多个开源 T2I 模型（FLUX / SD-XL / Kolors 等）；
- 走异步任务模式：先 POST 提交任务拿 task_id，再轮询拿结果；
- 与 DashScope（同步 inline）、Google（同步 API）调用模式不同，独立成模块更清晰。

架构意义：
- 在 ImageGenerator 子系统中是"国内开源模型"的入口；
- 异步任务 + 指数退避轮询：典型的长任务 API 集成模式。
"""
import asyncio
import os
import uuid
from io import BytesIO

import json
from PIL import Image


class MSImageGenerator:
    """ModelScope 图像生成器。

    中文学习注释：
    与 DSImageGenerator 关键区别：MS 用异步任务模式，需要轮询。

    异步任务流程：
    1. POST /v1/images/generations 带 X-ModelScope-Async-Mode:true → 拿 task_id；
    2. 轮询 GET /v1/tasks/{task_id} 直到 SUCCEED/FAILED；
    3. SUCCEED 时下载 output_images[0]；
    4. 设置最大等待时间 + 指数退避，避免无限等待 + 高频压力。
    """

    def __init__(self, config, temp_dir):
        self.config = config
        self.temp_dir = temp_dir
        os.makedirs(self.temp_dir, exist_ok=True)

    async def generate_image(self,
                             positive_prompt,
                             negative_prompt=None,
                             size=None,
                             **kwargs):
        """通过 ModelScope 异步任务模式生成图像。

        中文学习注释：
        关键设计：
        - max_wait_time=600（10 分钟）：图像生成可能很慢，给足时间；
        - poll_interval=2 起步，1.5 倍退避，最大 10 秒：早期快查、后期省压力；
        - 任务失败时返回错误而非抛异常：保持工具调用契约。

        ensure_ascii=False：避免 Unicode prompt 被转义成 \\uxxxx，便于调试 + 节省字节。
        """
        import aiohttp
        image_generator = self.config.tools.image_generator
        base_url = (getattr(image_generator, 'base_url', None)
                    or 'https://api-inference.modelscope.cn').strip('/')
        api_key = image_generator.api_key
        model_id = image_generator.model
        assert api_key is not None
        output_file = os.path.join(self.temp_dir,
                                   f'{str(uuid.uuid4())[:8]}.png')

        headers = {
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json',
        }

        async with aiohttp.ClientSession() as session:
            # 第一步：提交异步任务
            # 中文学习注释：X-ModelScope-Async-Mode:true 是异步模式的关键 header
            async with session.post(
                    f'{base_url}/v1/images/generations',
                    headers={
                        **headers, 'X-ModelScope-Async-Mode': 'true'
                    },
                    data=json.dumps(
                        {
                            'model': model_id,
                            'prompt': positive_prompt,
                            'negative_prompt': negative_prompt or '',
                            'size': size or '',
                        },
                        ensure_ascii=False)) as resp:
                resp.raise_for_status()
                task_id = (await resp.json())['task_id']

            # 第二步：轮询任务状态（指数退避 + 最大超时）
            max_wait_time = 600  # 10 min
            poll_interval = 2
            max_poll_interval = 10
            elapsed_time = 0

            while elapsed_time < max_wait_time:
                # 中文学习注释：先 sleep 再查：避免刚提交就 hit GET（一定还没好）
                await asyncio.sleep(poll_interval)
                elapsed_time += poll_interval

                async with session.get(
                        f'{base_url}/v1/tasks/{task_id}',
                        headers={
                            **headers, 'X-ModelScope-Task-Type':
                            'image_generation'
                        }) as result:
                    result.raise_for_status()
                    data = await result.json()

                    if data['task_status'] == 'SUCCEED':
                        # 成功：下载并保存 output_images[0]
                        img_url = data['output_images'][0]
                        async with session.get(img_url) as img_resp:
                            img_content = await img_resp.read()
                            image = Image.open(BytesIO(img_content))
                            image.save(output_file)
                        return output_file

                    elif data['task_status'] == 'FAILED':
                        # 失败：直接返回错误数据，不再轮询
                        return f'Generate image failed because of error: {data}'

                # 中文学习注释：每次乘 1.5 但不超过 max_poll_interval
                # 早期快速反馈（任务可能很快），后期降低压力（防止打死服务）
                poll_interval = min(poll_interval * 1.5, max_poll_interval)
            return (
                f'Retrieval timeout, consider retry the task, or waiting for '
                f'longer time(current is {max_wait_time}s).')
