"""
中文学习注释（模块概览）：
本模块封装阿里 DashScope 的视频生成 API（异步任务模式）。

为什么独立成模块：
- DashScope 视频生成走异步任务流程：提交任务 → 轮询 → 下载 URL；
- 视频生成耗时长（数分钟），独立处理超时和轮询逻辑；
- 集中处理 DashScope 特有的 X-DashScope-Async / async-inference 接口。

架构意义：
- 在 video_generator 子工具集中是当前唯一具体实现；
- 通过 VideoGenerator 基类被 LLM 工具系统使用；
- 异步任务 + 指数退避轮询：典型的长任务集成模式。
"""
import asyncio
import os
import uuid

from ms_agent.utils import get_logger

logger = get_logger()


class DSVideoGenerator:
    """DashScope 视频生成器。

    中文学习注释：
    完整流程：
    1. 提交任务（_generate_video）→ 拿到 task_id；
    2. 轮询任务状态（_poll_video_task）→ 直到 SUCCEEDED / FAILED；
    3. 下载视频 URL → 保存为本地 mp4 文件；
    4. 返回本地路径。

    关键设计：
    - max_wait_time=1800（30分钟）：视频生成可能很慢；
    - 下载也带重试：CDN 偶发故障也能恢复。
    """

    def __init__(self, config, temp_dir):
        self.config = config
        self.temp_dir = temp_dir
        os.makedirs(self.temp_dir, exist_ok=True)

    async def generate_video(self,
                             positive_prompt,
                             size='1280x720',
                             seconds=4):
        """生成视频并保存到 temp_dir。

        中文学习注释：
        默认 1280x720 + 4秒：兼顾质量与生成速度。
        seconds 通常支持 4/8/12 秒（DashScope 限制）。
        """
        video_generator = self.config.tools.video_generator
        base_url = (getattr(video_generator, 'base_url', None)
                    or 'https://dashscope.aliyuncs.com').strip('/')
        api_key = video_generator.api_key
        model_id = video_generator.model
        assert api_key is not None
        task_id = str(uuid.uuid4())[:8]
        output_file = os.path.join(self.temp_dir, f'{task_id}.mp4')
        video_url = await self._generate_video(base_url, api_key, model_id,
                                               positive_prompt, size, seconds)
        await self.download_video(video_url, output_file)
        return output_file

    @staticmethod
    async def download_video(video_url, output_file):
        """下载视频并保存，带指数退避重试。

        中文学习注释：
        max_retries=3：CDN 临时故障重试 3 次足够；
        2**retry_count 指数退避（2/4/8 秒）；
        最后一次仍失败则抛异常让上层处理。
        """
        import aiohttp
        max_retries = 3
        retry_count = 0

        async with aiohttp.ClientSession() as session:
            headers = {}
            while retry_count < max_retries:
                try:
                    async with session.get(
                            video_url, headers=headers) as video_resp:
                        video_resp.raise_for_status()
                        video_content = await video_resp.read()
                        with open(output_file, 'wb') as f:
                            f.write(video_content)
                        break
                except Exception as e:
                    retry_count += 1
                    if retry_count >= max_retries:
                        raise e
                    else:
                        # 中文学习注释：2^N 指数退避：第1次2s，第2次4s，第3次8s
                        await asyncio.sleep(2**retry_count)

    @staticmethod
    async def _generate_video(base_url, api_key, model, prompt, size, seconds):
        """提交视频生成任务并立即返回 video_url（轮询完成后）。

        中文学习注释：
        关键 header：
        - X-DashScope-Async: enable：开启异步模式（必须）。

        模式选择：
        - 同步模式 timeout 短，长视频会失败；
        - 异步模式可配合长 max_wait_time，更适合长任务。
        """
        import aiohttp
        base_url = base_url.strip('/')
        create_endpoint = '/api/v1/services/aigc/model-evaluation/async-inference/'

        headers = {
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json',
            'X-DashScope-Async': 'enable',
        }
        payload = {
            'model': model,
            'input': {
                'prompt': prompt,
                'size': size,
                'seconds': seconds,
            },
            'parameters': {}
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(
                    f'{base_url}{create_endpoint}', headers=headers,
                    json=payload) as resp:
                resp.raise_for_status()
                response_data = await resp.json()

                task_id = response_data['output']['task_id']
                if not task_id:
                    raise RuntimeError(
                        f'No task ID in response: {response_data}')

                # 提交完立即转入轮询阶段，调用方阻塞等待视频生成完成
                return await DSVideoGenerator._poll_video_task(
                    session, base_url, task_id, headers)

    @staticmethod
    async def _poll_video_task(session, base_url, task_id, headers):
        """轮询视频生成任务直到成功/失败/超时。

        中文学习注释：
        轮询参数：
        - max_wait_time=1800（30分钟）：视频生成最长可能 20+ 分钟；
        - poll_interval=5 起步，1.2 倍退避，最大 30 秒：早期快查、后期省压力；
        - 1.2 而非 1.5：视频任务比图像更慢，避免太快增加间隔错过完成时机。

        状态兼容：
        - SUCCEEDED/SUCCEED 都视为成功（DashScope API 不同时期返回不同拼写）；
        - FAILED/failed 都视为失败。
        """
        max_wait_time = 1800  # 30 minutes
        poll_interval = 5
        max_poll_interval = 30
        elapsed_time = 0

        poll_endpoint = f'/api/v1/tasks/{task_id}'
        success_statuses = ['SUCCEEDED', 'SUCCEED']
        failed_statuses = ['FAILED', 'failed']

        while elapsed_time < max_wait_time:
            await asyncio.sleep(poll_interval)
            elapsed_time += poll_interval

            async with session.get(
                    f'{base_url}{poll_endpoint}', headers=headers) as result:
                result.raise_for_status()
                data = await result.json()
                status = data['output']['task_status']
                logger.info(
                    f'Task {task_id} status: {status}, detailed message: {str(data)}'
                )

                if status in success_statuses:
                    video_url = data['output']['video_url']
                    if not video_url:
                        raise RuntimeError(
                            f'Video URL not found in response: {data}')
                    return video_url
                elif status in failed_statuses:
                    error_msg = data['output'].get(
                        'message') or 'Unknown error'
                    raise RuntimeError(f'Video generation failed: {error_msg}')

            # 1.2 倍指数退避，比图像生成的 1.5 倍更保守
            poll_interval = min(poll_interval * 1.2, max_poll_interval)

        # 超过 max_wait_time 还没完成 → 显式抛 TimeoutError
        raise TimeoutError(
            f'Video generation task {task_id} timed out after {max_wait_time} seconds'
        )
