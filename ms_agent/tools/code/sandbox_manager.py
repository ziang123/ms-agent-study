# Copyright (c) ModelScope Contributors. All rights reserved.
"""
本模块是沙箱管理器的工厂，负责按 config 选择和初始化合适的沙箱后端。

为什么独立成模块：
- ms-agent 的代码执行支持多种沙箱（本地 Docker / 远程 HTTP 服务）；
- 把"按 config 创建什么沙箱"的逻辑集中在工厂类，避免业务代码重复 if/else；
- 同时提供 Docker 镜像存在性检查的工具方法。

架构意义：
- 与 ms_enclave 库集成：实际沙箱实现由 ms_enclave 提供；
- 本模块只做"工厂 + 配置桥接"，让 ms-agent 业务代码无需了解 ms_enclave 细节；
- 通过 config.tools.code_executor.sandbox 配置驱动，符合 ms-agent 的 config-driven 哲学。
"""
from typing import Union

from ms_agent.utils import get_logger
from omegaconf import DictConfig

logger = get_logger()


class SandboxManagerFactory:
    """Factory class for creating sandbox managers based on configuration

    中文学习注释：
    工厂模式的典型应用：根据配置动态选择和创建沙箱管理器。

    支持两种沙箱模式：
    - local：用本地 Docker 启动容器，适合开发和小规模运行；
    - http：连接远程沙箱服务，适合生产环境（统一管理 + 资源隔离）。

    所有方法都是 staticmethod：本类无实例状态，纯函数集合。
    """

    @staticmethod
    def ensure_local_image_exists(image: str) -> bool:
        """
        Check if the image exists in the local Docker registry.
        Meanwhile, this operation also triggers Docker's index refresh,
        preventing failures when retrieving an image by its name.

        Args:
            image (str): The name of the image to check.

        Returns:
            bool: True if the image exists, False otherwise.

        Raises:
            RuntimeError: If there's an error checking image existence.

        中文学习注释：
        检查 Docker 镜像是否存在，同时刷新 Docker 索引（避免后续按名查找失败）。

        实现细节：
        - client.images.list() 列出所有本地镜像；
        - any(image in img.tags ...) 用 in 子串匹配，兼容 'name' 和 'name:tag' 两种写法；
        - if img.tags 过滤无 tag 的中间镜像（dangling images）。

        异常策略：
        - 找不到镜像不抛异常，返回 False（让调用方决定是否拉取）；
        - Docker SDK 异常包装为 RuntimeError，保持外层调用契约清晰。
        """
        import docker

        try:
            client = docker.from_env()
            # 中文学习注释：用 in 而非 == 是为了兼容 'name' / 'name:tag' / 'name:latest' 等多种写法
            image_exists = any(image in img.tags
                               for img in client.images.list() if img.tags)
            if image_exists:
                logger.info(f'Image exists in local Docker registry: {image}')
            else:
                logger.info(
                    f'Image does not exist in local Docker registry: {image}')
            return image_exists
        except Exception as e:
            logger.error(f'Error checking if image exists: {e}')
            raise RuntimeError(f'Failed to check image existence: {e}') from e

    @staticmethod
    async def create_manager(
        config: Union[DictConfig, dict]
    ) -> Union['LocalSandboxManager', 'HttpSandboxManager']:
        """
        Create and initialize a sandbox manager based on configuration.

        Args:
            config: Configuration object or dictionary

        Returns:
            Initialized sandbox manager instance

        Raises:
            ValueError: If sandbox mode is unknown

        中文学习注释：
        根据 config 创建合适的 sandbox manager。

        配置解析的兼容性：
        - DictConfig 风格：config.tools.code_executor.sandbox（OmegaConf 树状访问）；
        - dict 风格：config['tools']['code_executor']['sandbox'] 或扁平 config['sandbox']；
        - 两种方式都支持，让用户既可用 yaml 也可用普通 dict。

        local 模式特殊处理：
        - 检查指定镜像是否存在；
        - 不存在直接 ValueError，避免运行时才发现镜像缺失；
        - 没指定镜像 → warning，会用 ms_enclave 的默认镜像。
        """
        from ms_enclave.sandbox.manager import HttpSandboxManager, LocalSandboxManager

        # Extract sandbox configuration
        # 中文学习注释：兼容两种配置风格的解析
        if isinstance(config, DictConfig) and hasattr(
                config, 'tools') and hasattr(config.tools, 'code_executor'):
            sandbox_config = getattr(config.tools.code_executor, 'sandbox', {})
        elif isinstance(config, (DictConfig, dict)):
            sandbox_config = config.get('tools', {}).get(
                'code_executor', {}).get('sandbox', {}) or config.get(
                    'sandbox', {})
        else:
            raise ValueError(f'Unknown config type: {type(config)}')

        mode = sandbox_config.get('mode', 'local')
        image = sandbox_config.get('image', '')
        logger.info(f'Sandbox config: {sandbox_config}')

        if mode == 'local':
            # 中文学习注释：cleanup_interval 控制容器自动清理周期（秒），300=5分钟
            cleanup_interval = sandbox_config.get('cleanup_interval', 300)
            manager = LocalSandboxManager(cleanup_interval=cleanup_interval)
            logger.info(
                f'Created LocalSandboxManager with cleanup_interval={cleanup_interval}s'
            )

            if image:
                try:
                    # 镜像不存在 → ValueError 让上层拉取或换镜像
                    if not SandboxManagerFactory.ensure_local_image_exists(
                            image):
                        raise ValueError(
                            f'Image "{image}" does not exist in local Docker registry'
                        )
                except RuntimeError as e:
                    raise ValueError(
                        f'Error checking if image exists: {e}') from e
            else:
                logger.warning(
                    'No image specified for LocalSandboxManager, using default'
                )

        elif mode == 'http':
            # 中文学习注释：http 模式连接远程沙箱服务
            # 默认 localhost:8000 用于本地开发，生产环境用户应显式配置
            base_url = sandbox_config.get('http_url', 'http://localhost:8000')
            manager = HttpSandboxManager(base_url=base_url)
            logger.info(f'Created HttpSandboxManager with base_url={base_url}')

        else:
            raise ValueError(
                f"Unknown sandbox mode: {mode}. Must be 'local' or 'http'")

        return manager
