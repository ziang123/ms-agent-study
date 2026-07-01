"""
本模块实现关键信息抽取的"调度层"——可选 Ray 加速的 InformationExtractionManager。

为什么独立成模块：
- 信息抽取（chunking + LLM 摘要）是 RAG 流水线中最耗时的步骤；
- Ray 并行抽取能把单机多文档场景的耗时降低到 1/N；
- 但 Ray 是可选依赖（重量级框架），需要支持"无 Ray 时降级到顺序"的双模式。

架构意义：
- 在 RAG 流水线中位于：DocLoader → InformationExtractionManager（本模块）→ 向量化 → 检索；
- 与 HierarchicalKeyInformationExtraction 配对：本模块只调度，实际抽取交给 Hierarchical 类；
- 通过依赖判断 + 双模式实现"环境适应性"——开发机可能没装 Ray，生产环境装了。

关键设计：
- _RAY_AVAILABLE 标志：模块加载时一次性检测 Ray，避免重复 import；
- @ray.remote 装饰器只在 Ray 可用时定义：避免无 Ray 时 import 报错；
- round-robin 分桶：简单均衡的负载分配（缺点：单个长文档仍是瓶颈，未来可考虑按内容长度切分）。
"""
import os
from typing import Any, Dict, List, Optional, Tuple

from ms_agent.rag.extraction import HierarchicalKeyInformationExtraction
from ms_agent.rag.schema import KeyInformation
from ms_agent.utils.logger import get_logger

logger = get_logger()

try:
    import ray  # type: ignore
    _RAY_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    ray = None  # type: ignore
    _RAY_AVAILABLE = False
    logger.warning(
        'Ray is not available. Install it for faster information extraction:\n'
        '    pip install \"ray[default]\"\n'
        'Program will run without acceleration.')


class InformationExtractionManager:
    """
    Optimized key information extraction with optional Ray acceleration.


    InformationExtractionManager 是抽取层的"调度器"，提供两种执行模式：
    1. 顺序模式：直接调用 HierarchicalKeyInformationExtraction.extract；
    2. Ray 并行模式：把 URL/文件分片到多个 Ray Actor 并发抽取，最后合并结果。

    架构意义：
    - 抽取过程通常 IO + CPU 都有压力（下载 + 解析 + chunking），并行化能大幅缩短总耗时；
    - 通过依赖判断+开关控制，环境无 Ray 时自动降级，保证可用性。
    """

    def __init__(self,
                 verbose: bool = False,
                 use_ray: bool = False,
                 ray_num_workers: Optional[int] = None,
                 ray_cpus_per_task: float = 1.0):
        self._verbose = verbose
        # 仅当用户启用且 Ray 可用时才走并行路径，避免缺依赖导致初始化失败。
        self._use_ray = use_ray and _RAY_AVAILABLE
        self._ray_num_workers = ray_num_workers
        self._ray_cpus_per_task = ray_cpus_per_task

    def extract(
        self, urls_or_files: List[str]
    ) -> Tuple[List[KeyInformation], Dict[str, str]]:
        """
        Extract key information from URLs or files.

        Args:
            urls_or_files: List of URLs or file paths to process

        Returns:
            Tuple of (key_info_list, resource_map)

        统一调度入口：
        - 多文件 + 启用 Ray：尝试并行抽取；
        - 否则或 Ray 失败：回退顺序抽取。
        失败回退策略保证抽取流程对环境差异具备很强的容错性。
        """
        # 仅当文件数量 > 1 时使用 Ray，单文件并行无收益。
        if self._use_ray and len(urls_or_files) > 1:
            try:
                return self._extract_with_ray(urls_or_files)
            except Exception as e:
                # Ray 异常时降级，并打印警告，便于问题定位。
                logger.warning(
                    f'Ray extraction failed, falling back to sequential: {e}')

        # 没有 Ray 或上面已失败 → 顺序抽取兜底。
        if not _RAY_AVAILABLE:
            logger.warning(
                'Ray is not available, falling back to sequential extraction.')
        return self._extract_sequential(urls_or_files)

    def _extract_sequential(
        self, urls_or_files: List[str]
    ) -> Tuple[List[KeyInformation], Dict[str, str]]:
        """Sequential extraction using the original implementation.

        最朴素的实现：直接构造 HierarchicalKeyInformationExtraction 并执行。
        返回 (key_info_list, resource_map) 两元组，与 Ray 路径保持签名一致便于调用方无感切换。
        """
        extractor = HierarchicalKeyInformationExtraction(
            urls_or_files=urls_or_files, verbose=self._verbose)
        key_info_list = extractor.extract()

        return key_info_list, extractor.all_ref_items

    def _extract_with_ray(
        self, urls_or_files: List[str]
    ) -> Tuple[List[KeyInformation], Dict[str, str]]:
        """Ray-accelerated extraction.

        步骤：
        1. 必要时初始化 Ray（已初始化则跳过，避免重复 init）；
        2. 决定 worker 数量：用户指定优先，否则取 min(文件数, CPU 数)；
        3. 把文件按 round-robin 均匀分配到 partitions；
        4. 构造 Ray Actor 列表，每个 Actor 处理自己的分片；
        5. ray.get 等待所有结果并合并。
        """
        if not ray.is_initialized():
            # 静默初始化：关闭 dashboard 与 driver 日志，避免污染主程序输出。
            ray.init(
                ignore_reinit_error=True,
                include_dashboard=False,
                log_to_driver=False)

        # Determine optimal worker count
        # 默认按"min(文件数, CPU 数)"分配 workers，避免空 worker 浪费资源。
        max_workers = self._ray_num_workers or min(
            len(urls_or_files), (os.cpu_count() or 4))
        max_workers = max(1, max_workers)

        # Partition URLs/files among workers: should be balanced
        # round-robin 均匀分桶，按照数量进行划分。缺点：长文档为瓶颈，可以进行拆分。
        partitions: List[List[str]] = [[] for _ in range(max_workers)]
        for idx, url_file in enumerate(urls_or_files):
            partitions[idx % max_workers].append(url_file)

        # Create actors and dispatch tasks
        # 给每个 Actor 配置 CPU 配额，便于 Ray 资源调度；并行启动后立即触发抽取。
        actors = [
            _ExtractionWorker.options(num_cpus=self._ray_cpus_per_task).remote(
                urls_or_files=partitions[i], verbose=self._verbose)
            for i in range(max_workers)
        ]

        futures = []
        for exraction_actor in actors:
            futures.append(exraction_actor.process_partition.remote())

        # ray.get 阻塞等待所有 Actor 完成；返回值结构与顺序与 actors 列表对齐。
        results: List[Tuple[List[KeyInformation],
                            Dict[str, str]]] = ray.get(futures)

        # 合并各 worker 的结果，得到全局 key_info_list 与 resource_map。
        merged_infos: List[KeyInformation] = []
        merged_resource_map: Dict[str, str] = {}

        for infos, res_map in results:
            merged_infos.extend(infos)
            merged_resource_map.update(res_map)

        return merged_infos, merged_resource_map


if _RAY_AVAILABLE:

    @ray.remote  # type: ignore
    class _ExtractionWorker:
        """Ray worker for parallel extraction processing.

        每个 Ray Actor 独立持有 HierarchicalKeyInformationExtraction 实例，
        因此在初始化阶段就完成了文档加载和 chunking，process_partition 仅做最终 extract。
        这种设计避免在 .remote 调用中传递大对象，提高分布式效率。
        """

        def __init__(self, urls_or_files: List[str], verbose: bool = False):
            self._verbose = verbose
            self._urls_or_files = urls_or_files
            self.extractor = HierarchicalKeyInformationExtraction(
                urls_or_files=self._urls_or_files, verbose=verbose)

        def process_partition(
                self) -> Tuple[List[KeyInformation], Dict[str, str]]:
            """Process a partition of URLs/files and return extracted information.

            Worker 内部的实际工作：调用 extract 并返回 (KeyInformation 列表, 资源映射) 两元组。
            异常时返回空结果，避免单个 worker 失败拖垮整个 ray.get。
            """
            try:
                key_info_list_partition = self.extractor.extract()
                resource_map_partition = self.extractor.all_ref_items
                return key_info_list_partition, resource_map_partition

            except Exception as e:
                logger.error(f'Worker failed to process partition: {e}')
                return [], {}


def extract_key_information(
    urls_or_files: List[str],
    use_ray: bool = False,
    verbose: bool = False,
    ray_num_workers: Optional[int] = None,
    ray_cpus_per_task: float = 1.0
) -> Tuple[List[KeyInformation], Dict[str, str]]:
    """
    High-level function to extract key information with optional Ray acceleration.

    Args:
        urls_or_files: List of URLs or file paths to process
        use_ray: Whether to use Ray for acceleration
        verbose: Enable verbose logging
        ray_num_workers: Number of Ray workers (auto if None)
        ray_cpus_per_task: CPU allocation per Ray task

    Returns:
        Tuple of (key_info_list, resource_map)

     
    便捷函数：调用方无需手动构造 InformationExtractionManager。
    适合脚本场景或一次性抽取任务，签名贴近 numpy/sklearn 风格的"高层 API"。
    """
    extractor = InformationExtractionManager(
        verbose=verbose,
        use_ray=use_ray,
        ray_num_workers=ray_num_workers,
        ray_cpus_per_task=ray_cpus_per_task)

    return extractor.extract(urls_or_files)
