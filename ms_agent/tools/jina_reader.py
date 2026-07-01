"""
本模块封装 Jina Reader API（r.jina.ai）做"网页 URL → 干净纯文本"的转换。

为什么独立成模块：
- LLM 处理 URL 需要先转纯文本（不能直接吃 HTML，更不能渲染 JS）；
- Jina Reader 是免费且高质量的方案，处理了 JS 渲染、广告过滤、正文提取等脏活；
- 把"重试 + 指数退避 + 后处理 + 异步并发"封装成可复用工具。

架构意义：
- 在 ms-agent 工具栈中是"web 内容获取"的基础设施；
- 被 web_search capability、深度研究流程、文档加载等多处使用；
- 提供同步（fetch_single_text）和异步（fetch_texts_via_jina）两种接口。

关键设计：
- 重试只针对可恢复错误（429/5xx），其他错误 fail-fast；
- 退避带 jitter（0.7-1.4 倍随机扰动）：避免多客户端同步重试加剧服务器压力；
- 异步版本支持外部 semaphore：让上层控制并发度，避免压垮 Jina API。
"""
import asyncio
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

# 默认请求头：表明 user-agent 让 Jina 识别为合法客户端
# 好的 user-agent 实践：
# - 标明客户端名（ms-agent）便于服务端 debug；
# - 标明版本（1.0）便于追踪；
# - +URL 提供联系方式（按 RFC 7231 推荐）。
DEFAULT_HEADERS: Dict[str, str] = {
    'User-Agent':
    'Mozilla/5.0 (compatible; ms-agent/1.0; +https://example.com)',
    'Accept': 'text/plain; charset=utf-8',
    'Accept-Language': 'en-US,en;q=0.9',
}


@dataclass
class JinaReaderConfig:
    """Jina Reader 调用配置。

    
    用 dataclass 集中所有可调参数，让上层一次构造配置传给多个调用。

    字段含义：
    - base_endpoint：Jina Reader 服务地址，可指向私有部署；
    - timeout：单次请求超时秒数；
    - retries：重试次数；
    - backoff_base/max：指数退避起始值/上限。
    """
    base_endpoint: str = 'https://r.jina.ai/'
    timeout: float = 30.0
    retries: int = 3
    backoff_base: float = 0.8
    backoff_max: float = 8.0
    headers: Dict[str,
                  str] = field(default_factory=lambda: DEFAULT_HEADERS.copy())


def _build_reader_url(target_url: str, base_endpoint: str) -> str:
    """构造 Jina Reader 的请求 URL：base_endpoint + 编码后的目标 URL。

    
    Jina Reader 的 API 设计：把目标 URL 直接拼到 endpoint 后面（如 r.jina.ai/https://example.com）。

    quote 关键字符保留：
    - 默认 quote 会编码 :/?&=% 等 URL 控制字符；
    - 这里 safe= 列表保留它们，让 URL 嵌入后仍然可解析；
    - safe 包含 [@!$'*+,;()] 是为了兼容各种合法 URL 字符。
    """
    encoded_target = quote(target_url, safe=":/?&=%#@!$'*+,;[]()")
    base = base_endpoint if base_endpoint.endswith(
        '/') else f'{base_endpoint}/'
    return f'{base}{encoded_target}'


def _postprocess_text(raw_text: str) -> str:
    """
    Lightweight cleanup suitable for LLM consumption.
    - Normalize line breaks
    - Collapse excessive blank lines
    - Trim leading/trailing whitespace

    
    把原始抓取的文本清洗成 LLM 友好格式：
    1. 换行符归一化：\\r\\n / \\r → \\n（Windows / 旧 Mac 格式统一为 Unix）；
    2. 折叠多空行：3+ 空行压成 2 个（保留段落分隔但去除多余）；
    3. 去首尾空白。

    为什么不去全部空行：
    保留 \\n\\n 作为段落分隔符，LLM 理解结构靠这个。
    """
    if not raw_text:
        return ''
    text = raw_text.replace('\r\n', '\n').replace('\r', '\n')
    # Collapse 3+ consecutive blank lines down to 2
    while '\n\n\n' in text:
        text = text.replace('\n\n\n', '\n\n')
    return text.strip()


def fetch_single_text(url: str, config: JinaReaderConfig) -> str:
    """
    Synchronous fetch of a single URL via Jina Reader with retry/backoff and postprocessing.

    
    同步抓取单个 URL，带完整重试逻辑。

    重试策略：
    - 仅对 HTTPError(429/5xx) 和 URLError 重试（可恢复错误）；
    - 其他 HTTPError（如 404/403）直接返回空串（fail-fast，不浪费重试预算）；
    - 指数退避 + jitter：避免雷霆狼群效应。

    返回空串而非抛异常：
    设计哲学是"尽力而为"，单个 URL 失败不应阻断整个批量任务。
    上层用 if not text 判断即可。
    """
    request_url = _build_reader_url(url, config.base_endpoint)
    attempt = 0
    while True:
        attempt += 1
        try:
            req = Request(request_url, headers=config.headers)
            with urlopen(req, timeout=config.timeout) as resp:
                data = resp.read()
                return _postprocess_text(
                    data.decode('utf-8', errors='replace'))
        except HTTPError as e:
            # Retry on 429 and 5xx, otherwise fail fast
            # 429（限流）和 5xx（服务端错误）通常是临时的，值得重试
            # 4xx 客户端错误（404/403）多是永久的，重试无意义
            status = getattr(e, 'code', None)
            if status in (429, 500, 502, 503,
                          504) and attempt <= config.retries:
                # 指数退避 + jitter 抖动避免雷霆狼群
                sleep_s = min(config.backoff_max,
                              config.backoff_base * (2**(attempt - 1)))
                sleep_s *= random.uniform(0.7, 1.4)
                time.sleep(sleep_s)
                continue
            return ''
        except URLError:
            # 网络层错误（DNS 失败、连接超时）：通常可恢复
            if attempt <= config.retries:
                sleep_s = min(config.backoff_max,
                              config.backoff_base * (2**(attempt - 1)))
                sleep_s *= random.uniform(0.7, 1.4)
                time.sleep(sleep_s)
                continue
            return ''
        except Exception:
            # Unknown error; do not loop excessively
            # 未知异常也重试，但同样有 retries 上限避免死循环
            if attempt <= config.retries:
                sleep_s = min(config.backoff_max,
                              config.backoff_base * (2**(attempt - 1)))
                sleep_s *= random.uniform(0.7, 1.4)
                time.sleep(sleep_s)
                continue
            return ''


async def fetch_texts_via_jina(
        urls: List[str],
        config: Optional[JinaReaderConfig] = None,
        semaphore: Optional[asyncio.Semaphore] = None,
        executor: Optional[ThreadPoolExecutor] = None) -> List[str]:
    """
    Asynchronously fetch a list of URLs via Jina Reader.
    Allows caller-provided concurrency controls (semaphore/executor) to integrate with pipeline resource management.

    
    批量异步抓取多个 URL，用 semaphore 控制并发度。

    关键设计：
    - 把同步 fetch_single_text 用 run_in_executor 包装为异步（避免阻塞事件循环）；
    - 默认 semaphore=8：兼顾速度和不压垮 Jina；
    - 失败的 URL 静默跳过：保证返回的列表都是有效文本（用空 strip 判断）。

    与同步版本的区别：
    - 同步版本一次只能拿一个；
    - 异步版本并行 fetch 多个，速度提升数倍（受 semaphore 限制）；
    - asyncio.gather(return_exceptions=True)：单个失败不影响整体。
    """
    if not urls:
        return []
    cfg = config or JinaReaderConfig()
    loop = asyncio.get_event_loop()

    # 默认 semaphore=8 是经验值，太多会被 Jina 限流，太少又不够快
    local_sem = semaphore or asyncio.Semaphore(8)

    async def _bound(u: str) -> str:
        async with local_sem:
            # run_in_executor 把同步函数提交到线程池，对 asyncio 表现为异步
            return await loop.run_in_executor(executor, fetch_single_text, u,
                                              cfg)

    tasks = [_bound(u) for u in urls]
    # return_exceptions=True：单个失败不让 gather 整体抛异常，让我们能筛选成功的
    results = await asyncio.gather(*tasks, return_exceptions=True)
    texts: List[str] = []
    for r in results:
        if isinstance(r, Exception):
            # 异常结果（gather 捕获的）跳过
            continue
        if isinstance(r, str) and r.strip():
            # 仅保留非空文本
            texts.append(r)
    return texts


if __name__ == '__main__':
    # __main__ 块用于手动测试
    # 实际生产中不会执行此块，仅供开发者验证 Jina Reader 是否工作
    urls = [
        'https://arxiv.org/pdf/2408.09869',
        'https://github.com/modelscope/evalscope',
        'https://www.news.cn/talking/20250530/691e47a5d1a24c82bfa2371d1af40630/c.html',
    ]
    texts = asyncio.run(fetch_texts_via_jina(urls))
    for text in texts:
        print(text)
        print('-' * 100)
