# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块为 ms-agent 提供统一的 logging 入口，并扩展 info_once / warning_once 等便利方法。

为什么独立成模块：
- ms-agent 各处都需要日志，集中管理 handler 配置避免重复初始化；
- 同时输出到 stdout 和文件 ms_agent.log，方便 CLI 用户实时看 + 事后审计；
- 解决 PyTorch DDP 的 root logger 干扰问题（多进程训练场景下日志会重复打印）。

架构意义：
- 在框架最底层，被所有模块依赖；
- 通过 init_loggers 字典实现 logger 单例，避免重复 addHandler；
- info_once/warning_once 是定制扩展：避免反复刷屏（如循环里的警告）。
"""
import importlib.util
import logging
import os
from contextlib import contextmanager
from types import MethodType
from typing import Optional

# 中文学习注释：init_loggers 记录已初始化过的 logger 名，防止重复添加 handler 导致日志重复
init_loggers = {}

# 统一日志格式：[级别:模块名] 消息内容
# 简单清晰，适合 CLI 和文件审计两种场景
logger_format = logging.Formatter('[%(levelname)s:%(name)s] %(message)s')

# info_once / warning_once 的去重集合：用消息哈希去重
# 中文学习注释：放模块级是为了让所有 logger 实例共享去重状态（同样的警告无论从哪个 logger 都只打一次）
info_set = set()
warning_set = set()


def info_once(self, msg, *args, **kwargs):
    """info 级别的去重打印：同样消息只打一次。

    中文学习注释：
    用于循环或频繁调用场景，避免日志爆炸。
    通过 hash_id（默认用 msg 本身）作为去重键。
    用 MethodType 绑定到 logger 实例上，作为扩展方法。
    """
    hash_id = kwargs.get('hash_id') or msg
    if hash_id in info_set:
        return
    info_set.add(hash_id)
    self.info(msg)


def warning_once(self, msg, *args, **kwargs):
    """warning 级别的去重打印，与 info_once 同理。"""
    hash_id = kwargs.get('hash_id') or msg
    if hash_id in warning_set:
        return
    warning_set.add(hash_id)
    self.warning(msg)


def get_logger(log_file: Optional[str] = None,
               log_level: Optional[int] = None,
               file_mode: str = 'w'):
    """ Get logging logger

    Args:
        log_file: Log filename, if specified, file handler will be added to
            logger. If None, defaults to 'ms_agent.log' in current working directory.
        log_level: Logging level.
        file_mode: Specifies the mode to open the file, if filename is
            specified (if filemode is unspecified, it defaults to 'w').

    中文学习注释：
    工厂方法：返回 ms_agent 的命名 logger（实际是单例）。

    关键设计：
    1. 用 __name__.split('.')[0] 拿到根包名 'ms_agent'：所有子模块共享同一 logger；
    2. logger.propagate = False：避免日志冒泡到 root logger 造成重复；
    3. 同时挂 stdout 和文件 handler：CLI 体验 + 审计需求兼顾；
    4. PyTorch DDP 兼容：把 root logger 的 stderr handler 降到 ERROR，避免 rank>0 进程刷屏；
    5. 重复调用是幂等的：通过 init_loggers 记录避免重复初始化。

    LOG_LEVEL 环境变量：
    通过环境变量动态调整级别，无需改代码即可在生产/调试间切换。
    """
    if log_level is None:
        log_level = os.getenv('LOG_LEVEL', 'INFO').upper()
        log_level = getattr(logging, log_level, logging.INFO)

    # Default log file path: current working directory
    # 中文学习注释：默认 cwd/ms_agent.log，让用户在任何目录运行都能看到本目录的日志
    if log_file is None:
        log_file = os.path.join(os.getcwd(), 'ms_agent.log')
    logger_name = __name__.split('.')[0]
    logger = logging.getLogger(logger_name)
    logger.propagate = False
    if logger_name in init_loggers:
        # Update log level dynamically to respect current LOG_LEVEL env var
        # 重复调用：仅更新 level，不重复 addHandler（否则日志会重复 N 倍）
        logger.setLevel(log_level)
        for handler in logger.handlers:
            handler.setLevel(log_level)
        add_file_handler_if_needed(logger, log_file, file_mode, log_level)
        return logger

    # handle duplicate logs to the console
    # Starting in 1.8.0, PyTorch DDP attaches a StreamHandler <stderr> (NOTSET)
    # to the root logger. As logger.propagate is True by default, this root
    # level handler causes logging messages from rank>0 processes to
    # unexpectedly show up on the console, creating much unwanted clutter.
    # To fix this issue, we set the root logger's StreamHandler, if any, to log
    # at the ERROR level.
    # 中文学习注释：解决 PyTorch DDP 多进程训练日志爆炸的具体问题
    for handler in logger.root.handlers:
        if type(handler) is logging.StreamHandler:
            handler.setLevel(logging.ERROR)

    stream_handler = logging.StreamHandler()
    handlers = [stream_handler]

    # Always add file handler since log_file is set to default if None
    # 中文学习注释：始终挂文件 handler 让排查问题时有完整记录
    file_handler = logging.FileHandler(log_file, file_mode)
    handlers.append(file_handler)

    for handler in handlers:
        handler.setFormatter(logger_format)
        handler.setLevel(log_level)
        logger.addHandler(handler)

    logger.setLevel(log_level)
    init_loggers[logger_name] = True
    # MethodType 绑定：让扩展方法表现得像原生 logger 方法（self.info_once(...) 而非 info_once(self, ...)）
    logger.info_once = MethodType(info_once, logger)
    logger.warning_once = MethodType(warning_once, logger)
    return logger


# 模块级 logger 实例：let 其他模块直接 from ms_agent.utils.logger import logger
logger = get_logger()
# ms_logger = get_ms_logger()

logger.handlers[0].setFormatter(logger_format)
# ms_logger.handlers[0].setFormatter(logger_format)
log_level = os.getenv('LOG_LEVEL', 'INFO').upper()
# ms_logger.setLevel(log_level)


@contextmanager
def ms_logger_ignore_error():
    """临时把 modelscope logger 调到 CRITICAL 级别。

    中文学习注释：
    某些场景下 modelscope SDK 的 ERROR 日志是预期的（如缓存未命中），
    用本上下文管理器临时屏蔽，避免污染用户视野。
    """
    ms_logger = get_ms_logger()
    origin_log_level = ms_logger.level
    ms_logger.setLevel(logging.CRITICAL)
    try:
        yield
    finally:
        # finally 保证还原，避免影响后续日志输出
        ms_logger.setLevel(origin_log_level)


def add_file_handler_if_needed(logger, log_file, file_mode, log_level):
    """按需添加文件 handler，避免重复添加。

    中文学习注释：
    重复调用 get_logger 时调用本函数，确保文件 handler 不重复添加。

    PyTorch DDP 特殊处理：
    - 检测 LOCAL_RANK 环境变量；
    - 仅 rank=0 进程写文件，避免多进程同时写造成日志混乱。
    """
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            return

    if importlib.util.find_spec('torch') is not None:
        # 中文学习注释：DDP 场景仅 worker 0 写文件，其他进程只 stdout（避免文件竞争）
        is_worker0 = int(os.getenv('LOCAL_RANK', -1)) in {-1, 0}
    else:
        is_worker0 = True

    if is_worker0:
        # Default log file path if not specified
        if log_file is None:
            log_file = os.path.join(os.getcwd(), 'ms_agent.log')
        file_handler = logging.FileHandler(log_file, file_mode)
        file_handler.setFormatter(logger_format)
        file_handler.setLevel(log_level)
        logger.addHandler(file_handler)


def refresh_log_level(target_logger=None):
    """
    Refresh logger level from LOG_LEVEL environment variable.

    This is useful when LOG_LEVEL is changed after the logger was initialized.

    Args:
        target_logger: Logger to refresh. If None, uses the default logger.

    Returns:
        The new log level (as int).

    中文学习注释：
    动态刷新日志级别：让运行时改 LOG_LEVEL 环境变量后能立即生效。

    使用场景：
    - 调试时临时调到 DEBUG 看详细日志；
    - 生产中遇到问题先把级别调低快速定位；
    - 长任务中按阶段调整日志详细程度。
    """
    if target_logger is None:
        target_logger = logger

    log_level_str = os.getenv('LOG_LEVEL', 'INFO').upper()
    log_level_int = getattr(logging, log_level_str, logging.INFO)

    target_logger.setLevel(log_level_int)
    for handler in target_logger.handlers:
        handler.setLevel(log_level_int)

    return log_level_int
