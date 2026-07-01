"""
中文学习注释（模块概览）：
本模块是 findata（金融数据）子工具集的入口，封装多种金融数据源。

为什么独立成子包：
- ms-agent 的金融研究场景需要稳定的行情/财务数据来源；
- 不同数据源各有特点：AKShare（开源全免费）、BaoStock（A 股专精）、Hybrid（自动选最优）；
- 抽象成 FinancialDataSource 基类后，业务可按需切换或组合使用。

架构意义：
- 在 ms-agent 中是"金融研究"业务的核心数据基础设施；
- FinancialDataFetcher 是高层封装，自动处理重试 / 降级 / 缓存；
- DataSourceError / NoDataFoundError 标准化异常，便于调用方统一处理。
"""
from .akshare_source import AKShareDataSource
from .baostock_source import BaoStockDataSource
from .data_source_base import (DataSourceError, FinancialDataSource,
                               NoDataFoundError)
from .findata_fetcher import FinancialDataFetcher
from .hybrid_source import HybridDataSource

__all__ = [
    'FinancialDataFetcher',
    'AKShareDataSource',
    'BaoStockDataSource',
    'HybridDataSource',
    'FinancialDataSource',
    'DataSourceError',
    'NoDataFoundError',
]
