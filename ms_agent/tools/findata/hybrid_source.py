# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块是金融数据源的"路由聚合层"，根据股票代码自动选择最合适的下游数据源（BaoStock 或 AKShare）。

为什么独立成模块：
- 单一数据源覆盖范围有限：BaoStock 强于 A 股，AKShare 覆盖港股/美股/全球数据；
- 让上层调用者无需关心"哪个市场用哪个源"，统一通过 HybridDataSource 接口访问；
- 实现失败转移（fail-over）：主源失败自动尝试备用源，提升数据可获取率。

架构意义：
- 在 findata 子系统中位于：FinancialDataSource（抽象基类）→ HybridDataSource（路由实现）→ 具体源；
- 路由策略：A 股优先 BaoStock + AKShare 兜底，其他市场直接走 AKShare；
- 体现了"组合优于继承"：通过持有多个数据源实例并按需调用，比继承单一源更灵活。
"""
import re
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
from ms_agent.tools.findata.akshare_source import AKShareDataSource
from ms_agent.tools.findata.baostock_source import BaoStockDataSource
from ms_agent.tools.findata.data_source_base import (DataSourceError,
                                                     FinancialDataSource)
from ms_agent.utils import get_logger

logger = get_logger()


class HybridDataSource(FinancialDataSource):
    """
    Hybrid Data Source

    Automatic routing strategy:
    - A-share codes (sh.*, sz.*) -> BaoStock
    - HK stock codes (00700, 09988) -> AKShare
    - US stock codes (AAPL, TSLA) -> AKShare
    - Macroeconomic data -> BaoStock

    中文学习注释：
    HybridDataSource 是"智能路由 + 失败转移"的复合数据源。

    设计要点：
    1. 持有 BaoStock 和 AKShare 两个具体源（构造期初始化，避免每次调用都建连）；
    2. 通过 _detect_market 用正则识别股票代码所属市场，决定路由优先级；
    3. _call_sources 实现失败转移：按优先级遍历源列表，第一个返回非空数据的就用它；
    4. 实现 FinancialDataSource 的全部接口，对上层透明，可与单一源互换使用。

    适用场景：
    - 需要同时覆盖 A 股、港股、美股的应用（如全球资产配置研究）；
    - 数据源不稳定时希望自动 fallback 而不需要业务代码处理。
    """

    def __init__(self):
        logger.info('Initializing Hybrid data source')
        self.baostock = BaoStockDataSource()  # 构造期就建立两个源：避免首次调用延迟与重复初始化开销。
        self.akshare = AKShareDataSource()
        logger.info(
            'Hybrid data source initialized (A-shares: BaoStock, Others: AKShare)'
        )

    def _detect_market(self, code: str) -> str:
        """
        Detect market type, return 'a_share' for A-shares, 'hk_stock' for HK stocks,
        'us_stock' for US stocks, 'unknown' for unknown codes.

        中文学习注释：
        基于正则的市场识别。

        识别规则（顺序敏感，更具体的规则先匹配）：
        1. A 股：sh.600000 / sz.000001 / bj.430000 形式；
        2. 港股：4-5 位纯数字（00700/09988）或 HK. 前缀；
        3. 美股：1-5 位字母（AAPL/TSLA）或 US. 前缀；
        4. 都不匹配：返回 unknown 并 warning。

        为什么这么设计：
        - 用户给的股票代码格式多样，统一格式化（upper + strip）后用正则归类；
        - 显式 unknown 而非异常：让调用方决定 fallback 策略（如默认走 AKShare）。
        """
        if not code:
            return 'unknown'

        code = code.upper().strip()  # 大小写不敏感且去空白：减少误判（如 " sh.600000 "）。

        # A-shares: sh.600000, sz.000001
        if (re.match(r'^(SH|SZ|BJ)\.\d{6}$', code)) or code.startswith(('SH.', 'SZ.', 'BJ.')):  # yapf: disable
            return 'a_share'

        # HK stocks: 00700, 09988 (4-5 digits)
        if re.match(r'^\d{4,5}$', code) or code.startswith('HK.'):
            return 'hk_stock'

        # US stocks: AAPL, TSLA (letters only)
        if re.match(r'^[A-Z]{1,5}$', code) or code.startswith('US.'):
            return 'us_stock'

        logger.warning(f'Unknown market type for code: {code}')
        return 'unknown'

    def _get_source(self,
                    code: str,
                    market: str = None) -> List[FinancialDataSource]:
        """Select data source based on stock code

        中文学习注释：
        把市场识别转换为有序的数据源列表（优先级排序）。

        策略：
        - A 股：BaoStock 优先（数据更全更标准），AKShare 兜底；
        - 其他市场：只用 AKShare（BaoStock 不支持非 A 股）。

        允许直接传 market 参数：用于"无 code 但已知市场"的场景（如查 A 股交易日历）。
        """
        market = market if market else self._detect_market(code)

        if market == 'a_share':
            logger.debug(f'Using BaoStock for A-share: {code}')
            return [self.baostock, self.akshare]  # 顺序即优先级：BaoStock 第一，AKShare 备用。
        else:
            logger.debug(f'Using AKShare for {market}: {code}')
            return [self.akshare]

    def _call_sources(self, sources: List[FinancialDataSource],
                      query_func: Callable) -> pd.DataFrame:
        """Call query function for multiple data sources

        中文学习注释：
        失败转移的核心实现：按顺序尝试每个源，第一个成功就返回。

        成功标准：
        - DataFrame：非空（避免某些源返回空 DataFrame 假装成功）；
        - dict：非空字典；
        - 异常：捕获并 warning，继续下一个源。

        全部失败时抛 DataSourceError：让调用方知道所有源都失败了，便于报警/降级。

        设计权衡：
        - 优点：自动容错，提升可用性；
        - 缺点：响应延迟变长（要等所有源都失败才能知道彻底失败）。
        """
        for source in sources:
            try:
                result = query_func(source)
                if isinstance(result, pd.DataFrame) and not result.empty:
                    return result
                if isinstance(result, dict) and result:
                    return result
            except Exception as e:
                logger.warning(
                    f'Data source {source.__class__.__name__} failed, continue to next source: {e}'
                )
                continue  # 显式 continue：让控制流意图更清晰（虽然循环末尾也会 continue）。

        source_names = [s.__class__.__name__ for s in sources]
        raise DataSourceError(f'All data sources failed: {source_names}')

    def get_historical_k_data(
        self,
        code: str,
        start_date: str,
        end_date: str,
        frequency: str = 'd',
        adjust_flag: str = '3',
        fields: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Get historical K-line data

        中文学习注释：
        K 线数据是金融分析的基础。lambda 闭包捕获参数后传给 _call_sources，
        让 _call_sources 不需要知道每个接口的具体签名（解耦设计）。
        """
        sources = self._get_source(code)
        return self._call_sources(
            sources, lambda s: s.get_historical_k_data(
                code, start_date, end_date, frequency, adjust_flag, fields))

    def get_stock_basic_info(self, code: str) -> pd.DataFrame:
        """Get stock basic information

        中文学习注释：基础信息查询，路由到正确的源。
        """
        sources = self._get_source(code)
        return self._call_sources(sources,
                                  lambda s: s.get_stock_basic_info(code))

    def get_dividend_data(self,
                          code: str,
                          year: Optional[str] = None,
                          year_type: str = 'report') -> pd.DataFrame:
        """Get dividend data (BaoStock only)

        中文学习注释：分红数据，BaoStock 独有。AKShare 兜底是为了未来 AKShare 可能添加该接口。
        """
        sources = self._get_source(code)
        return self._call_sources(
            sources, lambda s: s.get_dividend_data(code, year, year_type))

    def get_adjust_factor_data(self, code: str, start_date: str,
                               end_date: str) -> pd.DataFrame:
        """Get adjustment factor data (BaoStock only)

        中文学习注释：复权因子，量化分析必需。"BaoStock only" 标注其实际只走 BaoStock。
        """
        sources = self._get_source(code)
        return self._call_sources(
            sources,
            lambda s: s.get_adjust_factor_data(code, start_date, end_date))

    def get_financial_data(self, code: str, year: str, quarter: int,
                           data_types: List[str]) -> Dict[str, pd.DataFrame]:
        """Get financial data for multiple categories in one call

        中文学习注释：
        财务数据批量查询：单次调用拿到多个类别（如 profit、balance、cashflow），
        避免上层多次调用带来的网络/限流开销。
        """
        sources = self._get_source(code)
        return self._call_sources(
            sources,
            lambda s: s.get_financial_data(code, year, quarter, data_types))

    def get_report(self,
                   code: str,
                   start_date: str,
                   end_date: str,
                   report_type: str = 'performance_express') -> pd.DataFrame:
        """Get report data (BaoStock only)

        中文学习注释：业绩快报等报告数据，BaoStock 提供。
        """
        sources = self._get_source(code)
        return self._call_sources(
            sources,
            lambda s: s.get_report(code, start_date, end_date, report_type))

    def get_stock_industry(self, code: str, date: str) -> pd.DataFrame:
        """Get industry classification (BaoStock only)

        中文学习注释：行业分类查询，用于行业轮动/对比研究。
        """
        sources = self._get_source(code)
        return self._call_sources(sources,
                                  lambda s: s.get_stock_industry(code, date))

    def get_stock_list(self,
                       date: str,
                       data_type: str = 'all_a_share') -> pd.DataFrame:
        """Get stock list or index constituents (BaoStock only)

        中文学习注释：
        股票列表/指数成分股查询。
        显式传 market='a_share'：因为 code 为空无法识别市场，这种"显式优先于推断"的设计避免了路由失败。
        """
        sources = self._get_source('', market='a_share')
        return self._call_sources(sources,
                                  lambda s: s.get_stock_list(date, data_type))

    def get_trade_dates(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Get trading calendar (BaoStock only)

        中文学习注释：交易日历，回测必需（避免在非交易日生成信号）。
        """
        sources = self._get_source('', market='a_share')
        return self._call_sources(
            sources, lambda s: s.get_trade_dates(start_date, end_date))

    def get_macro_data(
        self,
        start_date: str,
        end_date: str,
        data_types: Optional[List[str]] = None,
        extra_kwargs: Optional[Dict[str,
                                    Any]] = None) -> Dict[str, pd.DataFrame]:
        """Get macroeconomic data for multiple categories in one call (BaoStock only)

        中文学习注释：
        宏观经济数据（GDP、CPI 等）批量查询。
        显式 None → 空字典/列表的处理：避免可变默认参数陷阱（Python 经典坑），同时保持调用方接口灵活。
        """
        if data_types is None:
            data_types = []  # 不用默认 [] 参数：避免"可变默认参数"在多次调用间共享状态的经典问题。
        if extra_kwargs is None:
            extra_kwargs = {}

        sources = self._get_source('', market='a_share')
        return self._call_sources(
            sources, lambda s: s.get_macro_data(start_date, end_date,
                                                data_types, extra_kwargs))
