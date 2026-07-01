# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块定义金融数据源的抽象基类和异常类型，是 findata 子系统的协议层。

为什么独立成模块：
- ms-agent 集成多个金融数据源（AKShare / BaoStock / Hybrid），需要统一接口；
- 通过 ABC 抽象基类强制子类实现一组核心方法（K 线、财务、行业等）；
- 抽象层让 FinancialDataFetcher 可以无缝切换数据源，不影响业务代码。

架构意义：
- 在 findata 子系统中是"接口契约"；
- 与 akshare_source / baostock_source 配合：基类定义"必须实现什么"，子类实现具体调用；
- DataSourceError / NoDataFoundError 标准化异常类型，便于上层统一捕获。
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import pandas as pd


class DataSourceError(Exception):
    """Base data source error class

    中文学习注释：
    所有 findata 异常的基类，便于上层统一 except DataSourceError 捕获。
    具体子类继承自此（如 NoDataFoundError），保持异常层次清晰。
    """
    pass


class NoDataFoundError(DataSourceError):
    """Data not found exception

    中文学习注释：
    特指"查询参数有效但无数据"（如查未上市股票），区别于 API 错误（DataSourceError）。
    上层可以分别处理：NoDataFoundError 通常返回空结果给 LLM，DataSourceError 才抛出告警。
    """
    pass


class FinancialDataSource(ABC):
    """
    Financial Data Source Abstract Base Class

    Defines core methods that all financial data sources must implement.
    Subclasses need to implement these methods to provide specific data fetching capabilities.

    中文学习注释：
    抽象基类强制所有金融数据源实现一组标准方法，确保上层接口一致。

    标准方法分类：
    1. K 线：get_historical_k_data（最常用）；
    2. 基础信息：get_stock_basic_info / get_stock_industry / get_stock_list；
    3. 财务：get_financial_data / get_dividend_data / get_adjust_factor_data / get_report；
    4. 宏观：get_macro_data；
    5. 交易日历：get_trade_dates。

    所有方法返回 pd.DataFrame：统一数据格式便于下游分析（pandas 是金融数据事实标准）。
    """

    @abstractmethod
    def get_historical_k_data(
        self,
        code: str,
        start_date: str,
        end_date: str,
        frequency: str,
        adjust_flag: str,
        fields: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Get historical K-line data

        Args:
            code: Stock code (e.g. 'sh.600000', 'sz.000001')
            start_date: Start date 'YYYY-MM-DD'
            end_date: End date 'YYYY-MM-DD'
            frequency: Frequency ('d'=daily, 'w'=weekly, 'm'=monthly, '5'/'15'/'30'/'60'=minutes)
            adjust_flag: Adjust flag ('1'=forward, '2'=backward, '3'=none)
            fields: Optional field list

        Returns:
            pd.DataFrame: K-line data

        中文学习注释：
        K 线数据是金融分析的基础。

        参数约定：
        - code 格式 'sh.xxxxxx'/'sz.xxxxxx'：A 股两市编码，前缀指明上交所/深交所；
        - frequency 字符串而非 enum：兼容多个数据源的不同标记（如 'd' vs 'daily'）；
        - adjust_flag：复权方式（前复权/后复权/不复权），影响历史价格计算。
        """
        pass

    @abstractmethod
    def get_stock_basic_info(self, code: str) -> pd.DataFrame:
        """
        Get stock basic information

        Args:
            code: Stock code

        Returns:
            pd.DataFrame: Stock basic information

        中文学习注释：
        股票基础信息（名称、上市日期、行业等）。返回 DataFrame 而非 dict 是为了批量场景统一接口。
        """
        pass

    @abstractmethod
    def get_dividend_data(self,
                          code: str,
                          year: str,
                          year_type: str = 'report') -> pd.DataFrame:
        """Get dividend information

        中文学习注释：分红信息，year_type 控制按"报告期"还是"实施期"计算。
        """
        pass

    @abstractmethod
    def get_adjust_factor_data(self, code: str, start_date: str,
                               end_date: str) -> pd.DataFrame:
        """Get adjustment factor data

        中文学习注释：复权因子，配合 K 线做不同复权方式的价格还原。
        """
        pass

    @abstractmethod
    def get_financial_data(self, code: str, year: str, quarter: int,
                           data_types: List[str]) -> Dict[str, pd.DataFrame]:
        """Get financial data for multiple categories in one call

        Returns:
            Dict[str, pd.DataFrame]: mapping data types to their DataFrames

        中文学习注释：
        财务数据（资产负债表/利润表/现金流量表等），一次调用返回多类。
        返回 dict 而非单 DataFrame：因为不同表的列结构差异大，无法合并到一张表。
        """
        pass

    @abstractmethod
    def get_report(self,
                   code: str,
                   start_date: str,
                   end_date: str,
                   report_type: str = 'performance_express') -> pd.DataFrame:
        """Get report data (performance express/forecast)

        中文学习注释：
        业绩快报/预告。
        - performance_express：业绩快报（已发生）；
        - performance_forecast：业绩预告（预测）。
        """
        pass

    @abstractmethod
    def get_stock_industry(self, code: str, date: str) -> pd.DataFrame:
        """Get industry classification

        中文学习注释：行业分类。同一公司可能在不同日期归属不同行业（重组/分拆），所以要传 date。
        """
        pass

    @abstractmethod
    def get_stock_list(self, date: str, data_type: str = '') -> pd.DataFrame:
        """Get stock list or index constituents

        中文学习注释：股票列表 / 指数成分股。data_type 留空返回全市场，传指数代码返回成分股。
        """
        pass

    @abstractmethod
    def get_trade_dates(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Get trading calendar

        中文学习注释：交易日历，关键应用场景：判断"今天是否开市"、计算"N 个交易日前"。
        """
        pass

    @abstractmethod
    def get_macro_data(
        self,
        start_date: str,
        end_date: str,
        data_types: Optional[List[str]] = None,
        extra_kwargs: Optional[Dict[str,
                                    Any]] = None) -> Dict[str, pd.DataFrame]:
        """Get macroeconomic data for multiple categories in one call

        中文学习注释：
        宏观数据（GDP/CPI/PPI/PMI/利率等），一次返回多类。
        extra_kwargs 留口让子类按需扩展（如 AKShare 支持频率参数）。
        """
        pass

    def get_extra_tools(self) -> Dict[str, Any]:
        """Get extra tools for the data source

        中文学习注释：
        非抽象方法（默认返回空 dict），子类可选地暴露源特定工具。
        例如 AKShare 有大量小众接口（数字货币、基金、债券），通过此机制按需暴露给 LLM。
        """
        return {}
