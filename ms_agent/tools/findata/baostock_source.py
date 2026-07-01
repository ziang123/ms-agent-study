# Copyright (c) ModelScope Contributors. All rights reserved.
"""
中文学习注释（模块概览）：
本模块是 BaoStock 数据源的具体实现，覆盖 A 股市场的历史 K 线、财务、宏观数据等。

为什么独立成模块：
- BaoStock 是 A 股领域专业数据源（免费、数据全），但 SDK 是有状态的（需要登录/登出）；
- 集中处理 BaoStock 的会话管理、错误转换、字段标准化，让上层无需关心 SDK 细节；
- 与 AKShare 互补：BaoStock 强于 A 股结构化数据，AKShare 覆盖港股美股等。

架构意义：
- 在 findata 子系统中位于：FinancialDataSource（抽象基类）→ BaoStockDataSource（本模块）；
- BaoStockSessionManager 实现"线程安全 + 引用计数 + 空闲超时"的会话管理，
  避免每次查询都登录/登出（BaoStock 登录有限流），同时防止长期占用空连接。

关键设计：
- 单例模式：BaoStockSessionManager 全进程共享一个会话；
- 引用计数：多线程并发查询时复用会话，最后一个释放才真正登出；
- 空闲计时器：5 分钟无人使用自动登出，平衡复用率与资源占用。
"""
import threading
from contextlib import contextmanager
from copy import deepcopy
from typing import Any, Dict, List, Optional

import pandas as pd
from ms_agent.tools.findata.data_source_base import (DataSourceError,
                                                     FinancialDataSource,
                                                     NoDataFoundError)
from ms_agent.utils import get_logger
from ms_agent.utils.utils import install_package

logger = get_logger()


class BaoStockSessionManager:
    """Thread-safe BaoStock session manager with connection reuse

    中文学习注释：
    线程安全的 BaoStock 会话管理器，实现"连接复用 + 引用计数 + 延迟登出"。

    核心机制：
    1. 单例：__new__ 双重检查锁确保全进程只有一个 manager；
    2. 引用计数（_login_count）：每次 ensure_login +1，release -1，归零才允许登出；
    3. 延迟登出：归零时不立即 logout，而是启动 5 分钟计时器，期间有新请求则取消计时器；
    4. 双锁分离：_lock 保护单例创建，_session_lock 保护会话状态变更，避免锁争用。

    为什么这么复杂：
    - BaoStock 频繁登录会触发限流；
    - 但长期占用会话浪费服务端资源；
    - 引用计数 + 延迟登出取得平衡：高频访问时复用，低频访问时自动释放。
    """
    _instance = None
    _lock = threading.Lock()  # 单例创建锁
    _session_lock = threading.Lock()  # 会话状态锁
    _login_count = 0  # 引用计数：当前正在使用会话的请求数
    _is_logged_in = False
    _idle_timeout = 300  # 5 minutes
    _timer: Optional[threading.Timer] = None  # 延迟登出计时器

    def _schedule_logout(self):
        """中文学习注释：启动延迟登出计时器（如果还没启动过）。"""
        if self._timer:
            return  # 已有计时器在跑：避免多个计时器重叠。
        self._timer = threading.Timer(self._idle_timeout, self._force_logout)
        self._timer.daemon = True  # daemon=True：进程退出时自动清理，避免阻塞退出。
        self._timer.start()

    def _cancel_logout(self):
        """中文学习注释：取消延迟登出（有新请求复用会话时调用）。"""
        if self._timer:
            self._timer.cancel()
            self._timer = None

    def _force_logout(self):
        """中文学习注释：
        计时器触发的强制登出。

        二次检查 _login_count == 0：避免在计时器触发的瞬间有新请求来时误登出。
        在 _session_lock 内确保原子性。
        """
        with self._session_lock:
            if self._login_count == 0 and self._is_logged_in:
                baostock.logout()
                self._is_logged_in = False
                logger.debug('BaoStock session closed by idle-timeout')
            self._timer = None

    def __new__(cls):
        """中文学习注释：
        双重检查锁单例模式：
        1. 第一次检查（无锁）：快速路径，已存在直接返回；
        2. 加锁后第二次检查：防止竞态条件下创建多个实例。
        """
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def ensure_login(self):
        """Ensure BaoStock is logged in (thread-safe)

        中文学习注释：
        确保会话已登录，引用计数 +1。

        分支处理：
        - 未登录：执行 login，处理错误码，初始化 count=1；
        - 已登录：count++ 即可，并取消任何挂起的延迟登出计时器（有人复用就别登出）。
        """
        with self._session_lock:
            if not self._is_logged_in:
                lg = baostock.login()
                if lg.error_code != '0':
                    raise DataSourceError(
                        f'BaoStock login failed: {lg.error_msg}')
                self._is_logged_in = True
                self._login_count = 1
                logger.debug('BaoStock session established')
            else:
                self._login_count += 1
                # Someone reused the session within idle timeout; cancel scheduled logout
                self._cancel_logout()
                logger.debug(
                    f'BaoStock session reused (count: {self._login_count})')

    def release(self):
        """Release session (logout only when no active users)

        中文学习注释：
        引用计数 -1。计数归零时启动延迟登出计时器，而非立即登出。
        留缓冲期是为了避免"释放后立刻又有新请求"的频繁登录登出。
        """
        with self._session_lock:
            self._login_count -= 1
            if self._login_count <= 0:
                self._login_count = 0  # 防御性：保证不会变负数。
                self._schedule_logout()


@contextmanager
def baostock_session():
    """BaoStock session context manager with connection reuse

    中文学习注释：
    上下文管理器封装 SessionManager 的 ensure_login/release。

    用法：
        with baostock_session():
            rs = baostock.query_xxx(...)

    finally 块保证 release 一定执行，即使中间抛异常也能正确释放计数。
    这是 RAII 模式的 Python 实现。
    """
    manager = BaoStockSessionManager()
    manager.ensure_login()
    try:
        yield
    finally:
        manager.release()


class BaoStockDataSource(FinancialDataSource):
    """
    BaoStock Data Source Implementation

    Provides A-share market data:
    - Historical K-line data
    - Stock basic information
    - Financial indicator data
    - Macroeconomic data

    中文学习注释：
    BaoStock 数据源主类，实现 FinancialDataSource 接口。

    设计要点：
    1. 构造期 install_package：BaoStock 是可选依赖，按需自动安装；
    2. 全局 baostock：通过 global 变量在模块级共享，避免重复 import；
    3. 每个查询方法都用 with baostock_session() 包裹：自动管理会话生命周期；
    4. _query_to_dataframe 是统一的结果转换工具，处理错误码与空结果。
    """

    DEFAULT_K_FIELDS = [
        'date', 'code', 'open', 'high', 'low', 'close', 'preclose', 'volume',
        'amount', 'adjustflag', 'turn', 'tradestatus', 'pctChg', 'peTTM',
        'pbMRQ', 'psTTM', 'pcfNcfTTM', 'isST'
    ]  # 默认 K 线字段：覆盖大多数量化分析需求，用户可通过 fields 参数自定义。

    def __init__(self):
        """中文学习注释：
        初始化时自动安装 baostock 包并测试连接。

        install_package 失败直接 raise：让用户尽早发现依赖问题，而非延迟到第一次查询。
        测试连接用 with baostock_session()：验证登录可行性。
        """
        logger.info('Installing BaoStock package...')
        try:
            install_package(package_name='baostock')
        except Exception as e:
            raise e

        global baostock  # global 声明：让 ensure_login 等函数也能访问。
        import baostock

        logger.info('Initializing BaoStock data source')
        # Test connection
        with baostock_session():
            logger.info('BaoStock connection successful')

    def _query_to_dataframe(self, rs, data_type: str = 'data') -> pd.DataFrame:
        """Convert BaoStock query result to DataFrame

        中文学习注释：
        把 BaoStock 的 ResultSet 对象转为 pandas DataFrame。

        关键步骤：
        1. 错误码判断：
           - error_code != '0' 视为错误；
           - 'no record found' 或 code '10002' 是"无数据"，转为 NoDataFoundError；
           - 其他错误转为 DataSourceError。
        2. while rs.next() 流式收集：BaoStock SDK 用迭代器接口；
        3. 空数据再次抛 NoDataFoundError：让上层（如 HybridDataSource）能识别并 fallback。

        分类异常的好处：上层可以区分"系统错误"与"无数据"，决定是否需要重试或换源。
        """
        if rs.error_code != '0':
            if 'no record found' in rs.error_msg.lower(
            ) or rs.error_code == '10002':
                raise NoDataFoundError(f'No {data_type} found: {rs.error_msg}')
            raise DataSourceError(
                f'BaoStock API error: {rs.error_msg} (code: {rs.error_code})')

        data_list = []
        while rs.next():
            data_list.append(rs.get_row_data())

        if not data_list:
            raise NoDataFoundError(f'No {data_type} found (empty result)')

        return pd.DataFrame(data_list, columns=rs.fields)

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
        历史 K 线数据查询，量化研究最基础的数据接口。

        参数：
        - frequency: 'd' 日线 / 'w' 周线 / 'm' 月线 / '5' 5 分钟等；
        - adjust_flag: '1' 后复权 / '2' 前复权 / '3' 不复权（默认）；
        - fields: 字段子集，None 时用 DEFAULT_K_FIELDS。

        fields_str 用 ','.join 拼接：BaoStock API 接受逗号分隔字符串而非列表。
        """
        fields_str = ','.join(fields or self.DEFAULT_K_FIELDS)

        logger.info(f'Fetching K-data for {code} ({start_date} to {end_date})')

        with baostock_session():
            rs = baostock.query_history_k_data_plus(
                code=code,
                fields=fields_str,
                start_date=start_date,
                end_date=end_date,
                frequency=frequency,
                adjustflag=adjust_flag)
            return self._query_to_dataframe(rs, f'K-data for {code}')

    def get_stock_basic_info(self, code: str) -> pd.DataFrame:
        """Get stock basic information

        中文学习注释：股票基本信息（名称、上市日期、行业等）。
        """
        logger.info(f'Fetching basic info for {code}')

        with baostock_session():
            rs = baostock.query_stock_basic(code=code)
            return self._query_to_dataframe(rs, f'basic info for {code}')

    def get_dividend_data(self,
                          code: str,
                          year: Optional[str] = None,
                          year_type: str = 'report') -> pd.DataFrame:
        """Get dividend data

        中文学习注释：
        分红数据。year_type 区分"报告年度"（report）和"实施年度"（operate），
        前者按财报年度归属，后者按实际派发年度，两种视角各有用途。
        """
        logger.info(f'Fetching dividend data for {code} ({year} {year_type})')

        with baostock_session():
            rs = baostock.query_dividend_data(
                code=code, year=year, yearType=year_type)
            return self._query_to_dataframe(
                rs, f'dividend data for {code} ({year} {year_type})')

    def get_adjust_factor_data(self, code: str, start_date: str,
                               end_date: str) -> pd.DataFrame:
        """Get adjustment factor data

        中文学习注释：
        复权因子数据。量化研究中如果 K 线是不复权的，需要乘以复权因子才能跨除权日比较股价。
        """
        logger.info(
            f'Fetching adjustment factor data for {code} ({start_date} to {end_date})'
        )

        with baostock_session():
            rs = baostock.query_adjust_factor(
                code=code, start_date=start_date, end_date=end_date)
            return self._query_to_dataframe(
                rs,
                f'adjustment factor data for {code} ({start_date} to {end_date})'
            )

    def get_financial_data(self, code: str, year: str, quarter: int,
                           data_types: List[str]) -> Dict[str, pd.DataFrame]:
        """Get financial data

        中文学习注释：
        财务数据批量查询：单次会话内查询多个类别（profit/operation/balance 等），
        避免每个类别都建立独立会话的开销。

        关键设计：
        1. 在一个 baostock_session() 内循环查询：复用会话；
        2. data_type → query_func 的分发是 if/elif 链：明确简单，便于维护；
        3. 未知 data_type 显式抛 ValueError：早暴露问题。
        """
        logger.info(
            f'Fetching financial data for {code} ({year}Q{quarter}) {data_types}'
        )

        if not data_types:
            raise ValueError('data_types cannot be empty')

        result = {}
        with baostock_session():
            for data_type in data_types:
                if data_type == 'profit':
                    query_func = baostock.query_profit_data
                elif data_type == 'operation':
                    query_func = baostock.query_operation_data
                elif data_type == 'growth':
                    query_func = baostock.query_growth_data
                elif data_type == 'balance':
                    query_func = baostock.query_balance_data
                elif data_type == 'cash_flow':
                    query_func = baostock.query_cash_flow_data
                elif data_type == 'dupont':
                    query_func = baostock.query_dupont_data
                else:
                    raise ValueError(f'Invalid data type: {data_type}')

                df = self._query_financial_data(query_func, data_type, code,
                                                year, quarter)
                result[data_type] = df

        if not result:
            raise NoDataFoundError(
                f'No financial data found for {code} ({year}Q{quarter})')

        return result

    def _query_financial_data(self, query_func, data_type: str, code: str,
                              year: str, quarter: int) -> pd.DataFrame:
        """Query financial data using provided function (assumes session is already active)

        中文学习注释：
        助手方法：在已激活的会话内调用 query_func 并转 DataFrame。
        "assumes session is already active" 注释强调调用方需自行管理会话——避免在循环里重复登录登出。
        """
        logger.info(f'Fetching {data_type} for {code} ({year}Q{quarter})')

        rs = query_func(code=code, year=year, quarter=quarter)
        return self._query_to_dataframe(rs, f'{data_type} for {code}')

    def get_report(self,
                   code: str,
                   start_date: str,
                   end_date: str,
                   report_type: str = '') -> pd.DataFrame:
        """Get report data

        中文学习注释：
        业绩快报/预告等报告数据。
        report_type 必填：业绩快报和业绩预告是不同的接口，不能默认。
        """
        logger.info(
            f'Fetching report data for {code} ({start_date} to {end_date}) {report_type}'
        )

        if not report_type:
            raise ValueError('report_type cannot be empty')

        with baostock_session():
            if report_type == 'performance_express':
                rs = baostock.query_performance_express_report(
                    code=code, start_date=start_date, end_date=end_date)
            elif report_type == 'performance_forecast':
                rs = baostock.query_forecast_report(
                    code=code, start_date=start_date, end_date=end_date)
            else:
                raise ValueError(f'Invalid report type: {report_type}')

            return self._query_to_dataframe(
                rs,
                f'report data for {code} ({start_date} to {end_date}) {report_type}'
            )

    def get_stock_industry(self,
                           code: Optional[str] = None,
                           date: Optional[str] = None) -> pd.DataFrame:
        """Get stock industry

        中文学习注释：
        股票行业分类。code/date 都可选：
        - code=None：返回全市场分类；
        - date=None：返回最新分类；
        日志中用 'all'/'latest' 替代 None，提升可读性。
        """
        logger.info(
            f"Fetching stock industry for code={code or 'all'}, date={date or 'latest'}"
        )

        with baostock_session():
            rs = baostock.query_stock_industry(code=code, date=date)
            return self._query_to_dataframe(
                rs, f'stock industry for {code or "all"} ({date or "latest"})')

    def get_stock_list(self,
                       date: str,
                       data_type: str = 'all_a_share') -> pd.DataFrame:
        """Get stock list or index constituents

        中文学习注释：
        股票列表或指数成分股查询。

        data_type 选项：
        - sse50：上证 50 成分股；
        - hs300：沪深 300；
        - zz500：中证 500；
        - all_a_share：全 A 股（默认）。

        日志中标注"only support a_share"——这是底层 API 的限制。
        """
        logger.info(
            f'Fetching stock list for {date} {data_type}, only support a_share'
        )

        with baostock_session():
            if data_type == 'sse50':
                rs = baostock.query_sz50_stocks(date=date)
            elif data_type == 'hs300':
                rs = baostock.query_hs300_stocks(date=date)
            elif data_type == 'zz500':
                rs = baostock.query_zz500_stocks(date=date)
            elif data_type == 'all_a_share':
                rs = baostock.query_all_stock(day=date)  # 注意：API 用 day 而非 date。
            else:
                raise ValueError(f'Invalid data type: {data_type}')

            df = self._query_to_dataframe(
                rs, f'stock list for {date} {data_type}')
            logger.info(f'Stock list for {date} {data_type}: {df.head()}')

            return df

    def get_trade_dates(self,
                        start_date: Optional[str] = None,
                        end_date: Optional[str] = None) -> pd.DataFrame:
        """Get trading calendar

        中文学习注释：
        交易日历，回测必需（避免在非交易日生成信号）。
        参数都可选：None 时用 BaoStock 默认范围。
        """
        logger.info(
            f"Fetching trade dates ({start_date or 'default'} to {end_date or 'default'})"
        )

        with baostock_session():
            rs = baostock.query_trade_dates(
                start_date=start_date, end_date=end_date)
            return self._query_to_dataframe(rs, 'trade dates')

    def get_macro_data(
        self,
        start_date: str,
        end_date: str,
        data_types: Optional[List[str]] = None,
        extra_kwargs: Optional[Dict[str,
                                    Any]] = None) -> Dict[str, pd.DataFrame]:
        """Fetch macroeconomic data

        中文学习注释：
        宏观经济数据批量查询。比 financial data 更复杂：每种宏观数据可能需要不同的日期格式
        （月度数据用 '%Y-%m'，年度用 '%Y'），且可能有 extra_kwargs 这种类型特定的参数。

        关键设计：
        1. parsed_extra_kwargs / parsed_start_date / parsed_end_date：每个 data_type 独立处理参数；
        2. 单个 data_type 失败时不影响其他类型（捕获异常返回空 DataFrame，记 warning）；
        3. 这种"宽松失败"策略适合宏观数据：用户通常关心整体趋势，单类型失败可以容忍。
        """
        if data_types is None:
            data_types = []
        if extra_kwargs is None:
            extra_kwargs = {}

        logger.info(
            f'Fetching macro data ({start_date} to {end_date}) {data_types}')

        result = {}
        with baostock_session():
            for data_type in data_types:
                try:
                    parsed_extra_kwargs = {}
                    parsed_start_date = start_date
                    parsed_end_date = end_date

                    if data_type == 'deposit_rate':
                        query_func = baostock.query_deposit_rate_data

                    elif data_type == 'loan_rate':
                        query_func = baostock.query_loan_rate_data

                    elif data_type == 'required_reserve_ratio':
                        query_func = baostock.query_required_reserve_ratio_data
                        if extra_kwargs:
                            parsed_extra_kwargs.update(extra_kwargs)
                        if 'yearType' not in parsed_extra_kwargs:
                            parsed_extra_kwargs['yearType'] = '0'  # 默认按"实施年度"查询。

                    elif data_type == 'money_supply_month':
                        query_func = baostock.query_money_supply_data_month
                        # 月度数据用 '%Y-%m' 格式：API 要求。
                        parsed_start_date = pd.to_datetime(
                            start_date).strftime('%Y-%m')
                        parsed_end_date = pd.to_datetime(end_date).strftime(
                            '%Y-%m')

                    elif data_type == 'money_supply_year':
                        query_func = baostock.query_money_supply_data_year
                        # 年度数据用 '%Y' 格式。
                        parsed_start_date = pd.to_datetime(
                            start_date).strftime('%Y')
                        parsed_end_date = pd.to_datetime(end_date).strftime(
                            '%Y')

                    else:
                        raise ValueError(f'Invalid data type: {data_type}')

                    df = self._query_macro_data(query_func, data_type,
                                                parsed_start_date,
                                                parsed_end_date,
                                                **parsed_extra_kwargs)
                    result[data_type] = df

                except Exception as e:
                    logger.warning(f'Failed to fetch {data_type} data: {e}')
                    result[data_type] = pd.DataFrame()  # 失败时填空 DataFrame：让上层"列存在但空"，便于统一处理。
                    continue

        if not result:
            raise NoDataFoundError(
                'No macro data found for the specified criteria')
        return result

    def _query_macro_data(self, query_func, data_type: str, start_date: str,
                          end_date: str, **kwargs) -> pd.DataFrame:
        """Query macro data using provided function (assumes session is already active)

        中文学习注释：
        助手方法：与 _query_financial_data 类似，但接受 **kwargs 处理类型特定参数。
        失败时返回空 DataFrame 而非抛异常——配合 get_macro_data 的"宽松失败"策略。
        """
        logger.info(f'Fetching {data_type} for {start_date} to {end_date}')

        try:
            rs = query_func(start_date=start_date, end_date=end_date, **kwargs)
            return self._query_to_dataframe(
                rs, f'{data_type} for {start_date} to {end_date}')

        except Exception as e:
            logger.warning(f'Failed to fetch {data_type} data: {e}')
            return pd.DataFrame()

