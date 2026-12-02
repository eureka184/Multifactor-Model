"""只使用当日收盘时已知的量价数据；所有窗口均为过去 N 个交易日。

不把停牌补成零收益、不使用未来收益决定因子方向。输出保留原始定义的符号。
"""
import numpy as np
import pandas as pd
from .execution import trading_mask
from .signals import winsorize, industry_size_residual as _industry_size_residual


TEAM_COIN_FAMILIES = ("d1_std_rev", "d1_tnv_rev", "d0_std_rev", "d0_tnv_rev",
                      "night_std_rev", "night_tnv_rev")


def _market_mean(values, universe):
    return values.where(universe).mean(axis=1)


def _negative_flip(values, criterion, universe):
    """已计入总因子的负号：低于市场均值取 +values，否则取 -values。"""
    market = _market_mean(criterion, universe)
    flipped = values.where(criterion.lt(market, axis=0), -values)
    return flipped.where(criterion.notna()).where(market.notna(), axis=0)


def _volatility_windows(name, values, universe, windows):
    for window in windows:
        if not isinstance(window, int) or window < 2:
            raise ValueError("波动率窗口必须为 >=2 的整数")
        history = values.rolling(window, min_periods=window)
        score = _negative_flip(history.mean(), history.std(ddof=1), universe)
        yield f"{name}_{window}", score.where(universe)


def team_coin_family(name, close, open_price, turn, universe, windows=range(3, 64)):
    """逐窗口生成一个负号版家族；价格为复权开收盘，turn 为日换手率。"""
    if name not in TEAM_COIN_FAMILIES:
        raise ValueError(f"未知球队硬币因子 {name}")
    if name.startswith("d1_"):
        values = close.pct_change(fill_method=None)
    elif name.startswith("d0_"):
        values = close / open_price - 1
    else:
        overnight = open_price / close.shift(1)
        values = overnight.sub(_market_mean(overnight, universe), axis=0).abs()

    if name.endswith("_std_rev"):
        yield from _volatility_windows(name, values, universe, windows)
        return

    criterion = turn.diff()
    if name == "night_tnv_rev":
        # 先滞后每只股票的变化量，再按今天的池子算市场均值，最后比较距离。
        lagged = criterion.shift(1)
        criterion = lagged.sub(_market_mean(lagged, universe), axis=0).abs()
    daily = _negative_flip(values, criterion, universe)
    for window in windows:
        score = daily.rolling(window, min_periods=window).mean()
        yield f"{name}_{window}", score.where(universe)


def reversal5(panel):
    """收盘时计算过去五个交易日的负收益率。"""
    dates = pd.DatetimeIndex(panel.manifest["calendar"], name="date")
    symbols = sorted(panel.bars.symbol.unique())
    close = panel.matrix("adj_close", dates, symbols).where(trading_mask(panel, dates, symbols))
    return 1 - close / close.shift(5)


def _caitong_inputs(panel, config):
    dates = pd.DatetimeIndex(panel.manifest["calendar"], name="date")
    symbols = pd.Index(sorted(panel.bars.symbol.unique()), name="symbol")
    traded = trading_mask(panel, dates, symbols)
    universe = panel.selection_members(dates, symbols, config)
    universe &= traded & panel.matrix("eligible", dates, symbols).eq(True)
    close = panel.matrix("adj_close", dates, symbols).where(traded)
    return close, universe


def _caitong_standardize(values, universe):
    clipped = winsorize(values.where(universe))
    return clipped.sub(clipped.mean(axis=1), axis=0).div(clipped.std(axis=1).replace(0, np.nan), axis=0)


def _daily_residual(response, *predictors):
    """逐日截面 OLS，保留截距，只回填完整样本的残差。"""
    output = np.full(response.shape, np.nan)
    for day, rows in enumerate(zip(response.to_numpy(), *(x.to_numpy() for x in predictors))):
        y, *xs = rows
        design = np.column_stack([np.ones(len(y)), *xs])
        valid = np.isfinite(y) & np.isfinite(design).all(axis=1)
        if valid.sum() > design.shape[1]:
            matrix = design[valid]
            beta = np.linalg.lstsq(matrix, y[valid], rcond=None)[0]
            output[day, valid] = y[valid] - matrix @ beta
    return pd.DataFrame(output, index=response.index, columns=response.columns)


def unadjusted_reversal(panel, config=None):
    """不做路径动量状态回归的 20 日对数反转，返回收盘后可用的负标准化收益。"""
    close, universe = _caitong_inputs(panel, config)
    ret = np.log(close / close.shift(20))
    return -_caitong_standardize(ret, universe)


def path_adjusted_reversal(panel, config=None):
    """20 日路径动量解释同期对数收益，返回收盘后可用的负截面残差。"""
    close, universe = _caitong_inputs(panel, config)
    distance = close.diff().abs().rolling(20).sum()
    path = close.diff(20) / distance.replace(0, np.nan)
    ret = np.log(close / close.shift(20))
    return -_daily_residual(_caitong_standardize(ret, universe), _caitong_standardize(path, universe))


def _available_exposure(panel, dates, symbols, field, availability):
    value = panel.matrix(field, dates, symbols).shift()
    known = panel.matrix(availability, dates, symbols).shift().le(pd.Series(dates, index=dates), axis=0)
    return value.where(known)


def _industry_size_controls(panel, dates, symbols):
    from .data import expand_intervals
    groups = expand_intervals(panel.groups, dates, symbols, "industry_l1").replace("", np.nan)
    codes = pd.factorize(groups.to_numpy().ravel())[0].reshape(groups.shape)
    available = "total_market_cap_available_from"
    cap = _available_exposure(panel, dates, symbols, "total_market_cap", available)
    return codes, np.log(cap.where(cap > 0))


def _composite_momentum(panel, config=None, *, reversal_mapping=True):
    """四种价格形态、两个窗口，控制行业与总市值，可选是否做反转分组映射。"""
    close, universe = _caitong_inputs(panel, config)
    dates, symbols = close.index, close.columns
    def field(name):
        return panel.matrix(name, dates, symbols)

    factor = close / field("close")
    high, low = field("high") * factor, field("low") * factor
    gap = field("adj_open").where(close.notna()) - close.shift()
    ret20 = np.log(close / close.shift(20))
    r20 = _caitong_standardize(ret20, universe)
    r60 = _caitong_standardize(np.log(close / close.shift(60)), universe)
    hot = ret20.where(universe).rank(axis=1, pct=True).gt(.8)
    ranks = close.pct_change(fill_method=None).where(universe).rank(axis=1, pct=True)
    strong = ranks.gt(.5).where(ranks.notna()).astype(float)
    codes, size = _industry_size_controls(panel, dates, symbols)

    total = None
    for window in (60, 120):
        floor = low.rolling(window).min()
        width = (high.rolling(window).max() - floor).replace(0, np.nan)
        for raw in ((close - floor) / width, close.rolling(window).rank(pct=True),
                    strong.rolling(window).mean(), gap.rolling(window).sum() / width):
            errors = _daily_residual(_caitong_standardize(raw, universe), r20, r60)
            if reversal_mapping:
                high_rank = errors.where(hot).rank(axis=1, pct=True)
                other_rank = errors.where(~hot).rank(axis=1, pct=True)
                score = (.8 * high_rank).where(hot, .8 * other_rank + .2)
            else:
                score = errors.rank(axis=1, pct=True)
            adjusted = _industry_size_residual(score, codes, size)
            total = adjusted if total is None else total + adjusted
    return total / 8


def composite_momentum(panel, config=None):
    """四种价格形态、两个窗口，做反转分组映射并控制行业与总市值。"""
    return _composite_momentum(panel, config, reversal_mapping=True)


def composite_momentum_unmapped(panel, config=None):
    """四种价格形态、两个窗口，不做反转分组映射（直接全截面分位排序），控制行业与总市值。"""
    return _composite_momentum(panel, config, reversal_mapping=False)


def _idiosyncratic_volatility(panel, config=None):
    """行业、总市值与 BP 调整后的 60 日特质收益率标准差。"""
    close, universe = _caitong_inputs(panel, config)
    dates, symbols = close.index, close.columns
    industry, size = _industry_size_controls(panel, dates, symbols)
    pb = _available_exposure(panel, dates, symbols, "pb_mrq", "valuation_available_from")
    bp = 1 / pb.where(pb.ne(0))
    returns = close.pct_change(fill_method=None).where(universe)
    specific = _industry_size_residual(returns.where(universe), industry, size, bp)
    volatility = specific.rolling(60, min_periods=60).std()
    return close, universe, volatility


def unadjusted_low_volatility(panel, config=None):
    """不做反弹幅度状态回归的 60 日特质低波动因子。"""
    _, universe, volatility = _idiosyncratic_volatility(panel, config)
    return -_caitong_standardize(volatility, universe)


def rebound_adjusted_low_volatility(panel, config=None):
    """行业、总市值与 BP 调整后的日残差波动，再剔除先前反弹幅度的影响。"""
    close, universe, volatility = _idiosyncratic_volatility(panel, config)
    dates, symbols = close.index, close.columns
    adjusted_low = (panel.matrix("low", dates, symbols) / panel.matrix("close", dates, symbols)) * close
    # t-249 至 t-20 两端均包含，对应 230 个交易日。
    floor = adjusted_low.rolling(230, min_periods=230).min().shift(20)
    rebound = close.shift(20) / floor.where(floor > 0) - 1
    return -_daily_residual(_caitong_standardize(volatility, universe),
                            _caitong_standardize(rebound, universe))
