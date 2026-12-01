"""每日调仓的五层因子比较，逐个消费因子，股票池与收益矩阵共用。"""
import numpy as np
import pandas as pd

from .analytics import future_labels
from .execution import execution_inputs, trading_mask, holding_returns
from .signals import prepare_signals, neutralization_inputs
from .single_factor import annual_information_ratio, ic_statistics, period_statistics, quantile_groups


def _portfolio(weights, forward, realized):
    """理论组合收益和开盘双边换手。缺少持仓价格时保留缺失。"""
    held = weights.ne(0)
    period_return = (weights * forward).sum(axis=1).where(
        held.any(axis=1) & ~(held & forward.isna()).any(axis=1))
    # 调仓前权重按上期实际开盘到开盘涨跌漂移。跨样本边界的价格只用于持仓漂移。
    previous_return = (weights * realized).sum(axis=1)
    missing = (held & realized.isna()).any(axis=1)
    equity = (1 + previous_return).where(~missing & (previous_return > -1))
    drift = (weights * (1 + realized).where(held, 1)).div(equity, axis=0)
    before = drift.shift(1)
    before.iloc[0] = 0.  # 初始现金账户
    turnover = (weights - before).abs().sum(axis=1, skipna=False)
    return period_return, turnover


def prepare_daily_inputs(panel, factors, config):
    """共用股票池与行业数据，逐个生成已对齐到入场日的因子。"""
    panel.validate(config)
    calendar = pd.DatetimeIndex(pd.to_datetime(panel.manifest["calendar"]), name="date")
    calendar = calendar[(calendar >= config.warmup_start) & (calendar <= config.end)]
    symbols = sorted(panel.bars.symbol.unique())
    member = panel.selection_members(calendar, symbols, config)
    eligible = panel.matrix("eligible", calendar, symbols).fillna(False).astype(bool)
    eligible &= trading_mask(panel, calendar, symbols)
    groups, size = neutralization_inputs(panel, calendar, symbols, config)
    opens = panel.matrix("adj_open", calendar, symbols).where(trading_mask(panel, calendar, symbols))
    def aligned():
        for name, raw in factors:
            stages, _ = prepare_signals(raw.reindex(index=calendar, columns=symbols),
                                        member, eligible, groups, config, size=size)
            yield name, stages["delayed"]
    return opens, aligned()


def daily_factor_tables(panel, factors, config):
    """factors 是 (名称, 原始日期×股票矩阵) 迭代器。返回四个 DataFrame。"""
    opens, aligned = prepare_daily_inputs(panel, factors, config)
    return aligned_daily_tables(opens, aligned, config, execution=execution_inputs(panel, opens.index, opens.columns))


def daily_correlations(x, y):
    """x、y 已按同一批有效股票配对；样本数用于后续复合时收紧门槛。"""
    count = x.count(axis=1)
    return pd.DataFrame({"n": count, "ic": x.corrwith(y, axis=1).where(count >= 3),
                         "rank_ic": x.rank(axis=1).corrwith(y.rank(axis=1), axis=1).where(count >= 3)})


def eligible_pool_benchmark(panel, opens, config, execution=None):
    """按同样停牌交易约束执行的合资格股票等权基准收益。"""
    calendar = pd.DatetimeIndex(pd.to_datetime(panel.manifest["calendar"]))
    eligible = panel.matrix("eligible", calendar, opens.columns).fillna(False).astype(bool)
    eligible &= trading_mask(panel, calendar, opens.columns)
    mask = panel.selection_members(opens.index, opens.columns, config)
    mask &= eligible.shift(1, fill_value=False).loc[opens.index]
    weights = mask.astype(float)
    weights = weights.div(weights.sum(axis=1).clip(lower=1), axis=0)
    if execution is None:
        execution = execution_inputs(panel, opens.index, opens.columns)
    benchmark, _, _ = holding_returns(weights, execution, config, horizon=1)
    return benchmark


def _summary(daily, portfolios, config, benchmark=None):
    row = {}
    for metric in ("ic", "rank_ic"):
        stats = ic_statistics(daily[metric])
        for field, key in (("mean", "mean"), ("ir", "ir"), ("t", "t_hac"), ("p", "p_hac")):
            row[f"{metric}_{field}"] = stats[key]
    for strategy, (returns, turnover) in portfolios.items():
        ret = returns.loc[daily.index]
        stats = period_statistics(ret, 1, config)
        row.update({f"{strategy}_sharpe": stats["sharpe_rf0"],
                    f"{strategy}_turnover": turnover.loc[daily.index].where(ret.notna()).mean(),
                    f"{strategy}_return": stats["total_return"],
                    f"{strategy}_max_drawdown": stats["max_drawdown"]})
        if benchmark is not None and strategy.startswith("long"):
            active = ret - benchmark.loc[ret.index]
            row[f"{strategy}_annual_excess_return"] = active.mean() * config.annualization
            row[f"{strategy}_information_ratio"] = annual_information_ratio(active, config.annualization)
    return row


def aligned_daily_tables(opens, factors, config, *, start=None, end=None, save_factor=None, benchmark=None, execution=None):
    """已按入场日对齐的信号直接进入分层评估，每段从现金起算。"""
    if config.horizons != [1] or config.quantiles < 4:
        raise ValueError("每日分层比较要求 horizons=[1] 且 quantiles >= 4")
    if execution is None:
        raise ValueError("停牌回测需要 execution 数据，请重新运行家族测试并读取执行数据")
    q = config.quantiles
    top, second = f"longG{q}", f"longG{q - 1}"
    opens = opens.loc[config.start:config.end].loc[start:end]
    dates = opens.index
    if len(dates) < 2:
        raise ValueError("分析期至少需要两个交易日")
    forward = future_labels(opens, 1, config).loc[dates]
    summaries, cumulative_ic, long_returns, ls_returns = {}, {}, {}, {}
    for name, aligned in factors:
        if name in summaries:
            raise ValueError(f"重复因子名 {name}")
        print(f"计算 {name}", flush=True)
        signal = aligned.reindex(index=dates, columns=opens.columns).replace([np.inf, -np.inf], np.nan)
        # 排名之前就取双方共同有效的股票，保留并列平均名次。
        x = signal.where(forward.notna())
        y = forward.where(signal.notna())
        daily = daily_correlations(x, y)
        portfolios = {}
        labels = quantile_groups(signal, q)
        def leg(g):
            members = labels.eq(g)
            return members.div(members.sum(axis=1).clip(lower=1), axis=0) * config.gross_exposure

        for strategy, high, low in (("ls_outer", q, 1), ("ls_inner", q - 1, 2),
                                     (top, q, None), (second, q - 1, None)):
            weights = leg(high)
            if low is not None:
                weights = (weights - leg(low)) / 2
            ret, turnover, _ = holding_returns(weights, execution, config)
            portfolios[strategy] = ret, turnover
            if strategy in {top, "ls_outer"}:
                # 标签记在入场日，收益到次日开盘才确认；首日为初始净值。
                cumulative = ((1 + ret).cumprod() - 1).shift(1)
                cumulative.iloc[0] = 0.
                (long_returns if strategy == top else ls_returns)[name] = cumulative
        summaries[name] = _summary(daily, portfolios, config, benchmark)
        cumulative_ic[name] = daily.ic.cumsum()
        if save_factor is not None:
            research = daily.loc[:config.research_end]
            save_factor(name, signal, daily, _summary(research, portfolios, config, benchmark))
    if not summaries:
        raise ValueError("至少需要一个因子")
    return {"factor_summary": pd.DataFrame.from_dict(summaries, orient="index").rename_axis("factor"),
            "cumulative_ic": pd.DataFrame(cumulative_ic),
            f"{top}_cumulative_return": pd.DataFrame(long_returns),
            "ls_outer_cumulative_return": pd.DataFrame(ls_returns)}
