"""合成数据仅用于跑通框架；随机信号不是待研究的真实因子。"""
import numpy as np
import pandas as pd
from factorlab.data import Panel


def make_demo(start="2019-01-01", end="2025-12-31", n=60, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end, name="date")
    symbols = [f"DEMO{i:04d}" for i in range(n)]
    shape = (len(dates), n)
    overnight = rng.normal(0, .004, shape)
    intraday = rng.normal(.0001, .009, shape)
    close = 20 * np.cumprod((1 + overnight) * (1 + intraday), axis=0)
    op = close / (1 + intraday)
    bars = pd.DataFrame({"date": np.repeat(dates, n), "symbol": np.tile(symbols, len(dates)),
                         "open": op.ravel(), "close": close.ravel(), "adj_open": op.ravel(), "adj_close": close.ravel(),
                         "isST": "0", "ipo_date": dates[0] - pd.DateOffset(years=2),
                         "eligible": True, "tradestatus": "1",
                         "high": np.maximum(op, close).ravel() * 1.01,
                         "low": np.minimum(op, close).ravel() * .99,
                         "turn": rng.lognormal(0, .3, shape).ravel(),
                         "pb_mrq": rng.uniform(.8, 6., shape).ravel(),
                         "total_market_cap": rng.lognormal(23., 1., shape).ravel()})
    next_day = bars.date.map(pd.Series(dates[1:], index=dates[:-1]))
    bars["total_market_cap_available_from"] = next_day
    bars["valuation_available_from"] = next_day
    member = pd.DataFrame({"symbol": symbols, "valid_from": dates[0], "valid_to": pd.NaT, "available_from": dates[0]})
    groups = member.copy()
    groups["industry_l1"] = [f"G{i % 6}" for i in range(n)]
    groups["industry_l2"] = groups.industry_l1 + "_SUB"
    signal = pd.DataFrame(rng.normal(size=shape), index=dates, columns=pd.Index(symbols, name="symbol"))
    manifest = {"synthetic": True, "pit_verified": True, "corporate_actions_verified": True,
                "calendar": dates.strftime("%Y-%m-%d").tolist(),
                "warnings": ["纯合成价格、行业和随机信号；工作日历包含中国节假日，仅用于验证程序。"]}
    return Panel(bars, member, groups, manifest), signal
