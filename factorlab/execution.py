"""日频停牌执行：复权经济单位、开盘估值、零费用，调仓间保留真实仓位。

这里只模拟整日停牌和已有买卖掩码，不推断涨跌停或盘中停牌。
"""
import numpy as np
import pandas as pd


def trading_mask(panel, dates, symbols):
    if "tradestatus" in panel.bars:
        return panel.matrix("tradestatus", dates, symbols).apply(pd.to_numeric, errors="coerce").eq(1)
    if "can_buy" in panel.bars and "can_sell" in panel.bars:
        # 合成/本地导入面板没有状态字段时，使用显式成交掩码。
        return (panel.matrix("can_buy", dates, symbols).eq(True)
                | panel.matrix("can_sell", dates, symbols).eq(True))
    return panel.matrix("eligible", dates, symbols).eq(True)


def execution_inputs(panel, dates, symbols):
    traded = trading_mask(panel, dates, symbols)
    suspended = (panel.matrix("tradestatus", dates, symbols).apply(pd.to_numeric, errors="coerce").eq(0)
                 if "tradestatus" in panel.bars else pd.DataFrame(False, index=dates, columns=symbols))
    result = {k: panel.matrix(k, dates, symbols) for k in ("adj_open", "adj_close")}
    result["can_buy"] = traded & panel.matrix("can_buy", dates, symbols).eq(True) if "can_buy" in panel.bars else traded
    result["can_sell"] = traded & panel.matrix("can_sell", dates, symbols).eq(True) if "can_sell" in panel.bars else traded
    result["suspended"] = suspended
    return result


def stale_policy_note(policy, max_days):
    if policy == "settle_last":
        return (f"近似结算：持仓连续未知缺价超过{max_days}个交易日，按末次可用估值假设现金结算；"
                "多头收款、空头付款，无结算费用，不计成交换手。不是实际成交或真实退市回收金额，"
                "未处理换股权益；IC标签不填补。详见 execution_daily.csv 中的假设结算列。")
    return f"持仓连续未知缺价超过{max_days}个交易日即停止；不做假设结算。"


def holding_returns(weights, execution, config, horizon=1):
    """返回入场日索引的持有期收益、实际双边换手及逐日账户审计。

    weights 在调仓日给出目标权重。各研究阶段独立从现金起算，跨边界及
    不完整区间不建新仓。卖出失败继续持有；买入失败留现金；只在调仓日重试。
    停牌估值允许沿用已知复权收盘价；未知缺价在严格模式下留空并超期报错，
    stale_price_policy='settle_last' 时超期按末次可用估值假设现金结算。
    """
    dates, symbols = weights.index, weights.columns
    frames = {k: v.reindex(index=dates, columns=symbols) for k, v in execution.items()}
    op, cl = (frames[k].to_numpy(float) for k in ("adj_open", "adj_close"))
    buy, sell, suspended = (frames[k].fillna(False).to_numpy(bool)
                            for k in ("can_buy", "can_sell", "suspended"))
    target = weights.fillna(0).to_numpy(float)
    returns = pd.Series(np.nan, index=dates, dtype=float)
    turnovers = returns.copy()
    ends = np.arange(len(dates)) + horizon
    boundaries = pd.to_datetime([config.research_end, config.validation_end]).to_numpy(dtype="datetime64[ns]")
    stage = np.searchsorted(boundaries, dates.to_numpy(dtype="datetime64[ns]"), side="left")
    records = []
    schedule = set(range(0, len(dates), horizon))
    for phase in np.unique(stage):
        positions = np.flatnonzero(stage == phase)
        qty = np.zeros(len(symbols))
        last = np.full(len(symbols), np.nan)
        cash = float(config.initial_cash)
        stale = np.zeros(len(symbols), dtype=int)
        navs, unknown_days, traded = {}, {}, {}
        for t in positions:
            good_open = np.isfinite(op[t]) & (op[t] > 0)
            # 停牌报价可能只是数据商复制的旧价，已有估值优先沿用。
            mark = np.where(good_open & ~suspended[t], op[t], last)
            held = np.abs(qty) > 1e-12
            unknown = held & ~suspended[t] & ~good_open
            stale = np.where(unknown, stale + 1, 0)
            due = stale > config.max_stale_days
            if due.any() and config.stale_price_policy == "error":
                raise ValueError(f"{dates[t]}: 持仓未知缺价超过上限；需核实停牌/退市，不能假设结算")
            if (held & ~np.isfinite(mark)).any():
                raise ValueError(f"{dates[t]}: 持仓无可用估值")
            nav = cash + np.dot(qty, np.nan_to_num(mark))
            if not np.isfinite(nav) or nav <= 0:
                raise ValueError(f"{dates[t]}: 净资产非正或无效")
            navs[t], unknown_days[t] = nav, bool(unknown.any())
            settlement_cash_flow = settlement_abs_value = 0.
            settled_symbols = []
            if due.any():
                # 仅用截至当日已知信息触发，按末次可用估值转现金，净资产不变且不计换手。
                for i in np.flatnonzero(due):
                    value = qty[i] * mark[i]
                    cash += value
                    settlement_cash_flow += value
                    settlement_abs_value += abs(value)
                    settled_symbols.append(str(symbols[i]))
                    qty[i] = 0.
                    stale[i] = 0
            volume = 0.
            rejected = 0
            rebalance = t in schedule and ends[t] < len(dates) and stage[ends[t]] == phase
            if rebalance:
                desired = np.divide(target[t] * nav, mark, out=qty.copy(), where=np.isfinite(mark) & (mark > 0))
                # 新仓没有可用价格时也记录拒单。
                rejected += int(((target[t] != 0) & ~np.isfinite(mark)).sum())
                delta = desired - qty
                allowed = good_open & ~suspended[t] & np.where(delta > 0, buy[t], sell[t])
                rejected += int(((np.abs(delta) > 1e-12) & ~allowed).sum())
                delta = np.where(allowed, delta, 0.)
                sales = np.minimum(delta, 0.)
                prices = np.where(good_open, op[t], 0.)
                available = cash - np.dot(sales, prices)
                purchases = np.maximum(delta, 0.)
                needed = np.dot(purchases, prices)
                if needed > max(available, 0):
                    purchases *= max(available, 0) / needed
                delta = sales + purchases
                cash -= np.dot(delta, prices)
                qty += delta
                volume = np.dot(np.abs(delta), prices) / nav
            traded[t] = volume
            records.append({"date": dates[t], "nav_open": nav, "cash_after_trade": cash,
                            "turnover_two_way": volume, "blocked_orders": rejected,
                            "suspended_positions": int((suspended[t] & (np.abs(qty) > 1e-12)).sum()),
                            "unknown_valuation": bool(unknown.any()), "rebalance": rebalance,
                            "assumed_settlement_count": len(settled_symbols),
                            "assumed_settlement_cash_flow": settlement_cash_flow,
                            "assumed_settlement_abs_value": settlement_abs_value,
                            "settled_symbols": ",".join(settled_symbols)})
            # 收盘价只供下一交易日估值使用，不能用于当天开盘决策。
            good_close = np.isfinite(cl[t]) & (cl[t] > 0) & ~suspended[t]
            last = np.where(good_close, cl[t], mark)
        for t in positions:
            e = ends[t]
            if t in schedule and e in navs:
                if config.stale_price_policy == "settle_last" or not any(unknown_days[k] for k in range(t, e + 1)):
                    returns.iloc[t] = navs[e] / navs[t] - 1
                turnovers.iloc[t] = traded[t]
    return returns, turnovers, pd.DataFrame(records).set_index("date")
