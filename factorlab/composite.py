"""将已对齐到入场日的多个信号合成一个截面分数。"""
import numpy as np
import pandas as pd

from .analytics import future_labels
from .daily_comparison import daily_correlations


def _daily_statistics(score, forward, min_stocks, cached_ic=None):
    """按入场日记账。该行收益和三个统计量到出场日开盘才可知。"""
    x = score.where(forward.notna())
    y = forward.where(score.notna())
    daily = daily_correlations(x, y) if cached_ic is None else cached_ic
    enough = daily["n"] >= min_stocks
    centered = x.sub(x.mean(axis=1), axis=0)
    # 含截距一元 OLS 的斜率。每个因子单独回归，每天得到一个因子收益率。
    beta = (centered * y.sub(y.mean(axis=1), axis=0)).sum(axis=1).div(
        centered.pow(2).sum(axis=1).replace(0, np.nan))
    return pd.DataFrame({"收益率": beta, "IC": daily["ic"], "RankIC": daily["rank_ic"]}
                        ).where(enough, axis=0)


def _daily_joint_betas(signals, forward, min_stocks):
    """每个入场日做一次带截距的截面 OLS，列顺序与输入因子一致。"""
    factors = [frame.to_numpy(dtype=float, copy=False) for frame in signals.values()]
    n_params = len(factors) + 1
    betas = np.full((len(forward), len(factors)), np.nan)
    for day, returns in enumerate(forward.to_numpy(dtype=float, copy=False)):
        # 只拼当日截面，避免为全部交易日额外构造股票 × 因子的三维数组。
        scores = np.column_stack([factor[day] for factor in factors])
        valid = np.isfinite(returns) & np.isfinite(scores).all(axis=1)
        n = valid.sum()
        if n < max(min_stocks, n_params):
            continue
        design = np.column_stack([np.ones(n), scores[valid]])
        coefficients, _, rank, _ = np.linalg.lstsq(design, returns[valid], rcond=None)
        # 完全共线时各因子的独立系数无法识别，整日留空；截距不参与加权。
        if rank == n_params:
            betas[day] = coefficients[1:]
    return pd.DataFrame(betas, index=forward.index, columns=list(signals))


def _expanding_weights(stat, config, min_periods):
    """只使用决策时已经实现的收益，保留因子方向并按绝对权重归一。"""
    horizon, = config.horizons
    known = stat.shift(horizon + config.delay)
    mean = known.expanding(min_periods=min_periods).mean()
    gross = mean.abs().sum(axis=1, skipna=False).replace(0, np.nan)
    return mean.div(gross, axis=0)


def _zscore(frame):
    return frame.sub(frame.mean(axis=1), axis=0).div(frame.std(axis=1).replace(0, np.nan), axis=0)


def equal_weight_score(aligned_scores):
    """将同一时点的成分分数等权平均，再做截面 Z-score。缺少任一成分时留空。"""
    frames = list(aligned_scores)
    if len(frames) < 2:
        raise ValueError("等权复合至少需要两个因子")
    average = (sum(frames) / len(frames)).replace([np.inf, -np.inf], np.nan)
    return _zscore(average)


def compose_factors(opens, aligned_factors, config, *, min_periods=20, min_stocks=20,
                    cached_ic=None, methods=None):
    """返回三个字典，依次为复合分数、各方案入场日权重、按入场日记录的统计量。

    opens 使用完整交易日历；aligned_factors 由 prepare_daily_inputs 生成。
    原始因子的方向应在研究设计时确定。排序按分数从低到高，使用共同有效股票。
    methods 可指定要生成的方案名；省略时生成全部方案。第三项仍为原始逐日统计量。
    """
    if len(config.horizons) != 1:
        raise ValueError("每次复合请选择一个收益期限")
    if min_periods < 1 or min_stocks < 3:
        raise ValueError("要求 min_periods >= 1 且 min_stocks >= 3")
    forward = future_labels(opens, config.horizons[0], config).loc[config.start:config.end]
    parts, signals = {}, {}
    for name, aligned in aligned_factors:
        if name in signals:
            raise ValueError(f"重复因子名 {name}")
        score = aligned.reindex_like(forward).replace([np.inf, -np.inf], np.nan)
        signals[name] = score
        daily = None if cached_ic is None else cached_ic[name]
        if daily is not None and not daily.index.equals(forward.index):
            raise ValueError(f"{name} 的 IC 日期与收益日期不一致")
        parts[name] = _daily_statistics(score, forward, min_stocks, daily)
    if len(signals) < 2:
        raise ValueError("因子复合至少需要两个命名因子")
    stats = {metric: pd.DataFrame({n: frame[metric] for n, frame in parts.items()})
             for metric in ("收益率", "IC")}
    stats["多元回归"] = _daily_joint_betas(signals, forward, min_stocks)
    available = {"等权相加", "排序加权_相加", *(f"{metric}加权_扩展均值" for metric in stats)}
    requested = available if methods is None else set(methods)
    if not requested or not requested.issubset(available):
        raise ValueError(f"请选择有效的复合方案，可选值为 {sorted(available)}")
    weights, composites = {}, {}
    # 等权直接平均各因子的入场日分数，任一分数缺失会传递到该股票的结果。
    if "等权相加" in requested:
        weights["等权相加"] = pd.DataFrame(1.0 / len(signals), index=forward.index, columns=list(signals))
        composites["等权相加"] = equal_weight_score(signals.values())
    for metric, history in stats.items():
        key = f"{metric}加权_扩展均值"
        if key in requested:
            weight = _expanding_weights(history, config, min_periods)
            weights[key] = weight
            total = sum(score.mul(weight[name], axis=0) for name, score in signals.items())
            composites[key] = _zscore(total)

    if "排序加权_相加" in requested:
        common = np.logical_and.reduce([score.notna().to_numpy() for score in signals.values()])
        rank_sum = sum(score.where(common).rank(axis=1, method="average") for score in signals.values())
        composites["排序加权_相加"] = _zscore(rank_sum)
    return composites, weights, stats
