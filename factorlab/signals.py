"""日线信号在收盘后可用；shift 只在这里执行一次。"""
import numpy as np
import pandas as pd

def winsorize(frame, method='mad', k=3., quantile=.05):
    """每日截面缩尾；MAD=0 时保持原值并由后续标准化处理，避免整行抹平。"""
    if method == 'none':
        return frame.copy()
    if method == 'quantile':
        lower, upper = frame.quantile(quantile, axis=1), frame.quantile(1-quantile, axis=1)
    else:
        center = frame.median(axis=1) if method == 'mad' else frame.mean(axis=1)
        scale = (frame.sub(center, axis=0).abs().median(axis=1) * 1.4826
                 if method == 'mad' else frame.std(axis=1))
        scale = scale.replace(0, np.nan)
        lower, upper = center-k*scale, center+k*scale
    return frame.clip(lower=lower, upper=upper, axis=0)


def prepare_signals(raw, membership, eligible, groups, config):
    # 先限制当时可参与研究的股票，再进行截面运算，防止池外股票影响排名。
    source = raw.where(membership & eligible)
    clipped = winsorize(source, config.winsor_method, config.winsor_k, config.winsor_quantile)
    neutral = clipped.copy()
    input_count = clipped.count(axis=1)
    if config.neutralization == "market":
        neutral = clipped.sub(clipped.mean(axis=1), axis=0)
        neutral.loc[input_count < config.min_group_size] = np.nan
    elif config.neutralization != "none":
        # 只展开有效观测，按信号日及行业批量去均值。
        values = clipped.to_numpy(dtype=float)
        rows, cols = np.where(np.isfinite(values))
        labels = groups.reindex_like(clipped).to_numpy()[rows, cols]
        observations = pd.Series(values[rows, cols])
        by_industry = observations.groupby([rows, labels], sort=False)
        residual = (observations - by_industry.transform("mean")).where(
            by_industry.transform("count") >= config.min_group_size)
        data = np.full(values.shape, np.nan)
        data[rows, cols] = residual
        neutral = pd.DataFrame(data, index=clipped.index, columns=clipped.columns)
    source = neutral.copy()
    if config.normalization == "rank":
        source = source.rank(axis=1, pct=True) - .5
    elif config.normalization == "zscore":
        source = source.sub(source.mean(axis=1), axis=0).div(source.std(axis=1).replace(0, np.nan), axis=0)
    elif config.normalization == "median":
        deviations = source.sub(source.median(axis=1), axis=0)
        mad = deviations.abs().median(axis=1)
        source = deviations.div((1.4826 * mad).replace(0, np.nan), axis=0)
    decayed = source.copy()
    if config.decay > 1:
        weights = np.arange(1, config.decay + 1, dtype=float)
        decayed = source.rolling(config.decay, min_periods=config.decay).apply(
            lambda x: np.dot(x, weights) / weights.sum(), raw=True)
    # 当日开盘使用 t-delay 的收盘信号；当日涨跌停信息不用于截面选择。
    delayed = decayed.shift(config.delay).where(membership & eligible.shift(1, fill_value=False))
    coverage = pd.DataFrame({"input_count": input_count, "group_dropped": input_count - neutral.count(axis=1)})
    coverage.index.name = "date"
    coverage["valid_count"] = delayed.notna().sum(axis=1)
    # neutral 保留为既有 Notebook 使用的交易日信号；demeaned 是信号日的行业残差。
    return {"winsorized": clipped, "demeaned": neutral, "source": source, "decayed": decayed,
            "delayed": delayed, "neutral": delayed}, coverage
