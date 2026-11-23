"""预测标签仅供分析，不会输入信号、权重或成交模块。"""
import numpy as np
import pandas as pd


def future_labels(adj_open, horizon, config):
    # 信号矩阵已经 delay 对齐，此处从交易日开盘起计算 h 日开盘到开盘收益。
    labels = adj_open.shift(-horizon) / adj_open - 1
    ends = pd.Series(adj_open.index, index=adj_open.index).shift(-horizon)
    for boundary in [config.research_end, config.validation_end, config.end]:
        crossed = (adj_open.index <= pd.Timestamp(boundary)) & (ends > pd.Timestamp(boundary))
        labels.loc[crossed] = np.nan
    return labels
