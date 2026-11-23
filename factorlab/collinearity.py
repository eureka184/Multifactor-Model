"""共线性诊断：截面因子相关性与单因子截面回归收益率相关性。

回归收益率是 r(t,t+h)=a+beta*f(t)+epsilon 中的 beta，非多空组合PNL。
输入信号必须已经按Delay对齐；这里不会再shift信号。每个h只取调仓日。
"""
import numpy as np
import pandas as pd


def univariate_slope(x, y, min_stocks=3):
    pair = pd.concat([x.rename('x'), y.rename('y')], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < min_stocks:
        return np.nan, len(pair)
    # 包含截距的OLS可用去均值后的内积直接计算。
    xc = pair.x - pair.x.mean()
    denom = np.dot(xc, xc)
    if denom <= 1e-20:
        return np.nan, len(pair)
    return float(np.dot(xc, pair.y-pair.y.mean())/denom), len(pair)


def pairwise_counts(frame):
    mask = frame.notna().astype('int64')
    return mask.T @ mask


def cross_sectional_correlations(signals, dates, symbols, min_stocks=20):
    names = list(signals)
    records = []
    for date in dates:
        section = pd.DataFrame({name: signals[name].loc[date].reindex(symbols) for name in names})
        section = section.replace([np.inf, -np.inf], np.nan)
        for i, left in enumerate(names):
            for right in names[i+1:]:
                pair = section[[left, right]].dropna()
                valid = len(pair) >= min_stocks and (pair.nunique() > 1).all()
                records.append({'date': date, 'factor_a': left, 'factor_b': right, 'n_stocks': len(pair),
                                'pearson': pair[left].corr(pair[right]) if valid else np.nan,
                                'spearman': pair[left].rank().corr(pair[right].rank()) if valid else np.nan})
    return pd.DataFrame(records)


def correlation_matrix(summary, names, column):
    # 对角线不强制填1：恒定或未覆盖因子不应伪装成有效序列。
    result = pd.DataFrame(np.nan, index=names, columns=names)
    for row in summary.to_dict('records'):
        a, b = row['factor_a'], row['factor_b']
        result.loc[a,b] = result.loc[b,a] = row[column]
    return result


def vif_snapshot(section, min_stocks=20):
    """可选的联合诊断。完整样本不足时返回NaN，完全线性依赖返回inf。"""
    clean = section.replace([np.inf, -np.inf], np.nan).dropna()
    k = len(section.columns)
    result = dict.fromkeys(section.columns, np.nan)
    if len(clean) < max(min_stocks, k+2) or k < 2:
        return result, len(clean), np.nan, 'insufficient_common_sample'
    if (clean.std() <= 1e-14).any():
        return result, len(clean), np.nan, 'constant_column'
    z = ((clean-clean.mean())/clean.std()).to_numpy()
    condition = float(np.linalg.cond(z))
    for i, name in enumerate(clean.columns):
        x = np.delete(z, i, axis=1)
        fitted = x @ np.linalg.lstsq(x, z[:,i], rcond=None)[0]
        sse = np.square(z[:,i]-fitted).sum()
        result[name] = np.inf if sse <= 1e-12 else float(np.square(z[:,i]).sum()/sse)
    return result, len(clean), condition, 'ok'
