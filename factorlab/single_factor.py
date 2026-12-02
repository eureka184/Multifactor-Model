"""单因子检验：按调仓日分组，以复权开盘到开盘收益计算等权理论毛收益。"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy import stats
from .signals import prepare_signals, neutralization_inputs
from .analytics import future_labels
from .execution import execution_inputs, trading_mask, holding_returns, stale_policy_note
from .reports import chinese_table


def quantile_groups(signal, count):
    """并列因子保留同组；不足完整分位组时当日不配置，避免偷偷改变G1/GQ含义。"""
    result = pd.DataFrame(np.nan, index=signal.index, columns=signal.columns)
    for date, row in signal.iterrows():
        valid = row.dropna()
        if len(valid) < count or valid.nunique() < count:
            continue
        # 沿用原分位边界及并列值归属，仅反转组号。
        labels = count - pd.qcut(-valid, count, labels=False, duplicates='drop')
        if labels.nunique() == count:
            result.loc[date, labels.index] = labels
    return result


def ic_statistics(values, spacing=1):
    """同时报告传统t检验和Newey-West修正；IR=均值/标准差，不混用年化口径。"""
    x = pd.Series(values).dropna().to_numpy(float)
    n = len(x)
    result = dict(n=n, mean=np.nan, std=np.nan, ir=np.nan, annualized_ir=np.nan,
                  skew=np.nan, excess_kurtosis=np.nan, t_iid=np.nan, p_iid=np.nan,
                  hac_lags=0, t_hac=np.nan, p_hac=np.nan, positive_fraction=np.nan)
    if not n:
        return result
    result.update(mean=float(x.mean()), positive_fraction=float((x > 0).mean()))
    if n < 3 or x.std(ddof=1) < 1e-14:
        return result
    std = x.std(ddof=1)
    t = x.mean() / (std / np.sqrt(n))
    lag = min(n-1, int(np.floor(4 * (n/100)**(2/9))))
    centered = x-x.mean()
    long_var = np.dot(centered, centered)/n
    for k in range(1, lag+1):
        long_var += 2*(1-k/(lag+1))*np.dot(centered[k:], centered[:-k])/n
    hac_t = x.mean()/np.sqrt(long_var/n) if long_var > 1e-20 else np.nan
    result.update(std=float(std), ir=float(x.mean()/std), annualized_ir=float(x.mean()/std*np.sqrt(252/spacing)),
                  skew=float(stats.skew(x, bias=False)), excess_kurtosis=float(stats.kurtosis(x, bias=False)),
                  t_iid=float(t), p_iid=float(2*stats.t.sf(abs(t), n-1)), hac_lags=lag,
                  t_hac=float(hac_t), p_hac=float(2*stats.norm.sf(abs(hac_t))))
    return result


def layer_weights(groups, long_group=None, short_group=None, cap=1., gross=1.):
    weights = pd.DataFrame(0., index=groups.index, columns=groups.columns)
    paired = long_group is not None and short_group is not None
    for date, row in groups.iterrows():
        longs = row.index[row == long_group] if long_group is not None else []
        shorts = row.index[row == short_group] if short_group is not None else []
        if paired:
            budget = min(gross/2, len(longs)*cap, len(shorts)*cap)
            if budget:
                weights.loc[date, longs] = budget/len(longs)
                weights.loc[date, shorts] = -budget/len(shorts)
        else:
            names = longs if long_group is not None else shorts
            if len(names):
                weights.loc[date, names] = (1 if long_group is not None else -1)*min(gross/len(names), cap)
    return weights


def annual_information_ratio(excess, frequency):
    """按有效持有期超额的样本标准差计算年化信息比率。"""
    tracking_error = excess.std(ddof=1)
    if not np.isfinite(tracking_error) or tracking_error <= 1e-14:
        return np.nan
    return excess.mean() / tracking_error * np.sqrt(frequency)


def period_statistics(returns, h, config):
    """按已观察的持有期收益计算，波动和回撤只反映调仓频率。"""
    r = returns.dropna()
    result = {'periods': len(r), 'missing_periods': int(returns.isna().sum()), 'cost_total': 0.}
    if r.empty:
        for key in ('total_return', 'annual_return', 'volatility', 'sharpe_rf0', 'max_drawdown', 'period_win_rate', 'pnl'):
            result[key] = np.nan
        return result
    wealth = (1 + r).cumprod()
    frequency = config.annualization / h
    std = r.std()
    result.update(
        total_return=wealth.iloc[-1] - 1,
        annual_return=wealth.iloc[-1] ** (frequency / len(r)) - 1 if wealth.iloc[-1] > 0 else np.nan,
        volatility=std * np.sqrt(frequency),
        sharpe_rf0=r.mean() / std * np.sqrt(frequency) if std > 0 else np.nan,
        max_drawdown=(wealth / wealth.cummax().clip(lower=1.) - 1).min(),
        period_win_rate=r.gt(0).mean(),
        pnl=(wealth.iloc[-1] - 1) * config.initial_cash,
    )
    return result


def rebalance_turnovers(labels, opens, schedule, config, strategies):
    """每次调仓买卖金额之和/组合净值；初始建仓计入。"""
    from .daily_comparison import _portfolio

    groups = labels.reindex(index=schedule, columns=opens.columns)
    prices = opens.reindex(schedule)
    realized = prices.shift(-1) / prices - 1
    result = {}
    for strategy in strategies:
        if strategy == "LS_outer":
            high, low, scale = config.quantiles, 1, config.gross_exposure / 2
        elif strategy == "LS_inner":
            high, low, scale = config.quantiles - 1, 2, config.gross_exposure / 2
        else:
            high, low = int(strategy.split("_G")[1]), None
            scale = -config.gross_exposure if strategy.startswith("short_") else config.gross_exposure
        held = groups.eq(high)
        weights = held.div(held.sum(axis=1).clip(lower=1), axis=0) * scale
        if low is not None:
            short = groups.eq(low)
            weights -= short.div(short.sum(axis=1).clip(lower=1), axis=0) * scale
        _, result[strategy] = _portfolio(weights, realized, realized)
    return pd.DataFrame(result)


def run_single_factor(panel, raw, config, output, name='external', write_report=True):
    quality = panel.validate(config)
    out = Path(output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'输出目录非空，请换新目录: {out}')
    dates = pd.DatetimeIndex(pd.to_datetime(panel.manifest['calendar']), name='date')
    dates = dates[(dates >= config.warmup_start) & (dates <= config.end)]
    symbols = pd.Index(sorted(panel.bars.symbol.unique()), name='symbol')
    raw = raw.reindex(index=dates, columns=symbols)
    member = panel.selection_members(dates, symbols, config)
    eligible = panel.matrix('eligible', dates, symbols).fillna(False).astype(bool)
    eligible &= trading_mask(panel, dates, symbols)
    groups, size = neutralization_inputs(panel, dates, symbols, config)
    stages, coverage = prepare_signals(raw, member, eligible, groups, config, size=size)
    trading_dates = dates[dates >= config.start]
    signal = stages['neutral'].loc[trading_dates]
    if signal.notna().sum().sum() == 0:
        raise ValueError('没有可用信号：检查窗口、行业覆盖与最小组大小')
    out.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(out/'factor_raw.parquet')
    for key, frame in stages.items():
        frame.to_parquet(out/f'factor_{key}.parquet')
    coverage.loc[trading_dates].to_csv(out/'coverage.csv')
    labels = quantile_groups(signal, config.quantiles)
    labels.to_parquet(out/'group_assignments.parquet')
    summaries, metric_rows = [], []
    report_data = []
    settlement_counts = {}
    benchmark_mask = member & eligible.shift(1, fill_value=False)
    open_prices = panel.matrix('adj_open', dates, symbols).where(trading_mask(panel, dates, symbols))
    execution = execution_inputs(panel, trading_dates, symbols)
    for h in config.horizons:
        folder = out/f'period_{h}'
        folder.mkdir()
        schedule = trading_dates[::h]
        future = future_labels(open_prices, h, config).reindex(trading_dates)
        exit_dates = pd.Series(trading_dates, index=trading_dates).shift(-h).loc[schedule]
        # 跨研究/验证边界的收益与 IC 同步剔除，尾部不足 h 日也不视作零收益。
        usable = exit_dates.notna()
        for boundary in (config.research_end, config.validation_end):
            usable &= ~((schedule <= pd.Timestamp(boundary)) & (exit_dates > boundary))

        records, group_records = [], []
        group_ids = range(1, config.quantiles + 1)
        for date in schedule:
            section = pd.DataFrame({'factor': signal.loc[date], 'future': future.loc[date],
                                    'group': labels.loc[date]})
            pair = section[['factor', 'future']].dropna()
            valid = len(pair) >= 3 and (pair.nunique() > 1).all()
            row = {'date': date, 'n': len(pair),
                   'ic': pair.factor.corr(pair.future) if valid else np.nan,
                   'rank_ic': pair.factor.rank().corr(pair.future.rank()) if valid else np.nan}
            # 保留原有单调性定义：组号与组内可观测平均收益的 Pearson 相关。
            means = section.groupby('group').future.mean().dropna()
            row['group_ic'] = (pd.Series(means.index.to_numpy(), index=means.index).corr(means)
                               if len(means) >= 3 and means.nunique() > 1 else np.nan)
            for group in group_ids:
                members = section.loc[section.group.eq(group), ['factor', 'future']]
                paired = members.dropna()
                n = len(paired)
                valid = n >= 3 and (paired.nunique() > 1).all()
                rank_ic = paired.factor.rank().corr(paired.future.rank()) if valid else np.nan
                row[f'within_rank_ic_G{group}'] = rank_ic
                group_records.append({'date': date, 'exit_date': exit_dates.loc[date], 'group': group,
                                      'n_assigned': len(members), 'n_valid': n, 'rank_ic': rank_ic,
                                      'gross_return': paired.future.mean() if n and n == len(members) else np.nan})
            records.append(row)

        ic_frame = pd.DataFrame(records).set_index('date')
        ic_frame.to_csv(folder/'ic.csv')
        ic_frame[['ic', 'rank_ic']].cumsum().to_csv(folder/'cumulative_ic.csv')
        groups_detail = pd.DataFrame(group_records)
        groups_detail.to_csv(folder/'group_diagnostics.csv', index=False)
        for period, subset in [('all', ic_frame), ('research', ic_frame.loc[:config.research_end]),
                               ('validation', ic_frame.loc[(ic_frame.index > config.research_end) & (ic_frame.index <= config.validation_end)]),
                               ('test', ic_frame.loc[ic_frame.index > config.validation_end])]:
            for kind in ic_frame.columns.drop('n'):
                summaries.append({'horizon': h, 'period': period, 'metric': kind, **ic_statistics(subset[kind], h)})

        spreads = [('LS_outer', config.quantiles, 1)]
        if config.quantiles >= 4:
            spreads.append(('LS_inner', config.quantiles-1, 2))
        executed, turnover_rows, audit_rows = {}, {}, []
        strategies = [(f'long_G{g}', g, None) for g in group_ids]
        strategies += [(f'short_G{g}', None, g) for g in sorted({1, 2, config.quantiles-1, config.quantiles})]
        strategies += spreads
        for key, high, low in strategies:
            weights = layer_weights(labels, high, low, gross=config.gross_exposure)
            ret, turn, audit = holding_returns(weights, execution, config, h)
            executed[key] = ret.loc[schedule]
            turnover_rows[key] = turn.loc[schedule]
            audit_rows.append(audit.assign(strategy=key))
        returns = pd.DataFrame(executed)
        turnover = pd.DataFrame(turnover_rows)
        turnover.to_csv(folder/'turnovers.csv')
        # 基准也遵守同样的交易约束，避免把可执行组合与缺价均值相减。
        benchmark_weights = benchmark_mask.loc[trading_dates].astype(float)
        benchmark_weights = benchmark_weights.div(benchmark_weights.sum(axis=1).clip(lower=1), axis=0)
        benchmark, _, benchmark_audit = holding_returns(benchmark_weights, execution, config, h)
        audit_rows.append(benchmark_audit.assign(strategy='benchmark'))
        audit_frame = pd.concat(audit_rows)
        audit_frame.to_csv(folder/'execution_daily.csv')
        counts = audit_frame.groupby('strategy')['assumed_settlement_count'].sum()
        settlement_counts[f'period_{h}'] = {k: int(v) for k, v in counts.items() if v > 0}
        benchmark = benchmark.loc[schedule].rename('benchmark')
        benchmark.to_csv(folder/'benchmark_period_returns.csv')
        excess = returns.copy()
        for key in returns:
            if key.startswith('long_'):
                excess[key] = returns[key] - benchmark
            elif key.startswith('short_'):
                excess[key] = returns[key] + benchmark
        returns.to_csv(folder/'rebalance_period_returns.csv')
        excess.to_csv(folder/'period_excess_returns.csv')
        excess.cumsum().to_csv(folder/'cumulative_arithmetic_excess.csv')
        # 收益明细按入场日索引；净值和月度统计只在出场时确认收益。
        realized = returns.loc[usable].set_axis(pd.DatetimeIndex(exit_dates[usable], name='exit_date'))
        realized_turnover = turnover.loc[usable].set_axis(realized.index)
        realized_excess = excess.loc[usable].set_axis(realized.index)
        navs = (1 + realized).cumprod()
        navs.to_csv(folder/'net_values.csv')
        monthly_returns = (1 + realized).resample('ME').prod(min_count=1) - 1
        monthly_returns.to_csv(folder/'monthly_returns.csv')
        slices = {'all': realized, **{str(y): part for y, part in realized.groupby(realized.index.year)},
                  'research': realized.loc[:config.research_end],
                  'validation': realized.loc[(realized.index > config.research_end) & (realized.index <= config.validation_end)],
                  'test': realized.loc[realized.index > config.validation_end]}
        for period, part in slices.items():
            for key in returns:
                active = realized_excess.loc[part.index, key]
                metric_rows.append({'horizon': h, 'strategy': key, 'period': period,
                                    **period_statistics(part[key], h, config),
                                    'turnovers': realized_turnover.loc[part.index, key].where(part[key].notna()).mean(),
                                    'annual_excess_return': active.mean() * config.annualization / h,
                                    'information_ratio': annual_information_ratio(active, config.annualization / h)})
        report_data.append((h, ic_frame, navs))
    summary, metrics = pd.DataFrame(summaries), pd.DataFrame(metric_rows)
    metrics.insert(metrics.columns.get_loc('sharpe_rf0') + 1, 'information_ratio', metrics.pop('information_ratio'))
    summary.to_csv(out/'ic_summary.csv', index=False)
    metrics.to_csv(out/'portfolio_summary.csv', index=False)
    metadata = {'factor': name, 'config': config.to_dict(), 'quality': quality, 'data_manifest': panel.manifest,
                'return_method': 'suspension_open_to_open_gross_v2',
                'assumed_settlement_counts': settlement_counts,
                'raw_factor_sha256': hashlib.sha256(pd.util.hash_pandas_object(raw).values.tobytes()).hexdigest(),
                'group_order': 'low_to_high',
                'notes': ['turnovers 为有效持有期入场时的实际成交平均双边换手率，包含首次建仓。',
                          '年化超额为有效持有期算术超额的均值乘以年交易日数/持仓周期。',
                          'G1=最低值，最后一组为最高值；分组仅依据信号，未按未来收益反转方向。',
                          '分层组合用于单因子诊断，不保证组合行业净敞口为零。',
                          '目标组内等权、零费用；停牌禁止买卖、已有仓位保留，买不到留现金，只在调仓日重试。复权经济单位估值，各阶段独立起算。',
                          '停牌沿用已知复权估值，复牌跳空计入收益；未知缺价不视为停牌。月度按出场日归属，回撤按持有期末观测。',
                          stale_policy_note(config.stale_price_policy, config.max_stale_days),
                          'group_ic衡量分层单调性；within_rank_ic_G*衡量各组内部排序，至少3对有效观测。']}
    (out/'experiment.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    if write_report:
        create_report(out, name, report_data, summary, metrics, metadata)
    return summary, metrics


def create_report(out, name, report_data, summary, metrics, metadata):
    metrics = metrics.loc[~metrics['strategy'].str.startswith('short_G')].copy()
    if 'turnovers' not in metrics:
        metrics['turnovers'] = np.nan
    import html
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    # Windows中文字体；字体不存在时仍可用英文图表标题阅读。
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    images = []
    with PdfPages(out/'report.pdf') as pdf:
        fig = plt.figure(figsize=(11.7, 8.3))
        warnings = metadata['notes'] + metadata['quality']['warnings']
        fig.text(.06, .92, f'单因子测试：{name}', fontsize=20)
        config = metadata['config']
        fig.text(.06, .84, f"区间 {config['start']} — {config['end']}\n数据来源：{metadata['data_manifest'].get('source', '合成演示')}\nPIT验收：{metadata['quality']['pit_verified']}", fontsize=12)
        import textwrap
        text = '\n\n'.join('\n'.join(textwrap.wrap(w, 62)) for w in warnings)
        fig.text(.06, .65, text, fontsize=10, va='top')
        pdf.savefig(fig); plt.close(fig)
        for h, ic, nav in report_data:
            fig, ax = plt.subplots(2, 2, figsize=(12, 8))
            ic[['ic', 'rank_ic']].plot(ax=ax[0, 0], alpha=.6, title=f'每{h}交易日 IC / RankIC')
            ic[['ic', 'rank_ic']].cumsum().plot(ax=ax[0, 1], title='累计IC（求和）')
            ic.groupby(ic.index.year)[['ic', 'rank_ic']].mean().plot.bar(ax=ax[1, 0], title='年度平均IC')
            monthly = ic.rank_ic.groupby([ic.index.year, ic.index.month]).mean().unstack().reindex(columns=range(1, 13))
            im = ax[1, 1].imshow(monthly, aspect='auto', cmap='RdBu_r', vmin=-0.20, vmax=0.20)
            ax[1, 1].set_xticks(range(12), range(1,13)); ax[1, 1].set_yticks(range(len(monthly)), monthly.index)
            ax[1, 1].set_title('月度平均RankIC'); fig.colorbar(im, ax=ax[1, 1], extend='both')
            fig.tight_layout(); image = f'ic_{h}.png'; fig.savefig(out/image, dpi=110); images.append(image)
            pdf.savefig(fig); plt.close(fig)
            if nav.empty:
                continue  # 样本不足一个完整持有期，只有 IC 覆盖记录。
            fig, ax = plt.subplots(2, 2, figsize=(12, 8))
            for axis, prefix, title in [(ax[0, 0], 'long_', '分层多头净值'), (ax[0, 1], 'short_', '分层空头净值'), (ax[1, 0], 'LS_', '多空组合净值')]:
                nav.filter(like=prefix).plot(ax=axis, title=f'{title} / {h}日调仓')
            (nav.ffill().iloc[-1]-1).plot.bar(ax=ax[1, 1], title='全期累计收益')
            fig.tight_layout(); image=f'nav_{h}.png'; fig.savefig(out/image, dpi=110); images.append(image)
            pdf.savefig(fig); plt.close(fig)
            selected = [name for name in (f"long_G{config['quantiles']}", 'LS_outer', 'LS_inner') if name in nav]
            if selected:
                from matplotlib.ticker import PercentFormatter
                values = nav[selected]
                drawdown = values / values.cummax().clip(lower=1.0) - 1
                fig, ax = plt.subplots(figsize=(12, 5))
                for strategy, series in drawdown.items():
                    line, = ax.plot(series.index, series, linewidth=1, label=strategy)
                    ax.fill_between(series.index, series, 0, color=line.get_color(), alpha=.18)
                ax.set(title=f'{h}日持仓周期：历史回撤', ylabel='回撤', ylim=(None, 0))
                ax.yaxis.set_major_formatter(PercentFormatter(1))
                ax.grid(axis='y', alpha=.25)
                ax.legend()
                fig.tight_layout()
                image = f'drawdown_{h}.png'
                fig.savefig(out/image, dpi=120)
                images.append(image)
                pdf.savefig(fig)
                plt.close(fig)
            # 将完整统计表写进PDF，数值CSV保留全部精度。
            tables = [chinese_table(summary[(summary.horizon == h) & (summary.period == 'all')].set_index('metric')[['n','mean','ir','skew','excess_kurtosis','t_iid','p_iid','t_hac','p_hac']]),
                      chinese_table(metrics[(metrics.horizon == h) & (metrics.period == 'all')].set_index('strategy')[['annual_return','annual_excess_return','volatility','sharpe_rf0','information_ratio','turnovers','max_drawdown','period_win_rate','pnl']])]
            fig, axes = plt.subplots(2, 1, figsize=(12, 8))
            for axis, table in zip(axes, tables):
                axis.axis('off'); axis.set_title(f'{h}日周期统计（胜率为持有期毛收益>0占比）')
                artist = axis.table(cellText=table.round(4).astype(str).values, rowLabels=table.index,
                                    colLabels=table.columns, bbox=[0, 0, 1, 0.94])
                artist.auto_set_font_size(False); artist.set_fontsize(8)
            fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
            fig, axes = plt.subplots(2, 1, figsize=(12, 8))
            monthly = pd.read_csv(out/f'period_{h}'/'monthly_returns.csv', index_col=0, parse_dates=True)
            series = monthly['LS_outer']
            grid = series.groupby([series.index.year, series.index.month]).first().unstack().reindex(columns=range(1,13))
            bound = max(.001, grid.abs().max().max())
            im = axes[0].imshow(grid, aspect='auto', cmap='RdBu_r', vmin=-bound, vmax=bound)
            axes[0].set_xticks(range(12), range(1,13)); axes[0].set_yticks(range(len(grid)), grid.index)
            axes[0].set_title(f'{h}日调仓：外层多空月度收益'); fig.colorbar(im, ax=axes[0])
            period_returns = pd.read_csv(out/f'period_{h}'/'rebalance_period_returns.csv', index_col=0, parse_dates=True)
            period_returns[['LS_outer']].plot(ax=axes[1], title='调仓区间停牌约束毛收益（末尾不完整区间不计）')
            fig.tight_layout(); image=f'returns_{h}.png'; fig.savefig(out/image, dpi=110); images.append(image)
            pdf.savefig(fig); plt.close(fig)
    warning_text = '<br>'.join(html.escape(x) for x in metadata['quality']['warnings']+metadata['notes'])
    page = f'<html lang="zh-CN"><meta charset="utf-8"><style>body{{max-width:1200px;margin:30px auto;font:15px system-ui}}img{{width:100%}}td,th{{padding:6px;border:1px solid #ccc}}table{{border-collapse:collapse;font-size:11px}}</style><h1>单因子：{html.escape(name)}</h1><p>{warning_text}</p><a href="report.pdf">下载PDF报告</a>'
    page += chinese_table(summary[summary.period == 'all']).to_html(index=False) + chinese_table(metrics[metrics.period == 'all']).to_html(index=False)
    page += ''.join(f'<img src="{image}">' for image in images) + '</html>'
    (out/'report.html').write_text(page, encoding='utf-8')
