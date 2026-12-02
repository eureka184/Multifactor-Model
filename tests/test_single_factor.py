from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from factorlab.config import Config
from tests.sample import make_demo
from factorlab.factors import reversal5
from factorlab.signals import winsorize
from factorlab.single_factor import quantile_groups, ic_statistics, run_single_factor


def test_factor_formulas_and_future_independence():
    panel, _ = make_demo('2018-01-01', '2019-02-01', 12)
    score = reversal5(panel)
    close = panel.matrix("adj_close", score.index, score.columns)
    assert score.iloc[:5].isna().all().all()
    assert score.iloc[5, 0] == pytest.approx(1 - close.iloc[5, 0] / close.iloc[0, 0])
    cutoff = pd.Timestamp('2019-01-10')
    panel.bars.loc[panel.bars.date >= cutoff, 'adj_close'] *= 2
    pd.testing.assert_frame_equal(score.loc[:'2019-01-09'], reversal5(panel).loc[:'2019-01-09'])


def test_winsor_and_quantile_ties():
    values = pd.DataFrame([[1.,2.,3.,4.,100.]])
    clipped = winsorize(values, 'mad', 3)
    assert clipped.iloc[0,-1] == pytest.approx(3+3*1.4826)
    groups = quantile_groups(values, 5)
    assert groups.iloc[0,-1] == 5
    assert groups.iloc[0,0] == 1
    assert quantile_groups(pd.DataFrame([[1.,1.,1.,1.,1.]]), 5).isna().all().all()


def test_ic_statistics_constant_and_known_mean():
    assert np.isnan(ic_statistics([.1,.1,.1])['t_iid'])
    result = ic_statistics([-.1,0,.1,.2])
    assert result['mean'] == pytest.approx(.05)
    assert 0 <= result['p_hac'] <= 1


def test_single_end_to_end(tmp_path):
    panel, _ = make_demo('2018-12-01', '2019-02-01', 30)
    conf = replace(Config.load('configs/research.yaml'), min_group_size=2, horizons=[5])
    summary, metrics = run_single_factor(panel, reversal5(panel), conf, tmp_path/'run', 'reversal5')
    assert {'ic', 'rank_ic', 'group_ic', *(f'within_rank_ic_G{g}' for g in range(1,6))} == set(summary.metric)
    assert {'LS_outer','LS_inner','long_G1','short_G5'}.issubset(metrics.strategy)
    assert (tmp_path/'run'/'report.pdf').stat().st_size > 10000
    assert (tmp_path/'run'/'period_5'/'net_values.csv').exists()
    html_report = (tmp_path/'run'/'report.html').read_text(encoding='utf-8')
    for header in ('样本期数', '年化收益', '年化超额', '夏普比率', '最大回撤'):
        assert header in html_report


def test_open_to_open_group_math_and_missing_quotes(tmp_path):
    panel, raw = make_demo('2018-12-20', '2019-01-15', 12)
    raw.loc[:, :] = np.tile(np.arange(12), (len(raw), 1))
    panel.bars['eligible'] = True
    first = pd.Timestamp('2019-01-01')
    second = pd.Timestamp('2019-01-02')
    panel.bars['adj_open'] = 100.
    on_exit = panel.bars.date.eq(second)
    panel.bars.loc[on_exit, 'adj_open'] = 100 + panel.bars.loc[on_exit, 'symbol'].str[-4:].astype(int)
    panel.bars.loc[on_exit & panel.bars.symbol.eq('DEMO0000'), 'adj_open'] = np.nan
    # 固定成分，便于手算最高四只股票的收益。
    panel.membership = pd.DataFrame({'symbol': raw.columns, 'valid_from': raw.index.min(),
                                     'available_from': raw.index.min(), 'valid_to': pd.NaT})
    conf = replace(Config(), start=str(first.date()), warmup_start='2018-12-20', horizons=[1],
                   quantiles=3, neutralization='none', normalization="none")
    summary, perf = run_single_factor(panel, raw, conf, tmp_path/'run', write_report=False)
    detail = pd.read_csv(tmp_path/'run/period_1/group_diagnostics.csv')
    top = detail.query("date == '2019-01-01' and group == 3").iloc[0]
    assert top.gross_return == pytest.approx(.095)
    assert top.rank_ic == pytest.approx(1.)
    bottom = detail.query("date == '2019-01-01' and group == 1").iloc[0]
    assert bottom.n_assigned == 4 and bottom.n_valid == 3 and np.isnan(bottom.gross_return)
    assert perf.cost_total.eq(0).all()
    assert 'within_rank_ic_G1' in summary.metric.values
