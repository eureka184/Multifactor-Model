import pandas as pd
import pytest

from factorlab.factors import composite_momentum, path_adjusted_reversal, rebound_adjusted_low_volatility
from tests.sample import make_demo


@pytest.mark.parametrize("builder", [path_adjusted_reversal, composite_momentum, rebound_adjusted_low_volatility])
def test_scores_observe_history_and_stock_pool(builder):
    panel, signal = make_demo("2018-01-01", "2019-03-01", 36)
    stock = signal.columns[0]
    panel.bars.loc[panel.bars.symbol.eq(stock), "isST"] = "1"
    score = builder(panel)
    assert score[stock].isna().all()
    assert score.iloc[-2].notna().sum() >= 20
    panel.bars.loc[panel.bars.date.eq(signal.index[-1]), "adj_close"] *= 1.25
    pd.testing.assert_frame_equal(builder(panel).iloc[:-1], score.iloc[:-1])


def test_low_vol_cross_section_excludes_st_from_risk_regression():
    panel, signal = make_demo("2018-01-01", "2019-03-01", 36)
    stock = signal.columns[0]
    excluded = panel.bars.symbol.eq(stock)
    panel.bars.loc[excluded, "isST"] = "1"
    before = rebound_adjusted_low_volatility(panel)
    panel.bars.loc[excluded, "adj_close"] *= 1 + panel.bars.loc[excluded, "date"].dt.day / 10
    pd.testing.assert_frame_equal(rebound_adjusted_low_volatility(panel), before)
