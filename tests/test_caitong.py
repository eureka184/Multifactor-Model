import pandas as pd
import pytest

from factorlab.factors import (
    composite_momentum,
    composite_momentum_unmapped,
    path_adjusted_reversal,
    rebound_adjusted_low_volatility,
    unadjusted_low_volatility,
    unadjusted_reversal,
)
from tests.sample import make_demo


@pytest.mark.parametrize(
    "builder",
    [
        unadjusted_reversal,
        path_adjusted_reversal,
        composite_momentum_unmapped,
        composite_momentum,
        unadjusted_low_volatility,
        rebound_adjusted_low_volatility,
    ],
)
def test_scores_observe_history_and_stock_pool(builder):
    panel, signal = make_demo("2018-01-01", "2019-03-01", 36)
    stock = signal.columns[0]
    panel.bars.loc[panel.bars.symbol.eq(stock), "isST"] = "1"
    score = builder(panel)
    assert score[stock].isna().all()
    assert score.iloc[-2].notna().sum() >= 20
    panel.bars.loc[panel.bars.date.eq(signal.index[-1]), "adj_close"] *= 1.25
    pd.testing.assert_frame_equal(builder(panel).iloc[:-1], score.iloc[:-1])


@pytest.mark.parametrize("builder", [rebound_adjusted_low_volatility, unadjusted_low_volatility])
def test_low_vol_cross_section_excludes_st_from_risk_regression(builder):
    panel, signal = make_demo("2018-01-01", "2019-03-01", 36)
    stock = signal.columns[0]
    excluded = panel.bars.symbol.eq(stock)
    panel.bars.loc[excluded, "isST"] = "1"
    before = builder(panel)
    panel.bars.loc[excluded, "adj_close"] *= 1 + panel.bars.loc[excluded, "date"].dt.day / 10
    pd.testing.assert_frame_equal(builder(panel), before)


@pytest.mark.parametrize(
    "baseline,adjusted",
    [
        (unadjusted_reversal, path_adjusted_reversal),
        (composite_momentum_unmapped, composite_momentum),
        (unadjusted_low_volatility, rebound_adjusted_low_volatility),
    ],
)
def test_unadjusted_variants_differ_from_adjusted(baseline, adjusted):
    panel, _ = make_demo("2018-01-01", "2019-03-01", 36)
    base_score = baseline(panel)
    adj_score = adjusted(panel)
    overlap = base_score.notna() & adj_score.notna()
    assert overlap.sum().sum() > 0
    assert (base_score - adj_score).where(overlap).abs().max().max() > 1e-6
