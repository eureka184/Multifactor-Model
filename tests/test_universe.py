import numpy as np
import pandas as pd
import pytest

from factorlab.analytics import future_labels
from factorlab.config import Config
from factorlab.data import expand_intervals
from factorlab.signals import prepare_signals
from tests.sample import make_demo


def test_selection_uses_ipo_anniversary_and_blocks_st_on_entry():
    panel, signal = make_demo("2024-04-01", "2024-04-05", 3)
    dates, symbols = signal.index, signal.columns
    panel.bars.loc[panel.bars.symbol.eq(symbols[0]), "ipo_date"] = pd.Timestamp("2023-04-03")
    panel.bars.loc[panel.bars.symbol.eq(symbols[1]) & panel.bars.date.eq(dates[2]), "isST"] = "1"
    panel.bars.loc[panel.bars.symbol.eq(symbols[2]), "ipo_date"] = pd.NaT
    config = Config(neutralization="none")
    mask = panel.selection_members(dates, symbols, config)
    assert mask[symbols[0]].tolist() == [False, False, True, True, True]
    assert not mask[symbols[2]].any()
    stages, _ = prepare_signals(signal, mask, signal.notna(), None, config)
    assert pd.isna(stages["delayed"].loc[dates[2], symbols[1]])
    assert pd.isna(stages["delayed"].loc[dates[3], symbols[1]])
    assert pd.notna(stages["delayed"].loc[dates[3], symbols[0]])


def test_late_available_industry_never_backfilled():
    dates = pd.bdate_range("2020-01-01", periods=4)
    table = pd.DataFrame({"symbol": ["A"], "valid_from": [dates[0]], "valid_to": [pd.NaT],
                          "available_from": [dates[2]], "industry_l1": ["X"]})
    groups = expand_intervals(table, dates, ["A"], "industry_l1")
    assert groups.iloc[:2].isna().all().all()
    assert groups.iloc[2:, 0].tolist() == ["X", "X"]


def test_horizon_labels_purge_split_boundaries():
    dates = pd.bdate_range("2023-12-25", "2024-01-10")
    prices = pd.DataFrame({"a": np.arange(len(dates)) + 10.}, index=dates)
    labels = future_labels(prices, 5, Config())
    assert labels.loc["2023-12-25":"2023-12-29"].isna().all().all()
    assert labels.loc["2024-01-01", "a"] == pytest.approx(20 / 15 - 1)
    assert labels.tail(5).isna().all().all()


def test_default_filters_and_missing_st():
    panel, signal = make_demo("2024-01-01", "2024-01-05", 4)
    for config in (Config(), Config.load("configs/research.yaml")):
        assert config.exclude_st and config.min_listing_years == 1
        day, stock = signal.index[1], signal.columns[0]
        panel.bars.loc[panel.bars.date.eq(day) & panel.bars.symbol.eq(stock), "isST"] = None
        assert not panel.selection_members(signal.index, signal.columns, config).loc[day, stock]
