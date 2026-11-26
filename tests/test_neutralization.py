from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from factorlab.config import Config
from factorlab.daily_comparison import prepare_daily_inputs
from factorlab.signals import neutralization_inputs, prepare_signals
from factorlab.single_factor import run_single_factor
from tests.sample import make_demo


def setup_inputs():
    panel, raw = make_demo("2019-01-01", "2019-02-28", 36)
    config = replace(Config(), strict_pit=False, neutralization="industry_market_cap",
                     min_group_size=3, horizons=[1])
    return panel, raw, config


def test_joint_regression_matches_dummy_ols_and_delay():
    panel, raw, config = setup_inputs()
    groups, size = neutralization_inputs(panel, raw.index, raw.columns, config)
    eligible = raw.notna()
    stages, _ = prepare_signals(raw, eligible, eligible, groups, config, size=size)
    day = raw.index[3]
    design = pd.get_dummies(groups.loc[day], dtype=float)
    design["size"] = size.loc[day]
    matrix = design.to_numpy()
    y = raw.loc[day].to_numpy()
    expected = y - matrix @ np.linalg.lstsq(matrix, y, rcond=None)[0]
    np.testing.assert_allclose(stages["demeaned"].loc[day], expected, atol=1e-12)
    np.testing.assert_allclose(matrix.T @ stages["demeaned"].loc[day], 0, atol=1e-10)
    pd.testing.assert_frame_equal(stages["delayed"], stages["demeaned"].shift(1))
    assert stages["demeaned"].iloc[0].isna().all()


def test_missing_and_unavailable_size_and_small_industry():
    panel, raw, config = setup_inputs()
    day = raw.index[3]
    yesterday = raw.index[2]
    symbols = raw.columns[:4]
    panel.bars.loc[panel.bars.date.eq(yesterday) & panel.bars.symbol.eq(symbols[0]), "total_market_cap"] = 0
    panel.bars.loc[panel.bars.date.eq(yesterday) & panel.bars.symbol.eq(symbols[1]), "total_market_cap"] = np.inf
    panel.bars.loc[panel.bars.date.eq(yesterday) & panel.bars.symbol.eq(symbols[2]), "total_market_cap_available_from"] = raw.index[4]
    groups, size = neutralization_inputs(panel, raw.index, raw.columns, config)
    assert size.loc[day, symbols[:3]].isna().all()
    groups.loc[day, symbols[3]] = "singleton"
    stages, _ = prepare_signals(raw, raw.notna(), raw.notna(), groups, config, size=size)
    assert stages["demeaned"].loc[day, symbols].isna().all()
    before = stages["demeaned"].loc[:day].copy()
    panel.bars.loc[panel.bars.date.ge(day), "total_market_cap"] *= 10
    groups, size = neutralization_inputs(panel, raw.index, raw.columns, config)
    groups.loc[day, symbols[3]] = "singleton"
    after, _ = prepare_signals(raw, raw.notna(), raw.notna(), groups, config, size=size)
    pd.testing.assert_frame_equal(before, after["demeaned"].loc[:day])


def test_normal_single_and_family_entries(tmp_path):
    panel, raw, config = setup_inputs()
    panel.validate(config)
    groups, size = neutralization_inputs(panel, raw.index, raw.columns, config)
    expected, _ = prepare_signals(raw, raw.notna(), raw.notna(), groups, config, size=size)
    _, factors = prepare_daily_inputs(panel, [("demo", raw)], config)
    _, actual = next(factors)
    pd.testing.assert_frame_equal(actual, expected["delayed"], check_freq=False)
    run_single_factor(panel, raw, config, tmp_path / "report", write_report=False)
    saved = pd.read_parquet(tmp_path / "report/factor_demeaned.parquet")
    pd.testing.assert_frame_equal(saved, expected["demeaned"], check_freq=False)
    panel.bars = panel.bars.drop(columns="total_market_cap_available_from")
    with pytest.raises(ValueError, match="可用日期"):
        panel.validate(config)
