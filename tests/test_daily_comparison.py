from dataclasses import replace
import numpy as np
import pandas as pd
import pytest

from factorlab.config import Config
from factorlab.daily_comparison import _portfolio, daily_factor_tables
from tests.sample import make_demo
from factorlab.single_factor import run_single_factor


def test_turnover_uses_drift_and_counts_both_sides():
    weights = pd.DataFrame([[.5, -.5], [-.5, .5]])
    forward = pd.DataFrame([[.2, 0], [0., .1]])
    ret, turnover = _portfolio(weights, forward, forward)
    assert ret.tolist() == pytest.approx([.1, .05])
    assert turnover.tolist() == pytest.approx([1., abs(-.5-.6/1.1) + abs(.5+.5/1.1)])


def test_daily_tables_match_single_factor_on_same_input(tmp_path):
    panel, raw = make_demo("2018-12-01", "2019-02-28", 24)
    config = replace(Config.load("configs/research.yaml"), horizons=[1],
                     min_group_size=2)
    tables = daily_factor_tables(panel, [("demo", raw)], config)
    ic, metrics = run_single_factor(panel, raw, config, tmp_path/"single", write_report=False)
    row = tables["factor_summary"].loc["demo"]
    assert len(row) == 24
    for kind in ["ic", "rank_ic"]:
        ref = ic.query("metric == @kind and period == 'all'").iloc[0]
        for col, stat in [("mean", "mean"), ("ir", "ir"), ("t", "t_hac"), ("p", "p_hac")]:
            assert row[f"{kind}_{col}"] == pytest.approx(ref[stat])
    for name, key in [("ls_outer", "LS_outer"), ("ls_inner", "LS_inner"),
                      ("longG5", "long_G5"), ("longG4", "long_G4")]:
        ref = metrics.query("strategy == @key and period == 'all'").iloc[0]
        for col, stat in [("return","total_return"), ("max_drawdown","max_drawdown"),
                          ("sharpe","sharpe_rf0")]:
            assert row[f"{name}_{col}"] == pytest.approx(ref[stat])
    nav = pd.read_csv(tmp_path/"single/period_1/net_values.csv", index_col=0, parse_dates=True)
    for name, key in [("ls_outer", "LS_outer"), ("longG5", "long_G5")]:
        curve = tables[f"{name}_cumulative_return"]["demo"]
        np.testing.assert_allclose(curve.loc[nav.index], nav[key]-1, atol=1e-12)


def test_daily_tables_support_ten_quantiles_matching_single_factor(tmp_path):
    panel, raw = make_demo("2018-12-01", "2019-02-28", 30)
    config = replace(Config.load("configs/research.yaml"), horizons=[1], quantiles=10, min_group_size=2)
    tables = daily_factor_tables(panel, [("demo", raw)], config)
    assert "longG10_cumulative_return" in tables
    _, metrics = run_single_factor(panel, raw, config, tmp_path / "single10", write_report=False)
    row = tables["factor_summary"].loc["demo"]
    for name, key in [("ls_outer", "LS_outer"), ("ls_inner", "LS_inner"),
                      ("longG10", "long_G10"), ("longG9", "long_G9")]:
        ref = metrics.query("strategy == @key and period == 'all'").iloc[0]
        assert row[f"{name}_return"] == pytest.approx(ref["total_return"])
    nav = pd.read_csv(tmp_path / "single10/period_1/net_values.csv", index_col=0, parse_dates=True)
    np.testing.assert_allclose(tables["longG10_cumulative_return"]["demo"].loc[nav.index], nav["long_G10"] - 1, atol=1e-12)
