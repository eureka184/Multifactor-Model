from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from factorlab.config import Config
from factorlab.daily_comparison import aligned_daily_tables, daily_factor_tables, eligible_pool_benchmark
from factorlab.execution import execution_inputs, holding_returns, trading_mask
from factorlab.factors import reversal5
from factorlab.family import load_selected_factors, run_family_test
from factorlab.single_factor import run_single_factor
from tests.sample import make_demo


def case(prices, suspended, targets, horizon=1, stale_price_policy="error"):
    dates = pd.bdate_range("2020-01-01", periods=len(prices))
    op = pd.DataFrame(prices, index=dates, dtype=float)
    halt = pd.DataFrame(suspended, index=dates, dtype=bool)
    execution = dict(adj_open=op, adj_close=op, can_buy=~halt, can_sell=~halt, suspended=halt)
    weights = pd.DataFrame(targets, index=dates, dtype=float)
    conf = replace(Config(), max_stale_days=1, stale_price_policy=stale_price_policy)
    return holding_returns(weights, execution, conf, horizon), execution, weights, conf


@pytest.mark.parametrize("sign", [1, -1])
def test_frozen_position_survives_long_halt_and_resumption_gap(sign):
    (ret, turnover, audit), _, _, _ = case(
        [[10], [10], [np.nan], [8], [8]],
        [[False], [True], [True], [False], [False]],
        [[sign], [0], [0], [0], [0]],
    )
    assert ret.iloc[:4].tolist() == pytest.approx([0, 0, -.2 * sign, 0])
    assert turnover.iloc[1:3].eq(0).all()
    assert audit.suspended_positions.iloc[1:3].eq(1).all()
    assert audit.blocked_orders.iloc[1:3].eq(1).all()


def test_blocked_sale_cannot_finance_new_purchase():
    (ret, _, audit), _, _, _ = case(
        [[10, 10], [10, 10], [8, 20], [8, 20]],
        [[False, False], [True, False], [False, False], [False, False]],
        [[1, 0], [0, 1], [0, 1], [0, 1]],
    )
    assert audit.cash_after_trade.iloc[1] == pytest.approx(0)
    assert ret.iloc[1] == pytest.approx(-.2)  # 没有买入B，不能赚取其100%涨幅。
    assert audit.turnover_two_way.iloc[1] == 0


def test_blocked_new_buy_remains_cash_and_waits_for_schedule():
    (ret, _, audit), _, _, _ = case(
        [[10], [10], [20], [30], [40]],
        [[True], [False], [False], [False], [False]],
        [[1], [1], [1], [1], [1]],
        horizon=2,
    )
    assert ret.iloc[0] == pytest.approx(0)
    assert ret.iloc[2] == pytest.approx(1)
    assert audit.turnover_two_way.iloc[1] == 0


def test_unknown_missing_data_is_not_treated_as_suspension():
    with pytest.raises(ValueError, match="未知缺价"):
        case([[10], [np.nan], [np.nan], [8]], [[False]] * 4, [[1]] * 4)


@pytest.mark.parametrize("sign", [1, -1])
def test_settle_last_clears_stale_position_and_frees_cash_without_jump(sign):
    # A 在第 1、2 日未知缺价（超过 max_stale_days=1），第 2 日按末次估值 10 结算并转投 B。
    (ret, turnover, audit), _, _, _ = case(
        [[10, 10], [np.nan, 10], [np.nan, 10], [np.nan, 20]],
        [[False, False]] * 4,
        [[sign, 0], [0, 0], [0, 1], [0, 1]],
        stale_price_policy="settle_last",
    )
    assert audit.assumed_settlement_count.tolist() == [0, 0, 1, 0]
    assert audit.settled_symbols.iloc[2] == "0"
    assert audit.assumed_settlement_cash_flow.iloc[2] == pytest.approx(sign * 1_000_000)
    assert audit.nav_open.iloc[:3].tolist() == pytest.approx([1_000_000] * 3)
    assert audit.cash_after_trade.iloc[2] == pytest.approx(0.0)
    # 结算后资金可买入 B，第 2->3 日享受 B 的 100% 涨幅；结算本身不计入换手（只有买入 B 的 1.0）。
    assert turnover.iloc[2] == pytest.approx(1.0)
    assert ret.iloc[:3].tolist() == pytest.approx([0.0, 0.0, 1.0])


def test_explicit_suspension_never_triggers_settle_last():
    (ret, _, audit), _, _, _ = case(
        [[10], [np.nan], [np.nan], [8], [8]],
        [[False], [True], [True], [False], [False]],
        [[1], [0], [0], [0], [0]],
        stale_price_policy="settle_last",
    )
    assert audit.assumed_settlement_count.sum() == 0
    assert ret.iloc[2] == pytest.approx(-.2)


def test_invalid_stale_price_policy_rejected():
    with pytest.raises(ValueError, match="stale_price_policy"):
        replace(Config(), stale_price_policy="ignore")


def test_future_changes_do_not_alter_past_account():
    (r1, _, a1), ex, weights, conf = case(
        [[10], [10], [10], [8], [8]],
        [[False], [True], [True], [False], [False]],
        [[1]] * 5,
    )
    ex["adj_open"].iloc[3:] *= 2
    ex["adj_close"].iloc[3:] *= 2
    r2, _, a2 = holding_returns(weights, ex, conf)
    pd.testing.assert_frame_equal(a1.iloc[:3], a2.iloc[:3])
    pd.testing.assert_series_equal(r1.iloc[:2], r2.iloc[:2])


def test_tradestatus_blocks_trades_without_explicit_masks_and_masks_reversal5():
    panel, _ = make_demo("2020-01-01", "2020-01-15", 2)
    dates = pd.DatetimeIndex(panel.manifest["calendar"])
    symbols = sorted(panel.bars.symbol.unique())
    halted_day = dates[6]
    mask = panel.bars.symbol.eq(symbols[0]) & panel.bars.date.eq(halted_day)
    panel.bars.loc[mask, "tradestatus"] = "0"
    ex = execution_inputs(panel, dates, symbols)
    assert not ex["can_buy"].loc[halted_day, symbols[0]]
    assert not ex["can_sell"].loc[halted_day, symbols[0]]
    assert ex["suspended"].loc[halted_day, symbols[0]]
    assert not trading_mask(panel, dates, symbols).loc[halted_day, symbols[0]]
    score = reversal5(panel)
    assert pd.isna(score.loc[halted_day, symbols[0]])


def test_single_and_family_daily_use_same_suspended_holdings_and_benchmark(tmp_path):
    panel, raw = make_demo("2018-12-20", "2019-01-10", 10)
    raw.iloc[:, :] = np.arange(10)
    panel.bars["tradestatus"] = "1"
    panel.bars[["adj_open", "adj_close"]] = 10.
    halt = panel.bars.symbol.eq("DEMO0009") & panel.bars.date.between("2019-01-02", "2019-01-03")
    panel.bars.loc[halt, "tradestatus"] = "0"
    panel.bars.loc[halt, ["adj_open", "adj_close"]] = np.nan
    panel.bars.loc[panel.bars.symbol.eq("DEMO0009") & panel.bars.date.ge("2019-01-04"),
                   ["adj_open", "adj_close"]] = 8.
    conf = replace(Config(), start="2019-01-01", warmup_start="2018-12-20",
                   horizons=[1], neutralization="none", max_stale_days=1)
    _, perf = run_single_factor(panel, raw, conf, tmp_path / "single", write_report=False)
    tables = daily_factor_tables(panel, [("factor", raw)], conf)
    audit = pd.read_csv(tmp_path / "single/period_1/execution_daily.csv")
    assert audit.query("strategy == 'long_G5'").suspended_positions.max() == 1
    assert not (tmp_path / "single/period_1/theoretical_period_returns.csv").exists()
    meta = json.loads((tmp_path / "single/experiment.json").read_text(encoding="utf-8"))
    assert meta["return_method"] == "suspension_open_to_open_gross_v2"
    ret = pd.read_csv(tmp_path / "single/period_1/rebalance_period_returns.csv", index_col=0)
    assert ret.loc["2019-01-03", "long_G5"] == pytest.approx(-.1)
    single = perf.query("strategy == 'long_G5' and period == 'all'").total_return.iloc[0]
    assert tables["factor_summary"].loc["factor", "longG5_return"] == pytest.approx(single)

    # 基准与单因子检验基准口径一致
    dates = pd.DatetimeIndex(panel.manifest["calendar"], name="date")
    trading_dates = dates[(dates >= conf.start) & (dates <= conf.end)]
    opens = panel.matrix("adj_open", trading_dates, raw.columns).where(trading_mask(panel, trading_dates, raw.columns))
    bench = eligible_pool_benchmark(panel, opens, conf)
    saved_bench = pd.read_csv(tmp_path / "single/period_1/benchmark_period_returns.csv",
                              index_col=0, parse_dates=True)["benchmark"]
    pd.testing.assert_series_equal(bench.rename("benchmark"), saved_bench, check_names=False, check_freq=False)


def test_family_v1_rejected_when_execution_requested(tmp_path, monkeypatch):
    panel, raw = make_demo("2018-12-01", "2019-01-20", 12)
    conf = replace(Config.load("configs/research.yaml"), start="2019-01-01",
                   research_end="2019-01-10", validation_end="2019-01-10",
                   end="2019-01-20", horizons=[1], min_group_size=2)

    def csv_export(tables, path):
        path.mkdir()
        for name, table in tables.items():
            table.to_csv(path / f"{name}.csv")

    monkeypatch.setattr("factorlab.family.export_daily_tables", csv_export)
    run_family_test(panel, [("a", raw)], conf, tmp_path / "f1")
    run_family_test(panel, [("b", -raw)], conf, tmp_path / "f2")
    manifest = tmp_path / "f1/family.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["version"] == 2
    data["version"] = 1
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="旧家族批次"):
        load_selected_factors({"a": tmp_path / "f1", "b": tmp_path / "f2"}, include_execution=True)
    opens, signals, _, saved_config = load_selected_factors({"a": tmp_path / "f1", "b": tmp_path / "f2"})
    with pytest.raises(ValueError, match="execution"):
        aligned_daily_tables(opens, signals.items(), saved_config)
