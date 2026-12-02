from dataclasses import replace
from unittest.mock import patch

import pandas as pd
import pytest

from factorlab.composite import compose_factors
from factorlab.config import Config
from factorlab.daily_comparison import aligned_daily_tables
from tests.sample import make_demo
from factorlab.family import load_selected_factors, run_family_test
from factorlab.reports import chinese_table, export_daily_tables


def test_research_workbook_keeps_factor_names(tmp_path):
    pytest.importorskip("openpyxl")
    frame = pd.DataFrame({"ic_mean": [.1, -.1]},
                         index=pd.Index(["momentum_5", "turnover_mean_10"], name="factor"))
    folder = export_daily_tables({"research_summary": frame}, tmp_path/"reports")
    pd.testing.assert_frame_equal(pd.read_excel(folder/"research_summary.xlsx", index_col=0),
                                  chinese_table(frame))


def test_chinese_table_translates_daily_and_dynamic_columns():
    idx = pd.MultiIndex.from_tuples([("f1", "f2")], names=["factor_a", "factor_b"])
    frame = pd.DataFrame(
        [[0.05, -0.10, 0.12, 1.5]],
        index=idx,
        columns=["ic_mean", "ls_outer_max_drawdown", "longG10_annual_excess_return", "custom_metric"],
    )
    frame.columns.name = "metric"
    translated = chinese_table(frame)
    assert list(translated.columns) == ["IC均值", "外层多空最大回撤", "G10多头年化超额", "custom_metric"]
    assert translated.columns.name == "指标"
    assert translated.index.names == ["因子A", "因子B"]
    assert list(frame.columns) == ["ic_mean", "ls_outer_max_drawdown", "longG10_annual_excess_return", "custom_metric"]


def test_summary_column_scales_follow_metric_direction(tmp_path):
    import openpyxl as excel
    frame = pd.DataFrame({"ic_mean": [0.2, None, 0.1], "ic_p": [.1, .05, .01],
                          "ls_outer_turnover": [.1, .2, .3], "ls_outer_max_drawdown": [-.3, -.1, -.05]},
                         index=pd.Index(["f1", "f2", "f3"], name="factor"))
    folder = export_daily_tables({name: frame for name in ("research_summary", "factor_summary",
                                                           "cumulative_ic")}, tmp_path/"reports")
    for name in ("research_summary", "factor_summary", "cumulative_ic"):
        book = excel.load_workbook(folder/f"{name}.xlsx")
        sheet = book.active
        rules = {str(entry.sqref): sheet.conditional_formatting[entry]
                 for entry in sheet.conditional_formatting}
        if name == "cumulative_ic":
            assert not rules
        else:
            assert set(rules) == {f"{c}2:{c}4" for c in "BCDE"}
            for col in "BCDE":
                rule, = rules[f"{col}2:{col}4"]
                scale = rule.colorScale
                assert [x.type for x in scale.cfvo] == ["min", "percentile", "max"]
                assert scale.cfvo[1].val == 50
                colors = [c.rgb[-6:] for c in scale.color]
                standard = ["63BE7B", "FFEB84", "F8696B"]
                assert colors == (standard[::-1] if col in "CD" else standard)
        book.close()


def test_cross_family_selection_reuses_ic_and_defers_beta(tmp_path, monkeypatch):
    panel, raw = make_demo("2018-12-01", "2019-02-28", 24)
    config = replace(Config.load("configs/research.yaml"), horizons=[1],
                     research_end="2019-01-25", min_group_size=2)

    def csv_export(tables, path):
        path.mkdir()
        for name, table in tables.items():
            table.to_csv(path / f"{name}.csv")

    monkeypatch.setattr("factorlab.family.export_daily_tables", csv_export)
    with patch("factorlab.composite._daily_statistics", side_effect=AssertionError), \
         patch("factorlab.composite._daily_joint_betas", side_effect=AssertionError):
        run_family_test(panel, [("a", raw), ("unused", -raw)], config, tmp_path/"first")
        run_family_test(panel, [("b", raw.shift(1))], config, tmp_path/"second")
    selection = {"a": tmp_path/"first", "b": tmp_path/"second"}
    opens, signals, daily, saved_config, execution = load_selected_factors(selection, include_execution=True)
    assert saved_config == config
    assert list(signals) == list(daily) == list(selection)
    assert all(list(frame) == ["n", "ic", "rank_ic"] for frame in daily.values())
    research = aligned_daily_tables(opens, signals.items(), config, end=config.research_end, execution=execution)
    result = pd.read_csv(tmp_path/"first/research_summary.csv", index_col=0)
    pd.testing.assert_series_equal(result.loc["a"], research["factor_summary"].loc["a"])
    kwargs = dict(min_periods=3, min_stocks=5)
    expected = compose_factors(opens, signals.items(), config, **kwargs)
    with patch("factorlab.composite.daily_correlations", side_effect=AssertionError):
        cached = compose_factors(opens, signals.items(), config, cached_ic=daily, **kwargs)
    for left, right in zip(expected, cached):
        assert left.keys() == right.keys()
        for key, frame in left.items():
            pd.testing.assert_frame_equal(frame, right[key])
    run_family_test(panel, [("c", raw)], replace(config, delay=2), tmp_path/"other")
    with pytest.raises(ValueError, match="不一致"):
        load_selected_factors({"a": tmp_path/"first", "c": tmp_path/"other"})
