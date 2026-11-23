import pandas as pd

from factorlab.data import expand_intervals
from factorlab.providers import snapshots_to_intervals


def test_holiday_snapshots_keep_latest_without_backfill():
    calendar = pd.to_datetime(["2019-09-30", "2019-10-08", "2019-10-09", "2019-10-10"])
    snapshots = {
        "2019-09-29": pd.DataFrame({"code": ["a"]}),
        "2019-09-30": pd.DataFrame({"code": ["b"]}),
        "2019-10-07": pd.DataFrame({"code": ["c"]}),
        "2019-10-08": pd.DataFrame({"code": ["d"]}),
    }
    result = snapshots_to_intervals(snapshots, calendar)
    assert result.symbol.tolist() == ["a", "c", "d"]
    assert not (result.valid_to <= result.valid_from).any()
    mask = expand_intervals(result, calendar, list("abcd"))
    assert mask.a.tolist() == [True, False, False, False]
    assert not mask.b.any()
    assert mask.c.tolist() == [False, True, False, False]
    assert mask.d.tolist() == [False, False, True, True]


def test_snapshot_after_last_session_has_empty_schema():
    result = snapshots_to_intervals(
        {"2025-12-31": pd.DataFrame({"code": ["a"], "industry_l1": ["x"]})},
        pd.to_datetime(["2025-12-31"]), ["industry_l1"],
    )
    assert result.empty
    assert list(result) == ["symbol", "valid_from", "valid_to", "available_from", "industry_l1"]
