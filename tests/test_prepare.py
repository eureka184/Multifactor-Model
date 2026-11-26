import pandas as pd

from factorlab.prepare import assemble_bars


def test_market_cap_requires_matching_price_and_next_session():
    dates = pd.bdate_range("2024-02-01", periods=3)
    bars = pd.DataFrame({"symbol": "a", "date": dates, "close": 10., "pb_mrq": 2., "isST": "0"})
    caps = bars[["symbol", "date"]].assign(CLOSE_PRICE=[10., 11., 10.], TOTAL_MARKET_CAP=2e9)
    result, audit = assemble_bars(bars, caps, pd.Series({"a": "2001-01-01"}), dates)
    assert result.total_market_cap.notna().tolist() == [True, False, True]
    assert result.total_market_cap_available_from.iloc[0] == dates[1]
    assert result.total_market_cap_available_from.iloc[1:].isna().all()
    assert result.valuation_available_from.iloc[1] == dates[2]
    assert audit["cap_price_mismatch_rows"] == 1


def test_prepare_complete_panel_from_two_sources(tmp_path, monkeypatch):
    from factorlab import prepare
    from factorlab.data import Panel
    from tests.sample import make_demo

    fixture, scores = make_demo("2018-01-01", "2018-01-31", 6)
    symbols = scores.columns

    class Source:
        def __init__(self, cache):
            self.cache = cache

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def calendar(self, start, end):
            return scores.index

        def query(self, method, **params):
            if method == "query_history_k_data_plus":
                return pd.DataFrame({"date": scores.index})
            if method == "query_profit_data":
                return pd.DataFrame(columns=["code","pubDate","statDate","totalShare"])
            if method == "query_stock_basic":
                return pd.DataFrame({"code": symbols, "ipoDate": "2010-04-01"})
            return pd.DataFrame({"code": symbols, "updateDate": params["date"], "industry": "A"})

        def prices(self, symbol, start, end):
            return fixture.bars.loc[fixture.bars.symbol.eq(symbol)].drop(
                columns=["ipo_date", "total_market_cap", "total_market_cap_available_from", "valuation_available_from"])

    def caps(symbol, start, end, cache):
        if symbol == symbols[0]:
            raise RuntimeError("无记录")
        bars = fixture.bars.loc[fixture.bars.symbol.eq(symbol)]
        return bars[["symbol", "date", "close", "total_market_cap"]].rename(
            columns={"close": "CLOSE_PRICE", "total_market_cap": "TOTAL_MARKET_CAP"})

    monkeypatch.setattr(prepare, "BaoStockProvider", Source)
    monkeypatch.setattr(prepare, "download_cap", caps)
    dest = tmp_path / "processed" / "csi500"
    prepare.prepare_dataset("2018-01-01", "2018-01-31", dest, tmp_path / "cache")
    panel = Panel.load(dest)
    assert panel.bars.ipo_date.eq(pd.Timestamp("2010-04-01")).all()
    assert set(panel.manifest["coverage"]["cap_failures"]) == {symbols[0]}
    assert panel.manifest["coverage"]["missing_member_bars"] == 0
    assert panel.bars.loc[panel.bars.symbol.eq(symbols[0]), "total_market_cap"].isna().all()
    assert panel.selection_members(scores.index, symbols).iloc[-1].all()

def test_quarterly_cap_uses_prior_publication_and_preserves_direct_cap():
    import numpy as np
    from factorlab.quarterly_cap import fill_quarterly_cap

    dates = pd.bdate_range("2016-04-06", periods=5)
    bars = pd.DataFrame({"symbol": "sh.600000", "date": dates, "close": 10.,
                         "total_market_cap": [np.nan, np.nan, np.nan, 900., np.nan],
                         "total_market_cap_available_from": [pd.NaT, pd.NaT, pd.NaT, dates[4], pd.NaT]})

    class Source:
        def query(self, method, code, year, quarter):
            if (year, quarter) == (2015, 4):
                return pd.DataFrame({"pubDate": ["2016-04-07"], "statDate": ["2015-12-31"], "totalShare": ["50"]})
            return pd.DataFrame()

    fill_quarterly_cap(bars, dates, Source())
    assert bars.total_market_cap.iloc[:2].isna().all()
    assert bars.total_market_cap.iloc[2:].tolist() == [500., 900., 500.]
    assert bars.total_market_cap_available_from.iloc[2] == dates[3]
    assert bars.total_market_cap_source.iloc[3] == "eastmoney"
