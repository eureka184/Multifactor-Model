"""用公告日之后已知的季末总股本估算缺失总市值。"""
import numpy as np
import pandas as pd


def fill_quarterly_cap(bars, calendar, provider):
    if "total_market_cap_source" not in bars:
        bars["total_market_cap_source"] = pd.Series("eastmoney", index=bars.index, dtype="string").where(bars.total_market_cap.notna())
        bars["share_pub_date"] = pd.NaT
        bars["share_stat_date"] = pd.NaT
        bars["reported_total_shares"] = np.nan
    missing = bars.loc[bars.total_market_cap.isna() & bars.close.gt(0), ["date", "symbol", "close"]]
    next_day = pd.Series(calendar[1:], index=calendar[:-1])
    for symbol, days in missing.groupby("symbol", sort=True):
        quarters = sorted({q - lag for q in days.date.dt.to_period("Q").unique() for lag in range(5)})
        reports = []
        for q in quarters:
            report = provider.query("query_profit_data", code=symbol, year=int(q.year), quarter=int(q.quarter))
            if not report.empty:
                reports.append(report[["pubDate", "statDate", "totalShare"]])
        if not reports:
            continue
        info = pd.concat(reports, ignore_index=True)
        for field in ("pubDate", "statDate"):
            info[field] = pd.to_datetime(info[field], errors="coerce")
        info["totalShare"] = pd.to_numeric(info.totalShare, errors="coerce")
        info = info.dropna().query("statDate <= pubDate and totalShare > 0").sort_values(["pubDate", "statDate"])
        info = info.loc[np.isfinite(info.totalShare) & info.statDate.eq(info.statDate.cummax())]
        aligned = pd.merge_asof(days.sort_values("date").reset_index(names="bar_index"), info,
                                left_on="date", right_on="pubDate", allow_exact_matches=False)
        matched = aligned.dropna(subset=["totalShare"]).set_index("bar_index")
        idx = matched.index
        bars.loc[idx, "total_market_cap"] = matched.close * matched.totalShare
        bars.loc[idx, "total_market_cap_available_from"] = matched.date.map(next_day)
        bars.loc[idx, "total_market_cap_source"] = "baostock_quarterly_shares"
        bars.loc[idx, "share_pub_date"] = matched.pubDate
        bars.loc[idx, "share_stat_date"] = matched.statDate
        bars.loc[idx, "reported_total_shares"] = matched.totalShare
