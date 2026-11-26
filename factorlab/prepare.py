"""从历史成分快照和两个行情来源生成一个研究面板。"""
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import time

import numpy as np
import pandas as pd
import requests

from .config import Config
from .data import Panel, interval_presence
from .quarterly_cap import fill_quarterly_cap
from .providers import BaoStockProvider, snapshots_to_intervals

URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"


def download_cap(symbol, start, end, cache):
    market, code = symbol.split(".")
    key = f"{code}.{market.upper()}"
    path = cache / f"{symbol}.parquet"
    if path.is_file():
        return pd.read_parquet(path)
    params = dict(reportName="RPT_VALUEANALYSIS_DET",
                  columns="SECUCODE,TRADE_DATE,CLOSE_PRICE,TOTAL_MARKET_CAP,TOTAL_SHARES",
                  filter=f'(SECUCODE="{key}")(TRADE_DATE>=\'{start}\')(TRADE_DATE<=\'{end}\')',
                  pageSize=3000, sortColumns="TRADE_DATE", sortTypes=1)
    for attempt in range(3):
        try:
            rows = []
            page = 1
            while True:
                response = requests.get(URL, params=dict(params, pageNumber=page), timeout=30)
                response.raise_for_status()
                payload = response.json()
                if not payload.get("result"):
                    raise ValueError(str(payload.get("message")))
                result = payload["result"]
                rows.extend(result["data"])
                if page >= result["pages"]:
                    break
                page += 1
            frame = pd.DataFrame(rows)
            if frame.empty:
                raise ValueError(f"{symbol} 区间内无市值记录")
            if len(frame) != result["count"] or not frame.SECUCODE.eq(key).all():
                raise ValueError("代码或记录数不匹配")
            frame["date"] = pd.to_datetime(frame.pop("TRADE_DATE"))
            if frame.date.duplicated().any() or not frame.date.between(start, end).all():
                raise ValueError("日期不匹配")
            frame["symbol"] = symbol
            with TemporaryDirectory(dir=cache) as temp:
                tmp = Path(temp) / path.name
                frame.to_parquet(tmp, index=False)
                tmp.replace(path)
            return frame
        except (requests.RequestException, ValueError, KeyError) as exc:
            if attempt == 2:
                raise RuntimeError(f"{symbol} 总市值查询失败") from exc
            time.sleep(1 + attempt)


def read_snapshots(provider, start, end, calendar, method, freq, column=None):
    snapshots, audit = {}, []
    for day in pd.date_range(start, end, freq=freq).strftime("%Y-%m-%d"):
        frame = provider.query(method, date=day)
        updated = pd.to_datetime(frame.updateDate)
        if updated.isna().any() or updated.gt(day).any() or frame.code.duplicated().any():
            raise ValueError(f"{method} 快照日期或股票代码异常：{day}")
        snapshots[day] = frame.rename(columns={"industry": "industry_l1"})
        audit.append({"method": method, "observed": day, "rows": len(frame),
                      "source_dates": sorted(frame.updateDate.unique().tolist())})
    if not snapshots:
        raise ValueError(f"区间内缺少 {method} 快照")
    return snapshots_to_intervals(snapshots, calendar, [column] if column else []), audit


def assemble_bars(bars, caps, ipo, calendar):
    bars = bars.merge(caps[["date", "symbol", "CLOSE_PRICE", "TOTAL_MARKET_CAP"]],
                      on=["date", "symbol"], how="left", validate="one_to_one")
    source_close = pd.to_numeric(bars.pop("CLOSE_PRICE"), errors="coerce")
    cap = pd.to_numeric(bars.pop("TOTAL_MARKET_CAP"), errors="coerce")
    matches = (bars.close - source_close).abs().le(.011)
    bars["total_market_cap"] = cap.where(matches & cap.gt(0) & np.isfinite(cap))
    bars["ipo_date"] = pd.to_datetime(bars.symbol.map(ipo), errors="coerce")
    next_day = bars.date.map(pd.Series(calendar[1:], index=calendar[:-1]))
    bars["total_market_cap_available_from"] = next_day.where(bars.total_market_cap.notna())
    bars["valuation_available_from"] = next_day.where(bars.pb_mrq.notna())
    audit = {"cap_price_mismatch_rows": int((source_close.notna() & ~matches).sum()),
             "missing_rows": bars[["ipo_date", "isST", "pb_mrq", "total_market_cap"]].isna().sum().to_dict()}
    return bars, audit


def prepare_dataset(start, end, output, cache):
    output, cache = Path(output), Path(cache)
    if output.exists():
        raise FileExistsError(f"数据面板已存在：{output}。另选 --out 可保留两个版本。")
    cap_cache = cache / "eastmoney" / f"{start}_{end}"
    cap_cache.mkdir(parents=True, exist_ok=True)
    with BaoStockProvider(cache / "baostock") as provider:
        calendar = provider.calendar(start, end)
        # 交易日历可能比行情提前公布，使用已发布的中证500行情确定末日。
        index = provider.query("query_history_k_data_plus", code="sh.000905", fields="date,code,close",
                               start_date=start, end_date=end, frequency="d", adjustflag="3")
        calendar = calendar[calendar <= pd.to_datetime(index.date).max()]
        if calendar.empty:
            raise ValueError("所选日期内缺少已发布的交易日")
        last = calendar[-1].strftime("%Y-%m-%d")
        membership, member_audit = read_snapshots(provider, start, last, calendar, "query_zz500_stocks", "W-MON")
        groups, group_audit = read_snapshots(provider, start, last, calendar, "query_stock_industry", "QS", "industry_l1")
        symbols = sorted(membership.symbol.unique())
        groups = groups.loc[groups.symbol.isin(symbols)].copy()
        ipo = provider.query("query_stock_basic").set_index("code", verify_integrity=True).ipoDate
        cap_cache = cap_cache / last
        cap_cache.mkdir(exist_ok=True)
        frames, cap_frames = [], []
        price_failures, cap_failures = {}, {}
        for i, symbol in enumerate(symbols, 1):
            print(f"[{i}/{len(symbols)}] {symbol}", flush=True)
            try:
                frame = provider.prices(symbol, start, last)
            except RuntimeError as exc:
                price_failures[symbol] = str(exc)
                continue
            frames.append(frame)
            try:
                cap_frames.append(download_cap(symbol, start, last, cap_cache))
            except RuntimeError as exc:
                cap_failures[symbol] = str(exc.__cause__ or exc)
    if not frames:
        raise RuntimeError("未获得行情记录，请检查数据源后复用缓存重跑")
    prices = pd.concat(frames, ignore_index=True)
    caps = (pd.concat(cap_frames, ignore_index=True) if cap_frames else
            prices[["date", "symbol"]].iloc[:0].assign(CLOSE_PRICE=np.nan, TOTAL_MARKET_CAP=np.nan))
    bars, audit = assemble_bars(prices, caps, ipo, calendar)
    with BaoStockProvider(cache / "baostock") as provider:
        fill_quarterly_cap(bars, calendar, provider)
    audit["quarterly_cap_rows"] = int(bars.share_pub_date.notna().sum())
    audit["missing_rows"]["total_market_cap"] = int(bars.total_market_cap.isna().sum())
    audit.update(price_failures=price_failures, cap_failures=cap_failures)
    members = interval_presence(membership, calendar, symbols)
    has_bar = (bars.assign(present=True).pivot(index="date", columns="symbol", values="present")
               .reindex(index=calendar, columns=symbols).eq(True))
    classified = groups.loc[groups.industry_l1.notna() & groups.industry_l1.ne("")]
    audit["missing_member_bars"] = int((members & ~has_bar).to_numpy().sum())
    audit["missing_member_industry"] = int((members & ~interval_presence(classified, calendar, symbols)).to_numpy().sum())
    manifest = {"source": "BaoStock / 东方财富", "total_market_cap_unit": "CNY",
                "created_at": datetime.now(timezone.utc).isoformat(), "pit_verified": False,
                "calendar": calendar.strftime("%Y-%m-%d").tolist(), "coverage": audit,
                "snapshot_audit": member_audit + group_audit,
                "warnings": ["成分与行业为定期快照近似，覆盖统计见 manifest.json。"]}
    panel = Panel(bars, membership, groups, manifest)
    panel.validate(Config(strict_pit=False))
    if not bars.ipo_date.notna().any() or not bars.total_market_cap.notna().any() or not bars.pb_mrq.notna().any():
        raise ValueError("上市日期、总市值或 PB 全部缺失，请检查数据源")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "panel"
        panel.save(staged)
        staged.rename(output)
    print(f"已生成 {output}，数据截至 {last}")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
