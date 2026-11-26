"""为已有默认面板补充公告日可用的季报股本估算值。"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from factorlab.providers import BaoStockProvider
from factorlab.quarterly_cap import fill_quarterly_cap


def fetch_batch(job):
    symbols, calendar = job
    path = ROOT / "data/processed/csi500/bars.parquet"
    bars = pd.read_parquet(path, filters=[("symbol", "in", symbols)],
                           columns=["date", "symbol", "close", "total_market_cap", "total_market_cap_available_from"])
    with BaoStockProvider(ROOT / "data/raw/baostock") as provider:
        fill_quarterly_cap(bars, calendar, provider)
    return bars.loc[bars.share_pub_date.notna()]


def main():
    out = ROOT / "data/processed/csi500"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf8"))
    dates = pd.to_datetime(manifest["calendar"])
    bars = pd.read_parquet(out / "bars.parquet")
    symbols = sorted(bars.loc[bars.total_market_cap.isna() & bars.close.gt(0), "symbol"].unique())
    if "total_market_cap_source" not in bars:
        bars["total_market_cap_source"] = pd.Series("eastmoney", index=bars.index, dtype="string").where(bars.total_market_cap.notna())
        bars["share_pub_date"] = pd.NaT
        bars["share_stat_date"] = pd.NaT
        bars["reported_total_shares"] = float("nan")
    bars = bars.set_index(["symbol", "date"], verify_integrity=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [(symbols[i:i+20], dates) for i in range(0, len(symbols), 20)]
        for i, filled in enumerate(pool.map(fetch_batch, jobs), 1):
            assert (filled.share_pub_date < filled.date).all()
            filled = filled.set_index(["symbol", "date"])
            assert bars.loc[filled.index, "total_market_cap"].isna().all()
            for col in filled.columns.drop("close"):
                bars.loc[filled.index, col] = filled[col]
            print(f"{i}/{len(jobs)} batches", flush=True)
    audit = manifest["coverage"]
    audit["quarterly_cap_rows"] = int(bars.share_pub_date.notna().sum())
    audit["missing_rows"]["total_market_cap"] = int(bars.total_market_cap.isna().sum())
    with TemporaryDirectory(dir=out) as tmp:
        temp = Path(tmp)
        bars.reset_index().to_parquet(temp / "bars.parquet", index=False)
        (temp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
        for name in ("bars.parquet", "manifest.json"):
            (temp / name).replace(out / name)
    print(audit["quarterly_cap_rows"], audit["missing_rows"], flush=True)


if __name__ == "__main__":
    main()
