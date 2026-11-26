"""标准数据契约及时间区间展开。任何未来归属都不能回填到历史。"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import pandas as pd


@dataclass
class Panel:
    bars: pd.DataFrame
    membership: pd.DataFrame
    groups: pd.DataFrame
    manifest: dict

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        return cls(*(pd.read_parquet(folder / f"{name}.parquet") for name in ["bars", "membership", "groups"]),
                   json.loads((folder / "manifest.json").read_text(encoding="utf-8")))

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name in ["bars", "membership", "groups"]:
            getattr(self, name).to_parquet(folder / f"{name}.parquet", index=False)
        (folder / "manifest.json").write_text(json.dumps(self.manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    def validate(self, config):
        required = {"date", "symbol", "open", "close", "adj_open", "adj_close", "eligible"}
        missing = required - set(self.bars)
        if missing:
            raise ValueError(f"行情缺少字段: {missing}")
        self.bars["date"] = pd.to_datetime(self.bars["date"])
        if self.bars.duplicated(["date", "symbol"]).any():
            raise ValueError("行情 date/symbol 重复")
        prices = self.bars[["open", "close", "adj_open", "adj_close"]]
        if ((prices <= 0) | np.isinf(prices)).any().any():
            raise ValueError("价格必须为正数或 NaN")
        for flag in ["eligible"]:
            if not self.bars[flag].isin([True, False]).all():
                raise ValueError(f"{flag} 必须是无缺失布尔值")
        for name, frame in [("membership", self.membership), ("groups", self.groups)]:
            cols = {"symbol", "valid_from", "valid_to", "available_from"}
            if not cols.issubset(frame.columns):
                raise ValueError(f"{name} 需要 {cols}")
            for col in ["valid_from", "valid_to", "available_from"]:
                frame[col] = pd.to_datetime(frame[col])
            if frame[["valid_from", "available_from"]].isna().any().any():
                raise ValueError(f"{name} 生效/可用日期不能为空")
            if (frame.valid_to.notna() & (frame.valid_to <= frame.valid_from)).any():
                raise ValueError(f"{name} 区间必须为 [valid_from, valid_to)")
            # 同一股票不允许同时属于两个分类版本或两个成分区间。
            for _, part in frame.sort_values("valid_from").groupby("symbol"):
                ends = part.valid_to.fillna(pd.Timestamp.max).to_numpy()[:-1]
                if (part.valid_from.to_numpy()[1:] < ends).any():
                    raise ValueError(f"{name} 存在重叠区间")
        if config.strict_pit and not self.manifest.get("pit_verified", False):
            raise ValueError("数据尚未通过时点覆盖验收；可在演示配置关闭 strict_pit，但报告会保留警告")
        if config.neutralization == "industry_market_cap":
            if "industry_l1" not in self.groups:
                raise ValueError("行业市值中性化需要 industry_l1")
            needed = {"total_market_cap", "total_market_cap_available_from"}
            if not needed.issubset(self.bars.columns):
                raise ValueError("行业市值中性化需要总市值及其可用日期")
        elif config.neutralization not in {"none", "market"} and config.neutralization not in self.groups:
            raise ValueError(f"缺少分组字段 {config.neutralization}")
        calendar = pd.DatetimeIndex(pd.to_datetime(self.manifest["calendar"]))
        if calendar.has_duplicates or not calendar.is_monotonic_increasing:
            raise ValueError("calendar 必须按升序列出唯一交易日")
        if not self.bars.date.isin(calendar).all():
            raise ValueError("行情日期不在交易日历中")
        return {"rows": len(self.bars), "symbols": self.bars.symbol.nunique(),
                "missing_prices": prices.isna().sum().to_dict(),
                "pit_verified": self.manifest.get("pit_verified", False),
                "warnings": self.manifest.get("warnings", [])}

    def selection_members(self, calendar, symbols, config=None):
        """仅用当日已生效的成分、风险警示和真实上市日期筛选。"""
        from .config import Config

        config = config or Config()
        members = interval_presence(self.membership, calendar, symbols)
        if config.exclude_st:
            if "isST" not in self.bars:
                raise ValueError("剔除 ST 需要历史日频 isST 标记")
            status = self.matrix("isST", calendar, symbols)
            members &= status.isin(["0", 0])
        if config.min_listing_years:
            if "ipo_date" not in self.bars:
                raise ValueError("上市年限筛选需要面板中的 ipo_date，请重新准备数据")
            reference = self.bars[["symbol", "ipo_date"]].dropna().drop_duplicates()
            if reference.symbol.duplicated().any():
                raise ValueError("同一股票有多个上市日期")
            listed = pd.to_datetime(reference.set_index("symbol").ipo_date.reindex(symbols))
            anniversary = listed + pd.DateOffset(years=config.min_listing_years)
            members &= calendar.to_numpy(dtype="datetime64[ns]")[:, None] >= anniversary.to_numpy(dtype="datetime64[ns]")[None, :]
        return members

    def matrix(self, field, calendar, symbols):
        return self.bars.pivot(index="date", columns="symbol", values=field).reindex(index=calendar, columns=symbols)


def expand_intervals(frame, calendar, symbols, column=None):
    """available_from 是开盘前已知日期；晚知道的历史记录不能向过去填充。"""
    result = pd.DataFrame(False if column is None else None, index=calendar, columns=symbols,
                          dtype=bool if column is None else object)
    for row in frame.itertuples(index=False):
        if row.symbol not in result:
            continue
        begin = max(pd.Timestamp(row.valid_from), pd.Timestamp(row.available_from))
        end = pd.Timestamp(row.valid_to) if pd.notna(row.valid_to) else pd.Timestamp.max
        mask = (calendar >= begin) & (calendar < end)
        result.loc[mask, row.symbol] = True if column is None else getattr(row, column)
    return result



def interval_presence(frame, dates, symbols):
    delta=np.zeros((len(dates)+1,len(symbols)),dtype=np.int16)
    cols=pd.Index(symbols).get_indexer(frame.symbol)
    begin=pd.concat([pd.to_datetime(frame.valid_from),pd.to_datetime(frame.available_from)],axis=1).max(axis=1)
    finish=pd.to_datetime(frame.valid_to).fillna(dates[-1]+pd.Timedelta(days=1))
    left=dates.searchsorted(begin); right=dates.searchsorted(finish)
    valid=(cols>=0)&(left<right)
    np.add.at(delta,(left[valid],cols[valid]),1)
    np.add.at(delta,(right[valid],cols[valid]),-1)
    return pd.DataFrame(delta[:-1].cumsum(axis=0)>0,index=dates,columns=symbols)
