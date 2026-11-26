"""免费数据适配器。缓存保留来源，历史快照始终标为近似而非已验收 PIT。"""
from datetime import datetime, timezone
import hashlib
import json
import socket
import time
from pathlib import Path
import pandas as pd


class BaoStockProvider:
    def __init__(self, cache="data/raw/baostock", *, cache_only=False):
        try:
            import baostock
        except ImportError as exc:
            raise RuntimeError("先安装 baostock：python -m pip install baostock") from exc
        self.bs = baostock
        self.cache_only = cache_only
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)

    def __enter__(self):
        if self.cache_only:
            return self
        socket.setdefaulttimeout(20)
        for attempt in range(3):
            login = self.bs.login()
            if login.error_code == '0':
                return self
            self._close_socket()
            if attempt < 2:
                time.sleep(attempt + 1)
        raise RuntimeError(login.error_msg)

    def __exit__(self, *args):
        if self.cache_only:
            return
        try:
            self.bs.logout()
        finally:
            self._close_socket()

    @staticmethod
    def _close_socket():
        import baostock.common.context as context
        connection = getattr(context, 'default_socket', None)
        if connection is not None:
            connection.close()
            context.default_socket = None

    @staticmethod
    def validate_response(frame, name, kwargs):
        """请求超时后旧响应可能留在socket中；必须核对字段、股票和日期。"""
        if name == "query_profit_data":
            required = {"code", "pubDate", "statDate", "totalShare"}
            if not required.issubset(frame.columns) or not frame.code.eq(kwargs["code"]).all():
                raise ValueError("季报响应不匹配")
            dates = pd.to_datetime(frame.statDate, errors="raise")
            if not (dates.dt.year.eq(kwargs["year"]) & dates.dt.quarter.eq(kwargs["quarter"])).all():
                raise ValueError("季报报告期不匹配")
            return
        if frame.empty:
            raise ValueError(f'{name} 返回空数据')
        if name == 'query_history_k_data_plus':
            missing = set(kwargs['fields'].split(',')) - set(frame.columns)
            if missing:
                raise ValueError(f'响应字段不匹配: {missing}')
            if frame.columns.tolist() != kwargs['fields'].split(','):
                raise ValueError('行情响应字段与请求不一致，需重新获取')
            if 'code' in frame and not frame.code.eq(kwargs['code']).all():
                raise ValueError('响应股票代码与请求不匹配')
            if 'date' in frame:
                dates = pd.to_datetime(frame.date, errors='raise')
                if ((dates < pd.Timestamp(kwargs['start_date'])) | (dates > pd.Timestamp(kwargs['end_date']))).any():
                    raise ValueError('响应日期越界')
                if kwargs.get('frequency','d') == 'd' and frame.duplicated(['date','code']).any():
                    raise ValueError('日频行情响应包含重复日期/股票')

    def query(self, name, **kwargs):
        request = json.dumps({"method": name, **kwargs}, sort_keys=True)
        key = hashlib.sha256(request.encode()).hexdigest()[:20]
        path = self.cache / f"{name}_{key}.parquet"
        if path.exists():
            cached = pd.read_parquet(path)
            try:
                self.validate_response(cached, name, kwargs)
                return cached
            except ValueError:
                # 保留坏缓存供审计；绝不继续使用它，也不直接删除原始证据。
                stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
                path.rename(path.with_suffix(f'.invalid_{stamp}.parquet'))
                if path.with_suffix('.json').exists():
                    path.with_suffix('.json').rename(path.with_suffix(f'.invalid_{stamp}.json'))
        if self.cache_only:
            raise FileNotFoundError(f"缺少有效缓存: {name} {kwargs}")
        error = None
        for attempt in range(3):
            try:
                result = getattr(self.bs, name)(**kwargs)
                if result.error_code != "0":
                    raise RuntimeError(result.error_msg)
                rows = []
                # 不使用 get_data()，兼容客户端跨页 DataFrame.append 的旧实现。
                while result.next():
                    rows.append(result.get_row_data())
                if result.error_code != "0":
                    raise RuntimeError(result.error_msg)
                frame = pd.DataFrame(rows, columns=result.fields)
                self.validate_response(frame, name, kwargs)
                frame.to_parquet(path, index=False)
                path.with_suffix(".json").write_text(json.dumps({"request": json.loads(request),
                    "fetched_at_utc": datetime.now(timezone.utc).isoformat(), "rows": len(frame),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}, ensure_ascii=False, indent=2), encoding="utf-8")
                return frame
            except Exception as exc:
                error = exc
                if attempt < 2:
                    self._close_socket()
                    time.sleep(attempt + 1)
                    login = self.bs.login()
                    if login.error_code != '0':
                        raise RuntimeError(f'断线重连失败: {login.error_msg}') from exc
        raise RuntimeError(f"{name} 重试失败: {error}")

    def calendar(self, start, end):
        data = self.query("query_trade_dates", start_date=start, end_date=end)
        return pd.DatetimeIndex(pd.to_datetime(data.loc[data.is_trading_day == "1", "calendar_date"]))

    def prices(self, symbol, start, end):
        fields = "date,code,open,high,low,close,turn,tradestatus,isST,pbMRQ"
        raw = self.query("query_history_k_data_plus", code=symbol, fields=fields,
                         start_date=start, end_date=end, frequency="d", adjustflag="3")
        adj = self.query("query_history_k_data_plus", code=symbol, fields="date,code,open,close",
                         start_date=start, end_date=end, frequency="d", adjustflag="1")
        raw = raw.rename(columns={"code": "symbol"})
        adj = adj.rename(columns={"open": "adj_open", "close": "adj_close"}).drop(columns="code")
        data = raw.merge(adj, on="date", how="left", validate="one_to_one")
        data["date"] = pd.to_datetime(data.date)
        numeric = ["open", "high", "low", "close", "turn", "pbMRQ", "adj_open", "adj_close"]
        data[numeric] = data[numeric].apply(pd.to_numeric, errors="coerce")
        # 无效报价保留为缺失值。
        price_cols = ["open", "high", "low", "close", "adj_open", "adj_close"]
        data[price_cols] = data[price_cols].where(data[price_cols] > 0)
        data = data.rename(columns={"pbMRQ": "pb_mrq"})
        data["eligible"] = data["tradestatus"].isin(["0", "1"])
        return data


def snapshots_to_intervals(snapshots, calendar, value_columns=()):
    """快照查询日收盘后可用，下一交易日起生效；不按返回旧日期倒填。

    快照之间只能保持最后观察值，因此它是有观测滞后的近似股票池。
    """
    records = []
    items = sorted(snapshots.items())
    for index, (date, frame) in enumerate(items):
        next_day = calendar[calendar > pd.Timestamp(date)]
        if next_day.empty:
            continue
        start = next_day[0]
        next_observation = items[index + 1][0] if index + 1 < len(items) else None
        future = calendar[calendar > pd.Timestamp(next_observation)] if next_observation else []
        end = future[0] if len(future) else pd.NaT
        # 长假期间多次快照可能映射到同一生效交易日。旧快照此时没有
        # 有效持有区间，跳过它，保留下一份快照，不能人为延长到未来。
        if pd.notna(end) and end == start:
            continue
        for row in frame.to_dict("records"):
            records.append({"symbol": row["code"], "valid_from": start, "valid_to": end,
                            "available_from": start, **{col: row[col] for col in value_columns}})
    return pd.DataFrame(records, columns=["symbol", "valid_from", "valid_to", "available_from", *value_columns])
