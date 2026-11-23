"""家族筛选保存全期信号和 IC 明细，供跨家族挑选后复用。"""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .config import Config
from .daily_comparison import aligned_daily_tables, prepare_daily_inputs
from .reports import export_daily_tables


def run_family_test(panel, factors, config, output, *, definition=None):
    """一次遍历候选因子，导出四张比较表、研究期汇总和用于复合的明细。"""
    out = Path(output)
    if out.exists():
        raise FileExistsError(f"请使用新目录: {out}")
    opens, aligned = prepare_daily_inputs(panel, factors, config)
    opens = opens.loc[config.start:config.end]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "run"
        (stage / "scores").mkdir(parents=True)
        (stage / "daily").mkdir()
        research = {}
        files = {}

        def save_factor(name, signal, daily, summary):
            # 编号作文件名，用户自定义因子名可含空格或运算符。
            filename = f"{len(files):04d}.parquet"
            signal.to_parquet(stage / "scores" / filename)
            daily.to_parquet(stage / "daily" / filename)
            files[name] = filename
            research[name] = summary

        tables = aligned_daily_tables(opens, aligned, config, save_factor=save_factor)
        research_summary = pd.DataFrame.from_dict(research, orient="index").rename_axis("factor")
        export_daily_tables({**tables, "research_summary": research_summary}, Path(tmp) / "reports")
        for path in (Path(tmp) / "reports").iterdir():
            path.rename(stage / path.name)
        # 全家族只存一份开盘价，用于恢复同口径的收益标签和持仓漂移。
        opens.to_parquet(stage / "adj_open.parquet")
        hashes = {}
        for field in ("bars", "membership", "groups"):
            frame = getattr(panel, field)
            rows = pd.util.hash_pandas_object(frame, index=True)
            hashes[field] = sha256(rows.to_numpy().tobytes()).hexdigest()
        meta = {"version": 1, "config": config.to_dict(), "data_hashes": hashes, "files": files}
        if definition is not None:
            meta["definition"] = definition
        (stage / "family.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")
        stage.rename(out)
    return tables


def load_selected_factors(selection):
    """selection 为 {因子名: 家族结果目录}。只读取指定因子的分数和 IC。"""
    if len(selection) < 2:
        raise ValueError("请选择至少两个因子")
    signals, daily, manifests = {}, {}, {}
    reference = None
    for name, path in selection.items():
        path = Path(path).resolve()
        if path not in manifests:
            manifest = path / "family.json"
            if not manifest.exists():
                raise ValueError(f"{path} 缺少家族测试明细，请先用 run_family_test 生成")
            manifests[path] = json.loads(manifest.read_text(encoding="utf8"))
        meta = manifests[path]
        if meta["version"] != 1 or name not in meta["files"]:
            raise ValueError(f"家族目录版本不兼容或找不到因子 {name}: {path}")
        if reference is None:
            reference = meta
            config = Config(**meta["config"])
            opens = pd.read_parquet(path / "adj_open.parquet")
        elif meta["config"] != reference["config"] or meta["data_hashes"] != reference["data_hashes"]:
            raise ValueError("所选家族的回测配置或行情、股票池、行业数据不一致")
        filename = meta["files"][name]
        signal = pd.read_parquet(path / "scores" / filename)
        detail = pd.read_parquet(path / "daily" / filename)
        if not (signal.index.equals(opens.index) and signal.columns.equals(opens.columns)
                and detail.index.equals(opens.index)):
            raise ValueError(f"{name} 的日期或股票与入场价格不一致")
        signals[name], daily[name] = signal, detail
    return opens, signals, daily, config
