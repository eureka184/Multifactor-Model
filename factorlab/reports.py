from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pandas as pd

COLUMN_LABELS_ZH = {
    # 维度 / 索引名
    "date": "日期",
    "exit_date": "出场日期",
    "factor": "因子",
    "factor_a": "因子A",
    "factor_b": "因子B",
    "period": "阶段",
    "horizon": "调仓周期",
    "metric": "指标",
    "strategy": "策略",
    "year": "年份",
    # 单因子与覆盖度指标
    "n": "样本期数",
    "mean": "均值",
    "std": "标准差",
    "ir": "IR",
    "annualized_ir": "年化IR",
    "skew": "偏度",
    "excess_kurtosis": "超额峰度",
    "t_iid": "t值(iid)",
    "p_iid": "p值(iid)",
    "hac_lags": "HAC滞后",
    "t_hac": "t值(HAC)",
    "p_hac": "p值(HAC)",
    "positive_fraction": "正值占比",
    "periods": "有效期数",
    "missing_periods": "缺失期数",
    "cost_total": "总费用",
    "total_return": "累计收益",
    "annual_return": "年化收益",
    "annual_excess_return": "年化超额",
    "volatility": "年化波动",
    "sharpe_rf0": "夏普比率",
    "information_ratio": "信息比率",
    "turnovers": "平均换手",
    "max_drawdown": "最大回撤",
    "period_win_rate": "胜率",
    "pnl": "累计盈亏",
    "input_count": "入池股票数",
    "group_dropped": "行业剔除数",
    "valid_count": "有效信号数",
    # 日频比较与复合指标
    "ic_mean": "IC均值",
    "ic_ir": "IC_IR",
    "ic_t": "IC_t值",
    "ic_p": "IC_p值",
    "rank_ic_mean": "RankIC均值",
    "rankic_mean": "RankIC均值",
    "rank_ic_ir": "RankIC_IR",
    "rank_ic_t": "RankIC_t值",
    "rank_ic_p": "RankIC_p值",
    "method": "合成方法",
    "first_score": "首个有分数日期",
    "score_days": "有效交易日数",
    "median_stocks_when_scored": "有分数日股票数中位数",
    # 共线性与 VIF 指标
    "valid_days": "有效交易日数",
    "mean_stocks": "日均共同股票数",
    "mean_pearson": "平均截面Pearson",
    "mean_spearman": "平均截面Spearman",
    "mean_abs_spearman": "平均绝对Spearman",
    "strong_day_share": "强相关天数占比",
    "beta_pearson": "回归收益率相关",
    "beta_days": "回归有效天数",
    "median_vif": "VIF中位数",
    "p90_vif": "VIF90分位",
    "share_ge_5": "VIF>=5占比",
    "share_ge_10": "VIF>=10占比",
    "infinite_days": "完全共线天数",
    "n_common_stocks": "共同有效股票数",
    "condition_number": "条件数",
    "status": "状态",
}

_STRATEGY_METRIC_RE = re.compile(
    r"^(ls_outer|ls_inner|longG\d+)_(sharpe|turnover|return|max_drawdown|annual_excess_return|information_ratio)$"
)
_STRATEGY_PREFIX_ZH = {"ls_outer": "外层多空", "ls_inner": "内层多空"}
_STRATEGY_SUFFIX_ZH = {
    "sharpe": "夏普",
    "turnover": "换手",
    "return": "累计收益",
    "max_drawdown": "最大回撤",
    "annual_excess_return": "年化超额",
    "information_ratio": "信息比率",
}


def chinese_column_name(name):
    """将英文列名/索引名映射为可读中文名称；未收录字段原样返回。"""
    if not isinstance(name, str):
        return name
    if name in COLUMN_LABELS_ZH:
        return COLUMN_LABELS_ZH[name]
    matched = _STRATEGY_METRIC_RE.match(name)
    if matched:
        prefix, suffix = matched.groups()
        prefix_zh = _STRATEGY_PREFIX_ZH.get(prefix) or f"G{prefix[5:]}多头"
        return f"{prefix_zh}{_STRATEGY_SUFFIX_ZH[suffix]}"
    return name


def chinese_table(frame):
    """返回列名与索引名均已中文化的 DataFrame 副本，不修改原表。"""
    translated = frame.rename(columns=chinese_column_name)
    if translated.columns.name is not None:
        translated.columns = translated.columns.set_names(chinese_column_name(translated.columns.name))
    if isinstance(translated.index, pd.MultiIndex):
        translated.index = translated.index.set_names(
            [None if n is None else chinese_column_name(n) for n in translated.index.names]
        )
    elif translated.index.name is not None:
        translated.index = translated.index.set_names(chinese_column_name(translated.index.name))
    return translated


def _summary_scales(name, table):
    """每个指标独立比较窗口；回撤为负数，越接近零越好。"""
    if name not in {"research_summary", "factor_summary"} or table.empty:
        return {}
    green, yellow, red = "#63BE7B", "#FFEB84", "#F8696B"
    return {col: (red, yellow, green) if col.endswith(("_p", "_turnover")) else (green, yellow, red)
            for col in table.select_dtypes("number").columns}


def export_daily_tables(tables, output):
    """四张对比表各导出 CSV/XLSX，全部写好后再发布目录。"""
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError(f"请使用新的输出目录: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        temp = Path(temp)
        stage = temp / "tables"
        stage.mkdir()
        for name, table in tables.items():
            scales = {chinese_column_name(k): v for k, v in _summary_scales(name, table).items()}
            exported = chinese_table(table)
            exported.to_csv(stage / f"{name}.csv", encoding="utf-8-sig")
            from openpyxl.formatting.rule import ColorScaleRule
            from openpyxl.utils import get_column_letter
            with pd.ExcelWriter(stage / f"{name}.xlsx", engine="openpyxl") as writer:
                exported.to_excel(writer, freeze_panes=(1, 1))
                sheet = writer.book.active
                for label, palette in scales.items():
                    col = get_column_letter(exported.columns.get_loc(label) + exported.index.nlevels + 1)
                    low, mid, high = ("FF" + color[1:] for color in palette)
                    sheet.conditional_formatting.add(f"{col}2:{col}{len(exported)+1}", ColorScaleRule(
                        start_type="min", start_color=low, mid_type="percentile", mid_value=50,
                        mid_color=mid, end_type="max", end_color=high))
        stage.rename(out)
    return out
