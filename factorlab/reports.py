from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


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
            scales = _summary_scales(name, table)
            table.to_csv(stage / f"{name}.csv", encoding="utf-8-sig")
            from openpyxl.formatting.rule import ColorScaleRule
            from openpyxl.utils import get_column_letter
            with pd.ExcelWriter(stage / f"{name}.xlsx", engine="openpyxl") as writer:
                table.to_excel(writer, freeze_panes=(1, 1))
                sheet = writer.book.active
                for label, palette in scales.items():
                    col = get_column_letter(table.columns.get_loc(label) + table.index.nlevels + 1)
                    low, mid, high = ("FF" + color[1:] for color in palette)
                    sheet.conditional_formatting.add(f"{col}2:{col}{len(table)+1}", ColorScaleRule(
                        start_type="min", start_color=low, mid_type="percentile", mid_value=50,
                        mid_color=mid, end_type="max", end_color=high))
        stage.rename(out)
    return out
