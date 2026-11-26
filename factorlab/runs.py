"""在完整批次中定位上游结果，运行中断的目录不会被选中。"""
import json

import yaml


def completed_run(root, prefix):
    runs = sorted((root / "outputs").glob(f"{prefix}_*/complete.json"), reverse=True)
    if not runs:
        raise FileNotFoundError(f"尚无完整的 {prefix} 批次，请先运行上游 notebook")
    return runs[0].parent


def finish_run(directory, entries):
    marker = directory / "complete.json"
    temp = marker.with_suffix(".tmp")
    temp.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(marker)


def team_selection(root):
    batch = completed_run(root, "team_families_research2016_test2024_20261120")
    families = json.loads((batch / "complete.json").read_text(encoding="utf-8"))
    windows = yaml.safe_load((root / "configs/team_windows.yaml").read_text(encoding="utf-8"))
    selection = {f"{family}_{window}": batch / families[family] for family, window in windows.items()}
    return batch.name, windows, selection
