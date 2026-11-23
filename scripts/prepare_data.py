"""准备中证 500 研究面板。"""
import argparse
from pathlib import Path

from factorlab.prepare import prepare_dataset


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2018-01-01", help="含预热期")
    parser.add_argument("--end", default="2026-11-20", help="行情截止日期")
    parser.add_argument("--out", type=Path, default=root / "data/processed/csi500")
    parser.add_argument("--cache", type=Path, default=root / "data/raw")
    args = parser.parse_args()
    prepare_dataset(args.start, args.end, args.out, args.cache)
