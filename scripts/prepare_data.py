"""准备中证 500 研究面板。"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from factorlab.prepare import prepare_dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2014-10-01", help="含预热期")
    parser.add_argument("--end", default="2026-11-20", help="行情截止日期")
    parser.add_argument("--out", type=Path, help="面板输出目录，已有目录受覆盖保护")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/raw")
    args = parser.parse_args()
    output = args.out or ROOT / "data/processed/csi500"
    prepare_dataset(args.start, args.end, output, args.cache)
