#!/usr/bin/env python3
"""고정 분할을 한 파일로 못박는다.

3세대가 이미 정해 둔 dev 3,680 / test 923 (dev 안 5폴드)을 그대로 가져온다.
**새로 나누지 않는다.** 새로 나누면 과거 수치와 대조할 수 없고, 계열마다 분할이
달라 비교가 안 되던 문제를 되풀이하게 된다.

    python pipeline/01_freeze_split.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SELF = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SELF / "src"))

import contract                                   # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=None,
                    help="기본값은 3세대의 system_eval.csv")
    ap.add_argument("--out", type=Path, default=SELF / "out" / "frozen_split")
    a = ap.parse_args(argv)

    d = contract.load_frozen_split(a.source)
    a.out.mkdir(parents=True, exist_ok=True)
    d.to_parquet(a.out / "frozen_split.parquet", index=False)

    rep = {
        "source": str(a.source or contract.FROZEN_SPLIT_SOURCE),
        "systems": int(len(d)),
        "split": {k: int(v) for k, v in d["split"].value_counts().items()},
        "cv_fold": {str(k): int(v) for k, v in d["cv_fold"].value_counts().items()},
        "eligible": int(d["eligible"].sum()),
        "category": {k: int(v) for k, v in d["category"].value_counts().items()},
    }
    (a.out / "frozen_split_report.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
