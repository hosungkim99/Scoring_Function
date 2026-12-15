#!/usr/bin/env python3
"""규격에 맞는 예측들을 **하나의 고정 분할·하나의 자**로 채점한다.

계열마다 test 셋과 지표가 달라 나란히 둘 수 없던 문제를 여기서 끊는다. 모델은
점수만 내놓고, 분할과 채점은 여기서만 한다.

지표 정의는 ../../shared/src/eval_core.py 의 evaluate() 를 그대로 import 해서 쓴다.
다시 구현하지 않는다 — 미세하게라도 달라지면 과거 수치와 대조할 수 없다.

    python pipeline/03_score_predictions.py --which test
    python pipeline/03_score_predictions.py --which all --no-eligible-only   # 자가 점검용

자가 점검: --which all --no-eligible-only 로 돌리면 2세대 evalA 가 남긴 숫자와
같은 조건이 된다. `out/compare/selfcheck.csv` 에 그 대조를 적는다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

SELF = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SELF / "src"))

import contract                                   # noqa: E402
import metrics                                    # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred-dir", type=Path, default=SELF / "out" / "predictions")
    ap.add_argument("--which", choices=["test", "dev", "all"], default="test")
    ap.add_argument("--missing", choices=["ligand_rmsd", "exclude"], default="ligand_rmsd")
    ap.add_argument("--no-eligible-only", dest="eligible_only", action="store_false",
                    help="라벨이 아예 없는 계도 포함한다 (과거 수치 대조용)")
    ap.add_argument("--out", type=Path, default=SELF / "out" / "compare")
    a = ap.parse_args(argv)

    files = sorted(a.pred_dir.glob("*.parquet"))
    if not files:
        raise SystemExit("예측 파일이 없다: %s/*.parquet" % a.pred_dir)

    split = contract.load_frozen_split()
    labels = contract.load_labels(missing=a.missing)

    pers, sums = [], []
    for f in files:
        pred = pd.read_parquet(f)
        name = f.stem
        per, s = metrics.score_predictions(
            pred, labels, split, which=a.which, name=name,
            eligible_only=a.eligible_only)
        pers.append(per)
        sums.append(s)
        print("  채점 %-46s n=%-5d success=%.6f" %
              (name, len(per), s["success"].iloc[0]))

    a.out.mkdir(parents=True, exist_ok=True)
    tag = "%s%s" % (a.which, "" if a.eligible_only else "_all_systems")
    per_all = pd.concat(pers, ignore_index=True)
    sum_all = pd.concat(sums, ignore_index=True).sort_values(
        "success", ascending=False, kind="mergesort")   # 동점 순서 고정
    per_all.to_parquet(a.out / ("per_system_%s.parquet" % tag), index=False)
    sum_all.to_csv(a.out / ("summary_%s.csv" % tag), index=False)

    meta = {"which": a.which, "eligible_only": bool(a.eligible_only),
            "missing": a.missing, "n_predictions": len(files),
            "frozen_split": str(contract.FROZEN_SPLIT_SOURCE),
            "team_labels": str(contract.TEAM_LABELS_SOURCE),
            "at_k": list(metrics.AT_K)}
    (a.out / ("score_meta_%s.json" % tag)).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(sum_all.to_string(index=False, max_colwidth=46))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
