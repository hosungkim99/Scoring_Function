#!/usr/bin/env python3
"""feature 한 열을 그대로 점수로 써서 `predictions.parquet` 를 만든다.

두 가지 쓸모가 있다.

  1 **기준선 생산자.** 합의도·confidence 같은 단독 feature 는 그 자체가 기준선이다.
    학습 없이 규격에 맞는 예측을 내놓을 수 있다.
  2 **채점기 자체 점검.** 2세대가 같은 기준선을 이미 평가해 숫자를 남겨 두었다.
    그 숫자가 재현되면 03번 채점기가 과거와 같은 자를 쓰고 있다는 뜻이다.

낮을수록 좋은 feature 는 --lower-is-better 로 부호를 뒤집는다.

    python pipeline/02_make_predictions_from_feature.py \
        --column cons_ligscrmsd_global_mean_all --lower-is-better --name "합의도 기준선"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

SELF = Path(__file__).resolve().parents[1]
SF = SELF.parent
sys.path.insert(0, str(SELF / "src"))

import contract                                   # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", type=Path,
                    default=SF / "shared/full/consensus_full.csv")
    ap.add_argument("--column", required=True, help="점수로 쓸 feature 열 이름")
    ap.add_argument("--lower-is-better", action="store_true",
                    help="거리처럼 낮을수록 좋은 값이면 켠다 (부호를 뒤집는다)")
    ap.add_argument("--name", default=None, help="방법 이름. 기본값은 열 이름")
    ap.add_argument("--fillna", choices=["none", "max", "min", "zero"], default="none",
                    help="결측 처리. 부호를 뒤집기 **전**에 채운다 "
                         "(eval_core.baselines() 와 같은 순서)")
    ap.add_argument("--out", type=Path, default=SELF / "out" / "predictions")
    a = ap.parse_args(argv)

    name = a.name or a.column
    d = pd.read_csv(a.table, usecols=["candidate_id", "target_id", a.column])
    d = d.rename(columns={"candidate_id": "pose_id", "target_id": "system_id"})
    v = d[a.column]
    if a.fillna == "max":
        v = v.fillna(v.max())
    elif a.fillna == "min":
        v = v.fillna(v.min())
    elif a.fillna == "zero":
        v = v.fillna(0.0)
    d["score"] = -v if a.lower_is_better else v
    pred = d[["system_id", "pose_id", "score"]]

    rep = contract.validate_predictions(pred, name)
    a.out.mkdir(parents=True, exist_ok=True)
    slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    pred.to_parquet(a.out / ("%s.parquet" % slug), index=False)
    rep.update({"column": a.column, "lower_is_better": bool(a.lower_is_better),
                "fillna": a.fillna,
                "file": str(a.out / ("%s.parquet" % slug))})
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
