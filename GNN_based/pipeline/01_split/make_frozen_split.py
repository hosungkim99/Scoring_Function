#!/usr/bin/env python3
"""3세대 고정 분할을 GNN 이 읽는 분할 디렉터리로 옮겨 적는다.

새로 쪼개지 않는다. `prepare_splits.py` 가 이미 만든 포즈 단위 표를 그대로 두고
**`split` 열만 다시 매긴다.** 그래서 특징 추출(graphs.bin)을 건드릴 일이 없고,
경로·클러스터·라벨은 전부 그대로다.

왜 필요한가
-----------
GNN 은 자기 분할(train 3,221 / val 427 / test 393)로 돌았고, XGBoost·Linear 는
3세대 고정 분할(dev 3,680 / test 923)로 돌았다. test 셋이 다르면 한 축에 못 올린다.
고정 분할 쪽으로 GNN 을 맞춘다 — 고정 분할이 먼저 못박힌 쪽이기 때문이다.

어떻게 가르는가
---------------
    test   cv_fold = -1        923계   — 학습에도 모델 선택에도 쓰지 않는다
    val    cv_fold = 4         694계   — 조기 종료용. dev 안에서만 뗀다
    train  cv_fold = 0 ~ 3   2,986계

val 을 dev 안에서 떼는 것이 핵심이다. 모델 선택이 test 를 한 번도 보지 않는다.

누수 확인
---------
`prepare_splits.py` 의 `group_key`(서열 클러스터)가 고정 분할의 dev·test 양쪽에
걸치면 안 된다. 걸치면 같은 클러스터를 학습에서 보고 test 에서 또 보는 셈이다.
이 스크립트가 매번 세어서 보고에 적고, 하나라도 걸치면 **멈춘다.**
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

WORK = Path(__file__).resolve().parents[2]          # GNN_based
SF = WORK.parent                                    # Scoring_Function

VAL_FOLD = 4                                        # dev 안에서 조기 종료용으로 떼는 폴드


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frozen", type=Path,
                    default=SF / "analysis/out/frozen_split/frozen_split.parquet",
                    help="analysis/01_freeze_split.py 가 못박은 분할")
    ap.add_argument("--source", type=Path, default=WORK / "out/prepare_splits",
                    help="포즈 단위 표를 가져올 기존 분할 디렉터리")
    ap.add_argument("--out", type=Path, default=WORK / "out/prepare_splits_frozen")
    ap.add_argument("--val-fold", type=int, default=VAL_FOLD)
    a = ap.parse_args(argv)

    fz = pd.read_parquet(a.frozen)[["system_id", "cv_fold", "eligible"]]
    print("  고정 분할 %d계" % len(fz))

    parts = []
    for s in ("train", "val", "test"):
        p = a.source / f"{s}.csv"
        if not p.is_file():
            raise SystemExit("없음: %s" % p)
        parts.append(pd.read_csv(p))
    src = pd.concat(parts, ignore_index=True)
    print("  기존 분할 %d행 · %d계" % (len(src), src["system_id"].nunique()))

    # ── 누수 확인: 한 클러스터가 dev 와 test 에 동시에 들어가면 안 된다
    key = src[["system_id", "group_key"]].drop_duplicates().merge(fz, on="system_id",
                                                                  how="inner")
    key["zone"] = key["cv_fold"].apply(lambda f: "test" if f < 0 else "dev")
    spans = key.groupby("group_key")["zone"].nunique()
    n_span = int((spans > 1).sum())
    print("  클러스터 %d개 중 dev·test 양쪽에 걸친 것 %d개" % (len(spans), n_span))
    if n_span:
        for g in spans[spans > 1].index[:10]:
            print("    걸침: %s" % g)
        raise SystemExit("클러스터가 dev 와 test 에 걸쳐 있다. 이대로 쓰면 누수다.")

    # ── split 열을 다시 매긴다
    m = src.merge(fz, on="system_id", how="left")
    missing = int(m["cv_fold"].isna().sum())
    if missing:
        raise SystemExit("고정 분할에 없는 포즈 %d행. 두 표의 계 집합이 다르다." % missing)

    def zone(f):
        if f < 0:
            return "test"
        return "val" if int(f) == a.val_fold else "train"

    m["split"] = m["cv_fold"].apply(zone)
    m = m.drop(columns=["cv_fold", "eligible"])

    a.out.mkdir(parents=True, exist_ok=True)
    report = {"frozen": str(a.frozen), "source": str(a.source), "val_fold": a.val_fold,
              "clusters_total": len(spans), "clusters_spanning_dev_test": n_span,
              "splits": {}}
    for s in ("train", "val", "test"):
        d = m[m["split"] == s]
        d.to_csv(a.out / f"{s}.csv", index=False)
        n_sys = d["system_id"].nunique()
        report["splits"][s] = {"poses": len(d), "systems": int(n_sys)}
        print("  %-5s 포즈 %7d · 계 %5d  ->  %s" % (s, len(d), n_sys, a.out / f"{s}.csv"))

    # evaluate_ranking.py 가 분할 디렉터리에서 같이 찾는 파일
    aux = "label_ambiguous_systems.txt"
    if (a.source / aux).is_file():
        shutil.copy2(a.source / aux, a.out / aux)
        print("  %s 복사" % aux)

    (a.out / "frozen_split_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("  보고: %s" % (a.out / "frozen_split_report.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
