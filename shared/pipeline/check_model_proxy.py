#!/usr/bin/env python3
"""모델 정체성의 중복인 feature를 찾는다.

생성 모델이 누구인지는 원핫(is_af3/is_bt2/is_of3/is_pt2) 네 개로 이미 완전히
표현된다. 그런데 도구마다 토큰·원자를 세는 방식이 달라서, summary_n_atoms
같은 값이 **한 타겟 안에서 모델별로만 다르고 같은 모델 안에서는 똑같은** 경우가
생긴다. 그러면 그 feature는 "어느 도구가 만들었나"를 다시 말하는 것뿐이라
원핫의 중복이다.

중복인데도 쓰면 두 가지 손해가 있다.
  1. 선별 자리를 먹는다. 실제로 상위 20개 중 네 자리가 정체성에 쓰였다.
  2. 타겟 내 중심화를 거치면 "타겟마다 진폭이 다른 정체성"이 되어, 모델 보너스가
     단백질 크기(= 난이도)와 엉킨 채 학습된다. 원핫은 항상 0/1이라 안 엉킨다.

판정
----
  within  = (타겟, 모델) 묶음 안에서 값이 변하지 않는 비율
  between = 한 타겟 안에서 모델 간에는 값이 다른 타겟의 비율
  within이 1에 가깝고 between도 높으면 **모델 정체성의 중복**이다.

사용법
------
    python pipeline/check_model_proxy.py --candidates full/candidates_full.csv \
        --consensus full/consensus_full.csv -o out/model_proxy.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--consensus", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("model_proxy.csv"))
    ap.add_argument("--tol", type=float, default=1e-9,
                    help="이 값 이하의 표준편차는 '변하지 않음'으로 본다")
    ap.add_argument("--within-min", type=float, default=0.99,
                    help="정체성 중복으로 판정할 within 하한")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.candidates, low_memory=False)
    if args.consensus and args.consensus.is_file():
        cons = pd.read_csv(args.consensus, low_memory=False)
        drop = [c for c in ("target_id", "model", "seed", "sample") if c in cons]
        df = df.merge(cons.drop(columns=drop), on="candidate_id", how="inner")
    print("표: %d행 %d열, 타겟 %d개" % (df.shape[0], df.shape[1],
                                        df["target_id"].nunique()))

    feats = [c for c in df.columns
             if pd.api.types.is_numeric_dtype(df[c])
             and c not in ("seed", "sample")]
    gm = df.groupby(["target_id", "model"], sort=False)
    gt = df.groupby("target_id", sort=False)
    rows = []
    for c in feats:
        s = df[c]
        if s.isna().all():
            continue
        # (타겟, 모델) 안에서 상수인 묶음의 비율. 값이 전부 결측인 묶음은 뺀다.
        sd_in = gm[c].std()
        n_in = gm[c].count()
        ok = n_in >= 2
        within = float((sd_in[ok].fillna(0) <= args.tol).mean()) if ok.any() else np.nan
        # 한 타겟 안에서 모델 평균이 서로 다른 타겟의 비율
        mu = gm[c].mean().groupby(level=0).std()
        between = float((mu.fillna(0) > args.tol).mean())
        rows.append({"feature": c, "within_const": within, "between_varies": between,
                     "overall_std": float(s.std()),
                     "n_missing_frac": float(s.isna().mean())})

    out = pd.DataFrame(rows).sort_values(["within_const", "between_varies"],
                                         ascending=False)
    out["model_proxy"] = (out.within_const >= args.within_min) & (out.between_varies > 0.5)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    hit = out[out.model_proxy]
    print("\n모델 정체성 중복으로 판정된 feature %d개 "
          "(within >= %.2f, between > 0.5):" % (len(hit), args.within_min))
    print(hit[["feature", "within_const", "between_varies"]].to_string(index=False))
    print("\n경계선(within 0.90~%.2f) — 사람이 봐야 하는 것들:" % args.within_min)
    edge = out[(out.within_const >= 0.90) & (~out.model_proxy)]
    print(edge[["feature", "within_const", "between_varies"]].head(20).to_string(index=False))
    print("\n전체 표: %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
