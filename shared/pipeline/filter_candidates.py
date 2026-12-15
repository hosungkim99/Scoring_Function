#!/usr/bin/env python3
"""후보 표에서 채점에 쓸 후보만 남긴다.

1_parse_candidates.py는 타겟 폴더 아래의 **모든** 예측을 읽는다. CASP 타겟처럼
한 폴더에 MSA 경로가 둘(af3_msa, mmseqs2_gpu) 있거나 리간드 없는 변형(A1)이
섞여 있으면, 그대로 합의도를 계산할 경우 "후보 집합"의 성격이 학습 때와 달라진다.
학습은 af3_msa 경로의 리간드 포함 예측 100개(모델 4 × seed 5 × sample 5)로 했다.

그래서 채점 전에 두 가지를 맞춘다.
  --variant        MSA 경로 (기본 af3_msa). 쉼표로 여러 개 지정 가능
  --require-ligand 리간드 원자가 0개인 후보 제외 (apo 변형 걸러내기)

사용법
------
    python pipeline/filter_candidates.py --in raw.csv --out cand.csv
    python pipeline/filter_candidates.py --in raw.csv --out cand.csv --variant af3_msa
"""

from __future__ import annotations

import argparse
import csv
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--variant", default="af3_msa",
                    help="남길 MSA 경로. 쉼표로 여러 개. 빈 값이면 거르지 않는다")
    ap.add_argument("--models", default="",
                    help="남길 생성 모델. 쉼표로 구분. 비우면 전부 남긴다. "
                         "학습은 af3,bt2,of3,pt2 네 종류로 했으므로, 변형 모델"
                         "(예: of3_collapse)이 섞인 폴더에서는 지정할 것")
    ap.add_argument("--require-ligand", dest="req_lig", action="store_true",
                    default=True, help="리간드 원자가 있는 후보만 남긴다 (기본)")
    ap.add_argument("--keep-apo", dest="req_lig", action="store_false",
                    help="리간드 없는 변형도 남긴다")
    args = ap.parse_args(argv)

    want = {v for v in args.variant.split(",") if v}
    want_m = {m for m in args.models.split(",") if m}
    with open(args.src, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        print("빈 입력: %s" % args.src, file=sys.stderr)
        return 1

    def n_lig(r):
        try:
            return float(r.get("cif_n_ligand_atoms") or 0)
        except ValueError:
            return 0.0

    kept = [r for r in rows
            if (not want or r.get("variant") in want)
            and (not want_m or r.get("model") in want_m)
            and (not args.req_lig or n_lig(r) > 0)]
    if not kept:
        print("남은 후보가 없다. --variant 값을 확인할 것 (입력의 variant: %s)"
              % sorted({r.get("variant") for r in rows}), file=sys.stderr)
        return 1

    with open(args.dst, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(kept)

    from collections import Counter
    print("%s -> %s : %d행 -> %d행 | MSA %s | 모델 %s"
          % (args.src, args.dst, len(rows), len(kept),
             dict(Counter(r.get("variant") for r in kept)),
             dict(Counter(r.get("model") for r in kept))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
