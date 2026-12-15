#!/usr/bin/env python3
"""후보 합본에서 타겟별 표를 꺼낸다. 생성 모델을 골라낼 수도 있다.

용량을 줄이려고 타겟별 CSV를 지우고 합본(candidates_full.csv)만 남겼으므로,
합의도를 다시 계산해야 할 때는 합본에서 타겟별 표를 되살려야 한다.
2_consensus.py는 한 타겟씩 받아야 병렬로 돌릴 수 있기 때문이다.

합본 전체를 메모리에 올리지 않고 한 줄씩 흘려 쓴다(수십만 행이다). 쓰는 도중
죽어도 반쯤 쓴 파일이 완성본처럼 남지 않게 .part 로 쓰고 마지막에 이름을 바꾼다.

사용법
------
    python pipeline/split_candidates.py --in full/candidates_full.csv \
        --out-dir drop_pt2/cand --targets full/chunk_0.txt --models af3,bt2,of3
"""

from __future__ import annotations

import argparse
import csv
import os
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", required=True, help="후보 합본 CSV")
    ap.add_argument("--out-dir", dest="dst", required=True)
    ap.add_argument("--targets", help="처리할 target_id 목록 파일. 없으면 전부")
    ap.add_argument("--models", default="",
                    help="남길 생성 모델. 쉼표로 구분. 비우면 전부 남긴다")
    ap.add_argument("--overwrite", action="store_true",
                    help="이미 있는 출력도 다시 쓴다. 기본은 건너뛴다")
    args = ap.parse_args(argv)

    want_t = None
    if args.targets:
        with open(args.targets) as fh:
            want_t = {l.strip() for l in fh if l.strip()}
    want_m = {m for m in args.models.split(",") if m}
    os.makedirs(args.dst, exist_ok=True)

    csv.field_size_limit(min(2 ** 31 - 1, sys.maxsize))
    handles, writers, counts = {}, {}, {}
    with open(args.src, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        if "target_id" not in (rd.fieldnames or []):
            print("target_id 컬럼이 없다: %s" % args.src, file=sys.stderr)
            return 1
        for r in rd:
            t = r["target_id"]
            if (want_t is not None and t not in want_t) or \
               (want_m and r.get("model") not in want_m):
                continue
            if t not in writers:
                path = os.path.join(args.dst, t + ".csv")
                if os.path.exists(path) and not args.overwrite:
                    writers[t] = None          # 이미 있으면 건너뛴다
                    continue
                handles[t] = open(path + ".part", "w", newline="", encoding="utf-8")
                writers[t] = csv.DictWriter(handles[t], fieldnames=rd.fieldnames)
                writers[t].writeheader()
                counts[t] = 0
            if writers[t] is None:
                continue
            writers[t].writerow(r)
            counts[t] += 1

    for t, h in handles.items():
        h.close()
        path = os.path.join(args.dst, t + ".csv")
        if counts[t]:
            os.replace(path + ".part", path)
        else:
            os.remove(path + ".part")          # 빈 표는 남기지 않는다
    made = sum(1 for t in counts if counts[t])
    skipped = sum(1 for v in writers.values() if v is None)
    missing = sorted(want_t - set(writers)) if want_t else []
    print("%s -> %s : %d개 생성, %d개 이미 있어 건너뜀, 행 합계 %d"
          % (args.src, args.dst, made, skipped, sum(counts.values())))
    if missing:
        print("합본에 없는 타겟 %d개 (예: %s)" % (len(missing), missing[:5]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
