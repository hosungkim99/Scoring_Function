#!/usr/bin/env python3
"""
전체 실행에서 나온 타겟별 CSV를 종류마다 하나의 표로 합친다. **컬럼 이름**을
기준으로 합친다.

위치 기준으로 이어붙이면(head -1 + tail) 두 타겟의 컬럼 구성이 다를 때 모든
값이 소리 없이 한 칸씩 밀린다. 파일럿에서 consensus.py의 스키마를 고정하기
전에 실제로 겪은 문제다. 여기서는 전체 컬럼의 합집합을 쓰고, 그 컬럼이 없는
타겟은 빈 칸으로 두므로 밀릴 수가 없다.

targets.txt와 대조해 종류별로 어떤 타겟이 빠졌는지, 파일당 컬럼 수 분포는
어떤지도 보고한다(종류마다 값이 하나여야 정상이다).

사용법
------
    python pipeline/merge_full.py --full-dir .../Scoring_Function/shared/full --kinds cand,cons,lab
"""

import argparse
import collections
import csv
import glob
import os
import sys


def merge(files, out_path):
    cols, seen = [], set()
    ncols = collections.Counter()
    for f in files:
        with open(f, newline="") as fh:
            header = next(csv.reader(fh), [])
        ncols[len(header)] += 1
        for c in header:
            if c not in seen:
                seen.add(c)
                cols.append(c)
    n = 0
    tmp = out_path + ".part"
    with open(tmp, "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=cols, restval="", extrasaction="raise")
        w.writeheader()
        for f in files:
            with open(f, newline="") as fh:
                for r in csv.DictReader(fh):
                    w.writerow(r)
                    n += 1
    os.replace(tmp, out_path)
    return n, len(cols), ncols


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full-dir", required=True)
    ap.add_argument("--targets", help="기본값: <full-dir>/targets.txt")
    ap.add_argument("--kinds", default="cand,cons,lab,phys,cons2,struct,pock",
                    help="합칠 타겟별 디렉터리. 한 종류를 합치는 데 몇 분이 "
                         "걸리고 수백 MB를 다시 쓰므로, 실제로 바뀐 것만 "
                         "지정할 것. 예: --kinds phys")
    ap.add_argument("--strict", action="store_true",
                    help="타겟이 빠졌을 때 0이 아닌 코드로 종료한다. 기본은 "
                         "꺼짐. 일부만 계산된 상태가 여기서는 정상이고, 0이 "
                         "아닌 종료는 'merge && sbatch ...'를 조용히 끊는다")
    args = ap.parse_args(argv)

    tfile = args.targets or os.path.join(args.full_dir, "targets.txt")
    targets = [l.strip() for l in open(tfile) if l.strip()]
    print("targets.txt: %d" % len(targets))

    status = 0
    # cons2/struct/pock은 2026-10-06 개편으로 생긴 것들이다.
    #   cons2  합의도 + contact-lDDT (기존 cons를 대체)
    #   struct 물리 + 원소쌍 + 접촉잔기 (기존 phys를 대체)
    #   pock   P2Rank 포켓 겹침
    # 기존 cons/phys는 비교를 위해 당분간 남겨 둔다.
    for kind, out in [("cand", "candidates_full.csv"),
                      ("cons", "consensus_full.csv"),
                      ("lab", "labels_full.csv"),
                      ("phys", "physics_full.csv"),
                      ("cons2", "consensus2_full.csv"),
                      ("struct", "structure_full.csv"),
                      ("pock", "pocket_full.csv")]:
        if kind not in args.kinds.split(","):
            continue
        files = sorted(glob.glob(os.path.join(args.full_dir, kind, "*.csv")))
        if not files:
            print("%-4s no per-target files yet, skipped" % kind)
            continue
        have = {os.path.basename(f)[:-4] for f in files}
        missing = [t for t in targets if t not in have]
        n, nc, dist = merge(files, os.path.join(args.full_dir, out))
        flag = "" if len(dist) == 1 else "   <-- MORE THAN ONE SCHEMA"
        print("%-4s %5d files  %8d rows  %4d cols  per-file cols %s  missing %d%s"
              % (kind, len(files), n, nc, dict(sorted(dist.items())), len(missing), flag))
        if missing:
            print("      e.g. missing: %s" % missing[:5])
            if args.strict:
                status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
