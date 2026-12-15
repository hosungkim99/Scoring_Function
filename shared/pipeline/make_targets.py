#!/usr/bin/env python3
"""
전체 feature/label 계산에 쓸 타겟 목록을 만들고 묶음으로 나눈다.

팀 label 표에서 생성 모델 네 개 전부로부터 기대한 개수(4 × 25 = 100)만큼
후보가 있는 타겟만 포함한다. 이것이 "공통 4,603개" 집합이다. label이 있는지는
**일부러 기준에 넣지 않는다.** sc_rmsd가 없는 타겟을 살릴지는 학습 때 정할
문제라, feature는 전부에 대해 한 번 계산해 둔다.

묶음은 정렬된 목록을 돌아가며 배정하므로, 크고 작은 시스템이 배열 작업마다
고르게 섞인다.

사용법
------
    python pipeline/make_targets.py --results .../eval_results/results_common4603_v4_filtered.csv \
        --out-dir .../Scoring/full --n-chunks 10 \
        --distill-dir .../distillation/distill_results \
        --systems-dir .../distillation/target/final/systems
"""

import argparse
import collections
import csv
import os
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="팀 label CSV (읽기 전용)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-chunks", type=int, default=10)
    ap.add_argument("--expect-candidates", type=int, default=100)
    ap.add_argument("--models", default="af3,bt2,of3,pt2")
    ap.add_argument("--distill-dir", help="주면 예측 폴더가 없는 타겟을 제외한다")
    ap.add_argument("--systems-dir", help="주면 GT 폴더가 없는 타겟을 보고한다")
    ap.add_argument("--test-n", type=int, default=2,
                    help="이 개수만큼의 타겟으로 chunk_test.txt도 만든다")
    args = ap.parse_args(argv)

    want = set(args.models.split(","))
    n_rows = collections.Counter()
    models = collections.defaultdict(set)
    with open(args.results, newline="") as fh:
        for r in csv.DictReader(fh):
            n_rows[r["system_id"]] += 1
            models[r["system_id"]].add(r["model"])

    targets = sorted(t for t, n in n_rows.items()
                     if n == args.expect_candidates and models[t] == want)
    print("label table: %d targets; with exactly %d candidates from %s: %d"
          % (len(n_rows), args.expect_candidates, sorted(want), len(targets)))

    if args.distill_dir:
        missing = [t for t in targets if not os.path.isdir(os.path.join(args.distill_dir, t))]
        if missing:
            print("no prediction folder -> dropped: %d  e.g. %s" % (len(missing), missing[:3]))
        targets = [t for t in targets if t not in set(missing)]
    if args.systems_dir:
        nogt = [t for t in targets if not os.path.isdir(os.path.join(args.systems_dir, t))]
        print("no GT folder (features still computed, protein label will fail): %d%s"
              % (len(nogt), "  e.g. %s" % nogt[:3] if nogt else ""))

    os.makedirs(os.path.join(args.out_dir, "logs"), exist_ok=True)
    with open(os.path.join(args.out_dir, "targets.txt"), "w") as fh:
        fh.write("\n".join(targets) + "\n")
    chunks = [targets[i::args.n_chunks] for i in range(args.n_chunks)]
    for i, ch in enumerate(chunks):
        with open(os.path.join(args.out_dir, "chunk_%d.txt" % i), "w") as fh:
            fh.write("\n".join(ch) + "\n")
    with open(os.path.join(args.out_dir, "chunk_test.txt"), "w") as fh:
        fh.write("\n".join(targets[:args.test_n]) + "\n")

    print("wrote %d targets -> %s/targets.txt" % (len(targets), args.out_dir))
    print("chunks: %s  (+ chunk_test.txt with %d)"
          % (" ".join(str(len(c)) for c in chunks), min(args.test_n, len(targets))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
