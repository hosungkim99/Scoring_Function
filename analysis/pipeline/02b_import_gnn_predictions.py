#!/usr/bin/env python3
"""GNN 이 낸 포즈별 점수를 규격(`predictions.parquet`)으로 옮긴다.

GNN 쪽은 `out/evaluate_ranking*/{split}_predictions_{실험}.csv` 를 남긴다.

    system_id, pose_id, pred_score, pred_rank, sc_rmsd

규격과 다른 점이 두 가지다.

1. 점수 열 이름이 `pred_score` 다. 이름만 바꾸면 된다 — 둘 다 **클수록 좋다**.
2. `pose_id` 가 `계|모델|시드|샘플` 꼴이라 `candidates_full.csv` 의 `candidate_id`
   와 글자가 다르다. 문자열을 파싱하지 않고, GNN 분할 CSV 가 이미 들고 있는
   `model · seed · sample` 열로 짝지어 `candidate_id` 를 얻는다.
   (`contract.load_labels()` 가 쓰는 짝짓기 키와 같다.)

**고정 분할로 돌린 것만 받는다.** GNN 이 자기 분할로 돈 예측은 test 셋이 달라
한 축에 올릴 수 없다. `--split-csv` 가 가리키는 분할과 예측의 계 집합이 어긋나면
멈춘다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

SELF = Path(__file__).resolve().parents[1]          # analysis/
SF = SELF.parent                                    # Scoring_Function/
sys.path.insert(0, str(SELF / "src"))

import contract                                     # noqa: E402

GNN = SF / "GNN_based"
JOIN_KEY = ["system_id", "model", "seed", "sample"]


def load_candidate_map(split_csv, candidates):
    """GNN 의 pose_id -> candidates_full 의 candidate_id."""
    sp = pd.read_csv(split_csv, usecols=["pose_id", "system_id", "model", "seed", "sample"])
    ca = pd.read_csv(candidates, usecols=["candidate_id", "target_id", "model", "seed", "sample"])
    ca = ca.rename(columns={"target_id": "system_id"})
    m = sp.merge(ca, on=JOIN_KEY, how="left")
    miss = int(m["candidate_id"].isna().sum())
    if miss:
        raise SystemExit("candidate_id 를 못 찾은 포즈 %d개. 두 표의 키가 어긋난다." % miss)
    dup = int(m["candidate_id"].duplicated().sum())
    if dup:
        raise SystemExit("candidate_id 가 %d개 겹친다. 짝짓기가 1:1 이 아니다." % dup)
    return m.set_index("pose_id")["candidate_id"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", type=Path, default=GNN / "out/evaluate_ranking_frozen",
                    help="GNN 의 evaluate_ranking 산출물 폴더")
    ap.add_argument("--split", default="test", choices=("test", "val"))
    ap.add_argument("--experiments", nargs="*", default=None,
                    help="가져올 실험 이름. 기본은 out/train_gnn/ 에 학습 기록이 "
                         "있는 것만 — 평가가 같이 덤프하는 기준선은 받지 않는다")
    ap.add_argument("--train-dir", type=Path, default=GNN / "out/train_gnn",
                    help="학습된 실험을 가리는 데 쓴다")
    ap.add_argument("--split-csv", type=Path,
                    default=GNN / "out/prepare_splits_frozen/test.csv")
    ap.add_argument("--candidates", type=Path, default=contract.CANDIDATES_SOURCE)
    # 03번 채점기는 **파일 이름(stem)** 을 방법 이름으로 쓴다. 그래서 이름에
    # 공백을 두면 파일 이름에도 공백이 들어간다. 밑줄로 간다.
    ap.add_argument("--prefix", default="gnn_", help="방법 이름 앞에 붙일 말")
    ap.add_argument("--out", type=Path, default=SELF / "out" / "predictions")
    a = ap.parse_args(argv)

    if not a.eval_dir.is_dir():
        raise SystemExit("없음: %s — GNN 쪽 평가를 먼저 돌린다." % a.eval_dir)

    files = sorted(a.eval_dir.glob(f"{a.split}_predictions_*.csv"))
    pre = len(f"{a.split}_predictions_")
    if a.experiments:
        want = {f"{a.split}_predictions_{e}.csv" for e in a.experiments}
        got = {f.name for f in files}
        for w in sorted(want - got):
            raise SystemExit("없음: %s" % (a.eval_dir / w))
        files = [f for f in files if f.name in want]
    else:
        # evaluate_ranking.py 는 GNN 말고 기준선·생성기 예측도 같은 이름 꼴로
        # 덤프한다. 그것까지 'gnn ...' 으로 들이면 계열을 잘못 붙이는 셈이다.
        # 학습 기록이 있는 실험만 받는다.
        trained = {d.name for d in a.train_dir.iterdir() if d.is_dir()} \
            if a.train_dir.is_dir() else set()
        skipped = [f.name[pre:-len(".csv")] for f in files
                   if f.name[pre:-len(".csv")] not in trained]
        files = [f for f in files if f.name[pre:-len(".csv")] in trained]
        if skipped:
            print("  건너뜀 %d개 — out/train_gnn 에 학습 기록이 없다 "
                  "(기준선·생성기 예측): %s%s"
                  % (len(skipped), ", ".join(sorted(skipped)[:5]),
                     " ..." if len(skipped) > 5 else ""))
    if not files:
        raise SystemExit("가져올 예측이 없다: %s" % a.eval_dir)

    cmap = load_candidate_map(a.split_csv, a.candidates)
    split_systems = set(pd.read_csv(a.split_csv, usecols=["system_id"])["system_id"])
    a.out.mkdir(parents=True, exist_ok=True)
    print("  분할 %s — 계 %d" % (a.split_csv, len(split_systems)))

    written = []
    for f in files:
        exp = f.name[pre:-len(".csv")]
        d = pd.read_csv(f, usecols=["system_id", "pose_id", "pred_score"])
        extra = set(d["system_id"]) - split_systems
        if extra:
            raise SystemExit(
                "%s 의 계 %d개가 분할에 없다. 고정 분할로 돌린 예측이 아니다."
                % (f.name, len(extra)))
        d["pose_id"] = d["pose_id"].map(cmap)
        miss = int(d["pose_id"].isna().sum())
        if miss:
            raise SystemExit("%s: pose_id 를 못 옮긴 행 %d개" % (f.name, miss))
        d = d.rename(columns={"pred_score": "score"})[["system_id", "pose_id", "score"]]
        contract.validate_predictions(d, name=exp)

        name = (a.prefix + exp).strip()
        if " " in name or "/" in name:
            raise SystemExit("방법 이름에 공백이나 / 를 둘 수 없다: %r "
                             "(03번이 파일 이름을 그대로 방법 이름으로 쓴다)" % name)
        p = a.out / ("%s.parquet" % name)
        d.to_parquet(p, index=False)
        meta = {"name": name, "source": str(f), "rows": len(d),
                "systems": int(d["system_id"].nunique()),
                "split_csv": str(a.split_csv), "score_column": "pred_score",
                "higher_is_better": True}
        p.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
        print("  %-28s 행 %7d · 계 %4d  ->  %s" % (name, len(d), meta["systems"], p.name))
        written.append(name)

    print("  가져온 방법 %d개" % len(written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
