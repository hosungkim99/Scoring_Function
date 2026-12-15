#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
포켓 feature. 단백질만 보고 찾은 결합부위에 리간드가 들어가 있는지 잰다.

왜 필요한가
-----------
기존 feature는 세 출처뿐이었다 -- 도구의 자기 신고(confidence), 후보끼리의
비교(합의도), 구조 하나의 성질(기하·물리). 앞의 둘은 **모두가 같은 실수를 하면
같이 틀린다**. 실제로 한 모델만 정답을 맞히는 구간(model_specific 418개)에서
합의도 단일 지표의 성공률은 0.055로 **무작위(0.120)보다 낮았다**.

포켓은 **후보의 리간드 배치를 전혀 보지 않고** 단백질 구조만으로 결합부위를
찾는다. 그래서 후보들이 전부 틀려도 값이 흔들리지 않는 유일한 계열이다.

어떻게 재는가
-------------
P2Rank는 포켓마다 **잔기 목록**(`A_150 A_30 ...`)을 준다. 좌표가 아니라 잔기
번호이므로 **구조를 중첩할 필요가 없다**. 각 후보는 자기 리간드가 닿는 잔기
집합을 구해 포켓의 잔기 집합과 겹쳐 보기만 하면 된다.

대표 구조는 **medoid**(나머지 후보들과 평균적으로 가장 가까운 후보)를 쓴다.
합의도 계산에서 나오는 값이므로 이 단계는 **합의도 뒤에 와야 한다**. 같은
타겟의 후보들은 단백질 접힘이 거의 같아 어느 것을 골라도 포켓이 비슷하지만,
재현 가능하도록 기준을 하나로 고정한다.

내보내는 5개
------------
  pocket_top_overlap    접촉 잔기 중 1순위 포켓에 속한 비율
  pocket_best_overlap   가장 많이 겹치는 포켓과의 겹침 비율
  pocket_best_rank      그 포켓의 순위 (1이면 P2Rank가 1순위로 꼽은 곳)
  pocket_best_score     그 포켓의 P2Rank 점수
  pocket_jaccard_top    접촉 잔기 집합과 1순위 포켓 잔기 집합의 Jaccard

전부 연속값이다. "포켓 안이냐 아니냐"(0/1)로 두면 대부분의 후보가 통과해
순위를 가르지 못한다.

실패해도 같은 컬럼을 빈 값으로 낸다. 이유는 pocket_skip_reason에 적는다.
후보가 조용히 빠지면 비교가 깨지기 때문이다.

사용법
------
    python 7_pocket.py --candidates full/cand/<타겟>.csv \\
        --consensus full/cons/<타겟>.csv -o full/pock/<타겟>.csv
"""

from __future__ import annotations
import os

import argparse
import csv
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np


def _load(mod_name, file_name):
    """단계 번호로 시작하는 파일은 `import 1_...`이 문법 오류라 그냥 가져올 수
    없다. 파일 경로로 직접 읽어 모듈로 만든다."""
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(
        mod_name, Path(__file__).resolve().parent / file_name)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


PRANK = os.environ.get("SF_P2RANK_BIN", "/__unset_SF_P2RANK_BIN__")

# 스키마 고정. 계산 여부와 무관하게 늘 같은 컬럼을 같은 순서로 낸다.
OUT_COLS = ["candidate_id", "target_id", "model", "seed", "sample",
            "pocket_top_overlap", "pocket_best_overlap", "pocket_best_rank",
            "pocket_best_score", "pocket_jaccard_top",
            "pocket_n_contacts", "pocket_n_pockets", "pocket_skip_reason"]
FEATS = ["pocket_top_overlap", "pocket_best_overlap", "pocket_best_rank",
         "pocket_best_score", "pocket_jaccard_top"]


# --------------------------------------------------------------------------
# P2Rank
# --------------------------------------------------------------------------

def run_prank(cif_path, out_dir, prank=PRANK, threads=1, timeout=1800):
    """대표 구조 하나에 P2Rank를 돌리고 포켓 목록을 돌려준다.

    [(rank, score, probability, 잔기집합), ...] 를 순위 순으로 낸다.
    잔기는 P2Rank 표기 그대로 "체인_번호"(예: A_150) 문자열이다.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(prank), "predict", "-f", str(cif_path), "-o", str(out_dir),
           "-threads", str(threads)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError("prank exit=%d: %s" % (r.returncode,
                                                  (r.stderr or r.stdout)[-400:]))
    # 출력 이름은 <입력 파일 이름>_predictions.csv 다. 후보 파일이 전부
    # model.cif라 같은 폴더에 섞으면 덮어쓴다. 타겟마다 폴더를 따로 쓴다.
    hits = sorted(out_dir.glob("*_predictions.csv"))
    if not hits:
        raise RuntimeError("predictions.csv 없음: %s" % out_dir)

    pockets = []
    with hits[0].open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, skipinitialspace=True):
            row = {k.strip(): (v.strip() if isinstance(v, str) else v)
                   for k, v in row.items() if k}
            res = {x for x in row.get("residue_ids", "").split() if x}
            if not res:
                continue
            pockets.append((int(float(row["rank"])), float(row["score"]),
                            float(row.get("probability") or "nan"), res))
    pockets.sort(key=lambda t: t[0])
    return pockets


# --------------------------------------------------------------------------
# 후보의 접촉 잔기
# --------------------------------------------------------------------------

def read_residues(path):
    """6_structure_features.py가 낸 접촉 잔기 파일을 읽는다.

    구조 파일을 여기서 다시 읽지 않는 이유는 공유 저장소 읽기가 이 파이프라인의
    상한이기 때문이다(분당 약 20타겟). 접촉 잔기는 이미 계산돼 있고, 전체 원자
    4.0 A 기준이라 CA 기준보다 정확하다.
    """
    out = {}
    with open(path, encoding="utf-8") as fh:
        next(fh, None)                       # 머리글
        for line in fh:
            cid, _, res = line.rstrip("\n").partition("\t")
            out[cid] = {x for x in res.split() if x}
    return out


# --------------------------------------------------------------------------

def features(contacts, pockets):
    """접촉 잔기 집합과 포켓 목록에서 5개 값을 만든다."""
    top = pockets[0]
    nc = len(contacts)
    inter_top = len(contacts & top[3])
    best = max(pockets, key=lambda p: len(contacts & p[3]))
    return {
        "pocket_top_overlap": inter_top / nc,
        "pocket_best_overlap": len(contacts & best[3]) / nc,
        "pocket_best_rank": float(best[0]),
        "pocket_best_score": best[1],
        "pocket_jaccard_top": inter_top / len(contacts | top[3]),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--consensus", type=Path,
                    help="medoid를 찾는 데 쓴다. 없으면 첫 후보를 대표로 쓴다")
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--prank", default=PRANK)
    ap.add_argument("--residues", type=Path, required=True,
                    help="6_structure_features.py가 낸 접촉 잔기 파일 "
                         "(<struct out>.residues.tsv)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tmp", type=Path,
                    help="P2Rank 출력 폴더. 비우면 출력 파일 옆에 만들고 지운다. "
                         "시스템 임시 폴더는 쓰지 않는다 -- 생성·삭제는 작업 영역 "
                         "안에서만 이루어져야 한다")
    ap.add_argument("--keep-prank", action="store_true",
                    help="P2Rank 출력을 지우지 않고 남긴다(확인용)")
    ap.add_argument("--report", type=Path)
    args = ap.parse_args(argv)

    t0 = time.time()
    with args.candidates.open(encoding="utf-8", newline="") as fh:
        cands = list(csv.DictReader(fh))
    if not cands:
        print("빈 입력: %s" % args.candidates, file=sys.stderr)
        return 1
    target = cands[0]["target_id"]

    # 대표 구조. 합의도가 있으면 medoid, 없으면 첫 후보.
    rep, how = cands[0], "first"
    if args.consensus and args.consensus.is_file():
        with args.consensus.open(encoding="utf-8", newline="") as fh:
            med = {r["candidate_id"] for r in csv.DictReader(fh)
                   if str(r.get("cons_is_medoid", "")).strip().lower()
                   in ("true", "1")}
        for c in cands:
            if c["candidate_id"] in med:
                rep, how = c, "medoid"
                break

    # 임시 폴더는 출력 파일 옆에 만든다. 시스템 /tmp를 쓰지 않는 이유는 생성과
    # 삭제가 작업 영역 안에서만 이루어져야 하기 때문이다. 타겟마다 따로 두는
    # 이유는 후보 파일이 전부 model.cif라 한 폴더에 섞으면 덮어쓰기 때문이다.
    try:
        res_map = read_residues(args.residues)
    except Exception as e:                      # noqa: BLE001
        print("접촉 잔기 파일을 읽을 수 없다: %s" % e, file=sys.stderr)
        return 1

    tmp_root = Path(args.tmp) if args.tmp else args.out.parent / "_prank_tmp"
    tmp = tmp_root / target
    pockets, err = [], ""
    try:
        pockets = run_prank(rep["cif_path"], tmp, args.prank, args.threads)
    except Exception as e:                      # noqa: BLE001 - 사유를 남기고 계속
        err = "prank: %s" % str(e)[:200]
    finally:
        # 자기 타겟 폴더만 지운다. 부모를 지우면 병렬로 도는 다른 타겟이 날아간다
        if not args.keep_prank:
            shutil.rmtree(tmp, ignore_errors=True)

    rows, n_ok = [], 0
    for c in cands:
        row = OrderedDict((k, "") for k in OUT_COLS)
        for k in ("candidate_id", "target_id", "model", "seed", "sample"):
            row[k] = c.get(k, "")
        row["pocket_n_pockets"] = len(pockets)
        if err:
            row["pocket_skip_reason"] = err
        else:
            con = res_map.get(c["candidate_id"])
            if con is None:
                row["pocket_skip_reason"] = "no_residue_row"
            elif not con:
                row["pocket_n_contacts"] = 0
                row["pocket_skip_reason"] = "no_contacts"
            elif not pockets:
                row["pocket_n_contacts"] = len(con)
                row["pocket_skip_reason"] = "no_pockets"
            else:
                row["pocket_n_contacts"] = len(con)
                row.update(features(con, pockets))
                n_ok += 1
        rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=OUT_COLS)
        w.writeheader()
        w.writerows(rows)

    dt = time.time() - t0
    print("%s: 후보 %d개, 포켓 %d개, 계산 성공 %d개, 대표=%s(%s), %.1fs"
          % (target, len(cands), len(pockets), n_ok,
             rep["candidate_id"], how, dt))
    if err:
        print("  skip: %s" % err, file=sys.stderr)

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({
            "target_id": target, "n_candidates": len(cands),
            "n_pockets": len(pockets), "n_ok": n_ok,
            "representative": rep["candidate_id"], "rep_source": how,
            "residues_file": str(args.residues),
            "pocket_ranks": [p[0] for p in pockets],
            "pocket_scores": [p[1] for p in pockets],
            "pocket_sizes": [len(p[3]) for p in pockets],
            "error": err, "seconds": round(dt, 2),
        }, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if not err else 1


if __name__ == "__main__":
    raise SystemExit(main())
