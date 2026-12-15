"""모델이 내놓아야 하는 것의 규격 — `predictions.parquet`.

계열마다 test 셋과 지표가 다르면 **나란히 둘 수 없다.** 그래서 비교는 여기서만 한다.
각 모델은 점수만 내놓고, 분할과 채점은 analysis 가 쥔다.

    열          형            뜻
    system_id   str           표적-리간드 계. 고정 분할의 system_id 와 같은 문자열
    pose_id     str           그 계 안의 포즈. candidates_full.csv 의 candidate_id
    score       float         높을수록 좋다고 보는 점수. 눈금은 상관없다(계 안 순서만 쓴다)

규격을 좁게 잡은 이유: 모델이 확률을 내든 회귀값을 내든 순위만 같으면 지표가 같다.
눈금을 맞추라고 요구하면 계열마다 보정이 끼어들어 비교가 흐려진다.

고정 분할은 3세대가 이미 정해 둔 것을 그대로 쓴다 — dev 3,680 / test 923, dev 안
5폴드. 새로 나누지 않는다. 새로 나누면 과거 수치와 대조할 수 없다.
"""
from __future__ import annotations
import os

from pathlib import Path

import numpy as np
import pandas as pd

SF = Path(__file__).resolve().parents[2]            # Scoring_Function/

FROZEN_SPLIT_SOURCE = (SF / "XGBoost_based/out/eval/25_run_evaluate/system_eval.csv")
DISTILL_ROOT = Path(os.environ.get("SF_DISTILL_ROOT", "/__unset_SF_DISTILL_ROOT__"))
TEAM_LABELS_SOURCE = DISTILL_ROOT / "eval_results/results_common4603_v4.csv"
CANDIDATES_SOURCE = SF / "shared/full/candidates_full.csv"

PRED_COLUMNS = {"system_id": "object", "pose_id": "object", "score": "float"}
NEAR_NATIVE_A = 2.0


class ContractError(ValueError):
    pass


def validate_predictions(df, name="predictions"):
    """규격을 지켰는지 본다. 어기면 조용히 넘어가지 않고 멈춘다."""
    missing = [c for c in PRED_COLUMNS if c not in df.columns]
    if missing:
        raise ContractError("%s: 열이 없다 %s (필요: %s)"
                            % (name, missing, list(PRED_COLUMNS)))
    if df["score"].isna().all():
        raise ContractError("%s: score 가 전부 비었다" % name)
    dup = df.duplicated(["system_id", "pose_id"]).sum()
    if dup:
        raise ContractError("%s: (system_id, pose_id) 가 %d건 겹친다" % (name, dup))
    n_sys = df["system_id"].nunique()
    per = df.groupby("system_id").size()
    return {"name": name, "rows": int(len(df)), "systems": int(n_sys),
            "poses_per_system_min": int(per.min()), "poses_per_system_max": int(per.max()),
            "score_na": int(df["score"].isna().sum())}


def load_frozen_split(path=None):
    """고정 분할. system_id · split(dev/test) · cv_fold(-1=test, 0~4=dev) · eligible."""
    p = Path(path or FROZEN_SPLIT_SOURCE)
    if not p.exists():
        raise ContractError("고정 분할 원본이 없다: %s" % p)
    d = pd.read_csv(p, usecols=["system_id", "split", "cv_fold", "category", "eligible",
                                "n_pose", "n_label", "n_near_native"])
    return d


def load_labels(missing="ligand_rmsd", team_labels=None, candidates=None):
    """포즈별 정답 거리 y_raw (Å, 낮을수록 좋음).

    **eval_core.load() 와 같은 원본·같은 결측 규칙을 쓴다.** 다른 원본을 쓰면 자가
    달라져 과거 수치와 대조할 수 없다.

        원본   팀 v4 의 sc_rmsd (system_id · model · seed · sample 로 짝지음)
        결측   missing='ligand_rmsd' 이면 팀의 Hungarian ligand_rmsd 로 채운다
               (팀 성공률·oracle 수치의 관례이자 기본값).
               missing='exclude' 이면 비운 채 둔다 — 채점에서 빠진다.

    candidates_full.csv 는 candidate_id 를 (model, seed, sample) 로 푸는 데만 쓴다."""
    tl = Path(team_labels or TEAM_LABELS_SOURCE)
    cd = Path(candidates or CANDIDATES_SOURCE)
    for p in (tl, cd):
        if not p.exists():
            raise ContractError("라벨 원본이 없다: %s" % p)

    key = ["system_id", "model", "seed", "sample"]
    team = pd.read_csv(tl, usecols=key + ["sc_rmsd", "ligand_rmsd"])
    cand = pd.read_csv(cd, usecols=["candidate_id", "target_id", "model", "seed", "sample"])
    cand = cand.rename(columns={"candidate_id": "pose_id", "target_id": "system_id"})

    d = cand.merge(team, on=key, how="left")
    d["y_raw"] = d["sc_rmsd"]
    d["y_source"] = np.where(d["sc_rmsd"].notna(), "sc_rmsd", "")
    if missing == "ligand_rmsd":
        fill = d["sc_rmsd"].isna() & d["ligand_rmsd"].notna()
        d.loc[fill, "y_raw"] = d.loc[fill, "ligand_rmsd"]
        d.loc[fill, "y_source"] = "ligand_rmsd"
    elif missing != "exclude":
        raise ContractError("missing 은 'ligand_rmsd' 또는 'exclude' 여야 한다: %r" % missing)
    return d[["system_id", "pose_id", "y_raw", "y_source"]]
