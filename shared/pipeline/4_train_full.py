#!/usr/bin/env python3
"""
생성된 단백질-리간드 구조를 타겟 안에서 순위 매기는 선형 scoring function
S(X) = w · f(X)의 전체 규모 학습과 평가.

방법은 train_pilot.py와 같고, 후보 46만 개를 다루도록 다시 썼다.

  * 타겟별 반복문을 전부 희소 행렬의 군집 합으로 바꿨다. 중심화, 순위 매기기,
    타겟별 지표가 모두 행렬 연산으로 처리된다.
  * 난이도 구간 재가중을 하지 않는다. 4,603개 타겟이 곧 모집단이다.
  * bootstrap은 타겟을 직접 재추출한다(모든 방법에 같은 재추출을 적용).
  * 소수 feature 모델("ridge top-k")에서 k개 feature는 **각 학습 fold 안에서만**
    타겟 내 Spearman으로 고른다. 전체 데이터로 고른 뒤 교차검증하면, 평가에 쓸
    타겟이 어떤 feature를 쓸지 결정하는 데 참여하게 된다.

목적이 타겟 안에서의 순위이므로, 학습 전에 feature와 label을 타겟별로
중심화한다. 타겟마다 더해지는 상수는 순위를 바꾸지 않는다.

분할: PLINDER의 pli_unique_qcov 클러스터 단위로 나눈다(md5(seed:cluster) 순서로
가장 가벼운 fold에 배치). 어느 기계에서도 같은 분할이 나오고 모든 방법이 같은
분할을 쓰므로, 타겟별 결과를 짝지어 비교할 수 있다.

Label
  리간드  : 팀 v4 sc_rmsd (낮을수록 좋음). 이 값이 없는 경우 -- 타겟의 약 12%로,
            당·글리칸처럼 여러 성분이 붙은 리간드를 생성 모델 네 개가 모두 하나의
            잔기로 뭉쳐 출력해 OpenStructure가 리간드로 인식하지 못하는 경우다 --
            기본값은 팀의 Hungarian 매칭 ligand_rmsd로 채운다. 팀의 성공률·oracle
            수치가 쓰는 관례와 같다. --missing exclude를 주면 그 타겟들을 통째로
            빼는데, 민감도 확인용이다.
  단백질  : score_vs_gt.py가 계산한 전역 CA lDDT (높을수록 좋음).

정답 구조에서 나온 값은 feature 행렬에 절대 들어가지 않는다. 코드에서 검사한다.

사용법 (서버의 Scoring/ 에서)
-----------------------------
    python pipeline/4_train_full.py --track ligand --physics /dev/null \
        --save-model out/models/model_ligand_20.json --save-k 20 --out out/final
    python pipeline/4_train_full.py --track ligand --missing exclude
    python pipeline/4_train_full.py --track protein
    python pipeline/4_train_full.py --track ligand --max-targets 500   # 시간 측정
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# 평가 장비와 모델별 적합은 2026-12 에 폴더가 나뉘었다. 경로 등록은 여기 한 곳에서만
# 한다. 어느 하나라도 없으면 import 에서 바로 멈추므로, 조용히 다른 코드가 돌 일은 없다.
_SHARED = Path(__file__).resolve().parents[1]          # Scoring_Function/shared
_SF = _SHARED.parent                                    # Scoring_Function
for _p in (_SHARED / "src",
           _SF / "Linear_based" / "src",
           _SF / "XGBoost_based" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_core import (DIST, ROOT, T0, Groups, WithinTarget, baselines, bootstrap,
                       calibrate_conf, dump_worst, evaluate, expected_random,
                       expected_random_subset, feature_blocks, feature_group,
                       load, log, make_folds, perm_report, reg_target, run_perm,
                       select_decorrelated, summarise, within_corr)
from linear_fit import fit_linear_fold, ridge_coef
from xgb_fit import fit_xgb_fold


def cv_scores(df, feats, kind, args, folds, rng, record=None, calib=None,
              perm_blocks=None, perm_repeats=0, perm_out=None):
    """각 fold에서 학습에 쓰이지 않은 행에 대한 점수. kind는 ('ridge', alpha) |
    ('topk', k, alpha) | ('dtopk', k, alpha) | ('pairwise', C). record를 주면
    fold마다 고른 feature 목록을 담아 돌려준다."""
    X = df[feats].values.astype(float)
    tid = df["target_id"].values
    calib = calib if calib is not None else args.conf_calib
    models = df["model"].values if "model" in df.columns else None
    y_raw = df["y_raw"].values
    y_reg = reg_target(y_raw, args.track)
    y_good = -y_raw if args.track == "ligand" else y_raw.astype(float)
    margin = 0.5 if args.track == "ligand" else 0.01

    oof = np.full(len(df), np.nan)
    coefs = []
    for k in range(args.folds):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        gtr, gte = Groups(tid[tr]), Groups(tid[te])
        # 도구별 보정을 먼저 한다. 매핑은 이 fold의 학습분에서만 적합한다.
        Xc = (X if calib == "none" or models is None
              else calibrate_conf(X, feats, models, tr, calib, y_raw))
        tf = WithinTarget().fit(Xc[tr], gtr)
        Xtr, Xte = tf.transform(Xc[tr], gtr), tf.transform(Xc[te], gte)
        if kind[0] == "xgb":
            oof[te], imp, predict, Xb = fit_xgb_fold(
                kind, Xc, Xtr, Xte, tr, te, gtr, gte, y_good, y_reg, feats, args)
            coefs.append(imp)
            run_perm(Xb, gte, te, predict, perm_blocks, perm_repeats, perm_out,
                     args.seed + 101 * k, len(df))
            continue

        oof[te], full_w, cols, w = fit_linear_fold(
            kind, Xtr, Xte, y_good[tr], y_reg[tr], gtr, feats, args, rng, k,
            margin, record)
        run_perm(Xte, gte, te, lambda M: M[:, cols] @ w,
                 perm_blocks, perm_repeats, perm_out,
                 args.seed + 101 * k, len(df))
        coefs.append(full_w)
    return oof, np.mean(coefs, axis=0)


# --------------------------------------------------------------------------
# 메인
# --------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", choices=["ligand", "protein"], default="ligand")
    ap.add_argument("--missing", choices=["ligand_rmsd", "exclude"],
                    default="ligand_rmsd",
                    help="리간드 트랙에서 sc_rmsd가 없는 행의 처리. 팀의 ligand_rmsd로 "
                         "채우거나(팀 문서의 관례이자 여기 기본값), 해당 타겟을 "
                         "통째로 뺀다")
    ap.add_argument("--candidates", type=Path, default=ROOT / "full/candidates_full.csv")
    ap.add_argument("--consensus", type=Path,
                    default=ROOT / "full/consensus2_full.csv",
                    help="2026-10-06 개편 뒤 기본값은 contact-lDDT가 포함된 "
                         "consensus2_full.csv다. 예전 결과를 재현하려면 "
                         "consensus_full.csv를 직접 지정할 것")
    ap.add_argument("--labels", type=Path, default=ROOT / "full/labels_full.csv")
    ap.add_argument("--pocket", type=Path, default=ROOT / "full/pocket_full.csv",
                    help="P2Rank 포켓 feature. 없으면 건너뛴다")
    ap.add_argument("--physics", type=Path, default=ROOT / "full/structure_full.csv",
                    help="physics_features.py 출력. 파일이 없으면 무시한다")
    ap.add_argument("--team-labels", type=Path,
                    default=DIST / "eval_results/results_common4603_v4.csv")
    ap.add_argument("--plinder-full", type=Path,
                    default=DIST / "target/final/selected_5k_full.parquet")
    ap.add_argument("--target-master", type=Path,
                    default=DIST / "analysis/data/target_master.csv",
                    help="팀 테이블(읽기 전용). performance_group별 집계에 쓴다")
    ap.add_argument("--out", type=Path, default=None,
                    help="기본값: <스크립트 폴더>/out/full_train/<트랙>_<결측처리>")
    ap.add_argument("--model-indicators", choices=["none", "pt2", "all"],
                    default="none",
                    help="생성 도구 표시(is_af3/is_bt2/is_of3/is_pt2)를 feature로 "
                         "쓸지. 기본은 쓰지 않는다 -- 기여가 +0.001로 없는 것과 "
                         "같은데 '후보 집합 구성에 의존하지 않는다'는 정의와 "
                         "부딪힌다. 컬럼 자체는 늘 만든다(pt2 기준선이 쓴다)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--min-candidates", type=int, default=10)
    ap.add_argument("--max-missing", type=float, default=0.3)
    ap.add_argument("--pairs-per-target", type=int, default=150)
    ap.add_argument("--topk", default="1,3,10,30",
                    help="상관 순으로만 고를 때 쓸 feature 개수")
    ap.add_argument("--dtopk", default="3,5,10,20,40",
                    help="중복을 제거하며 고를 때 쓸 feature 개수")
    ap.add_argument("--max-corr", type=float, default=0.9,
                    help="이미 고른 feature와의 |상관|이 이 값을 넘으면 건너뛴다")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--save-model", type=Path, default=None,
                    help="최종 가중치와 정규화 상수를 여기에 JSON으로 저장한다. "
                         "score_candidates.py가 읽는다")
    ap.add_argument("--final-alpha", type=float, default=100.0)
    ap.add_argument("--save-select", choices=["decorr", "all"], default="decorr",
                    help="저장할 모델이 쓸 feature. 중복 제거 상위 --save-k개(기본) "
                         "또는 전체")
    ap.add_argument("--save-k", type=int, default=20)
    ap.add_argument("--holdout", type=float, default=0.0,
                    help="이 비율만큼 클러스터를 최종 검증용으로 떼어 둔다. "
                         "떼어낸 몫은 feature 선별·분할·학습 어디에도 쓰이지 "
                         "않고 마지막에 한 번만 채점한다 (예: 0.2)")
    ap.add_argument("--max-targets", type=int, default=0,
                    help="이 개수만큼의 타겟만 쓴다 (시간 측정·동작 확인용)")
    ap.add_argument("--seed", type=int, default=20260922)
    ap.add_argument("--perm-importance", action="store_true",
                    help="묶음 단위 순열 중요도. 묶음을 타겟 안에서 섞고 "
                         "success/regret이 얼마나 떨어지는지 잰다")
    ap.add_argument("--perm-model", choices=["xgb", "ridge"], default="xgb")
    ap.add_argument("--perm-rep", default="centred", help="xgb일 때 feature 표현")
    ap.add_argument("--perm-repeats", type=int, default=3)
    ap.add_argument("--conf-calib", choices=["none", "pct", "isotonic"],
                    default="none",
                    help="A4(2026-10-12) 도구별 보정. confidence 계열에만 적용되며 "
                         "매핑은 각 fold의 학습분에서만 적합한다")
    ap.add_argument("--calib-compare", action="store_true",
                    help="none / pct / isotonic 세 변종으로 ridge all 을 각각 돌려 "
                         "보정이 값을 하는지 비교한다")
    ap.add_argument("--topk-success", default="1,3,5,10",
                    help="상위 k개 안에 2 A 이내가 있는가(success@k)를 함께 잰다. "
                         "2026-10-07 피드백 'Top-k 로 기준 잡기'")
    ap.add_argument("--rand-topk", default="10,20",
                    help="무작위로 k개 뽑아 학습하는 기준선. decorr 선별이 "
                         "실제로 값을 하는지 보려면 이 분포가 있어야 한다")
    ap.add_argument("--rand-repeats", type=int, default=5,
                    help="무작위 k개를 몇 번 다시 뽑을지")
    ap.add_argument("--worst-n", type=int, default=60,
                    help="오답 표에 출력할 타겟 수 (CSV에는 전부 쓴다)")
    ap.add_argument("--worst-method", default="",
                    help="오답을 뽑을 방법. 비우면 ridge decorr top-20, 없으면 ridge all")
    ap.add_argument("--with-xgb", action="store_true",
                    help="xgboost 변종을 비교표에 추가한다. 평가 틀은 그대로다")
    ap.add_argument("--xgb-rep", default="centred",
                    help="feature 표현. centred | pct | 쉼표로 둘 다")
    ap.add_argument("--xgb-objective", default="rank:ndcg",
                    help="rank:ndcg | rank:pairwise | reg:squarederror")
    ap.add_argument("--xgb-rounds", type=int, default=400)
    ap.add_argument("--xgb-eta", type=float, default=0.05)
    ap.add_argument("--xgb-depth", type=int, default=5)
    ap.add_argument("--xgb-min-child", type=float, default=20.0)
    ap.add_argument("--xgb-subsample", type=float, default=0.8)
    ap.add_argument("--xgb-colsample", type=float, default=0.8)
    ap.add_argument("--xgb-lambda", type=float, default=1.0)
    ap.add_argument("--xgb-grades", type=int, default=5,
                    help="랭킹 relevance 등급 수")
    ap.add_argument("--xgb-pair-method", default="topk", choices=["topk", "mean"])
    ap.add_argument("--xgb-pairs", type=int, default=8)
    ap.add_argument("--xgb-threads", type=int, default=0, help="0이면 전부")
    ap.add_argument("--xgb-sets", action="store_true",
                    help="feature 묶음별로도 xgb를 돌린다(시간이 몇 배로 는다)")
    args = ap.parse_args(argv)
    if args.track == "protein":
        args.missing = "exclude"
    out = args.out or ROOT / "out/full_train" / ("%s_%s" % (args.track, args.missing))
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    df, hold_df, feats = load(args)
    groups = {k: [c for c in feats if feature_group(c) == k]
              for k in ["confidence", "structure", "consensus", "physics",
                        "pocket", "model"]}
    g = Groups(df["target_id"].values)
    log("track=%s missing=%s targets=%d candidates=%d features=%d %s"
        % (args.track, args.missing, g.n, len(df), len(feats),
           {k: len(v) for k, v in groups.items()}))
    if args.track == "ligand":
        log("label source: %s" % df["y_source"].value_counts().to_dict())

    folds = make_folds(df, args.folds, args.seed)
    fsz = pd.Series(folds).value_counts().sort_index()
    ftg = df.groupby(folds)["target_id"].nunique()
    log("folds (candidates/targets): %s"
        % ", ".join("%d/%d" % (fsz[k], ftg[k]) for k in fsz.index))

    at_k = tuple(int(x) for x in args.topk_success.split(",") if x.strip())
    evals = {"random (expected)": expected_random(df, g, args.track)}
    for name, s in baselines(df, args.track).items():
        evals[name] = evaluate(df, s, g, args.track, at_k)
    log("baselines done")

    coef_all = None
    oof_store = {}
    for alpha in [10.0, 100.0, 1000.0]:
        s, w = cv_scores(df, feats, ("ridge", alpha), args, folds, rng)
        evals["ridge all (alpha=%g)" % alpha] = evaluate(df, s, g, args.track, at_k)
        if alpha == 100.0:
            coef_all = w
            oof_store["ridge all (alpha=100)"] = s
    log("ridge (all features) done")
    # 묶음 단위 순열 중요도. 모델을 fold당 한 번만 학습하고, 검증분에서
    # 묶음마다 섞어 다시 예측한다. 학습 비용은 평소 실행 한 번과 같다.
    perm_oof, perm_base = {}, None
    if args.perm_importance:
        blocks = feature_blocks(feats)
        log("순열 중요도 묶음 %d개: %s"
            % (len(blocks), {k: len(v) for k, v in sorted(
                blocks.items(), key=lambda kv: -len(kv[1]))}))
        pk = (("xgb", args.perm_rep) if args.perm_model == "xgb"
              else ("ridge", 100.0))
        sp, _ = cv_scores(df, feats, pk, args, folds, rng,
                          perm_blocks=blocks, perm_repeats=args.perm_repeats,
                          perm_out=perm_oof)
        perm_base = evaluate(df, sp, g, args.track, at_k)
        log("순열 중요도 계산 끝 (%s, 묶음 %d x 반복 %d)"
            % (args.perm_model, len(blocks), args.perm_repeats))
        pi = perm_report(df, g, args, perm_oof, perm_base, blocks, at_k)
        if len(pi):
            pi.to_csv(out / "perm_importance.csv", index=False)
            print("\n순열 중요도 — 타겟 안에서 섞었을 때의 하락폭 (클수록 중요)")
            print(pi.to_string(index=False, float_format="%.4f"))
            log("순열 중요도 저장: perm_importance.csv")

    # A4 개정(2026-10-12): 보정이 실제로 값을 하는지 세 변종으로 잰다.
    if args.calib_compare:
        for cm in ("none", "pct", "isotonic"):
            if cm == args.conf_calib:
                continue
            s, _ = cv_scores(df, feats, ("ridge", 100.0), args, folds, rng, calib=cm)
            evals["ridge all (calib=%s)" % cm] = evaluate(df, s, g, args.track, at_k)
            log("calib=%s done" % cm)
    if "is_pt2" in df.columns and df["is_pt2"].to_numpy().any():
        evals["pt2만 (그 안에서 무작위)"] = expected_random_subset(
            df, g, args.track, df["is_pt2"].values > 0, "pt2")
    # 단백질 합의도(TM·GDT-TS·lDDT·단백질 군집)는 상위 20개에 하나도 없는데
    # 합의도 계산 시간의 97%를 쓴다. 빼도 1등 적중이 안 떨어지면 영구 제거하고
    # feature 계산이 30배 빨라진다. cons_rmsd_ca는 빠른 모드에서도 계산되므로
    # 제외 대상이 아니다. cons_ligcluster_* 는 리간드 쪽이라 건드리지 않는다.
    PROT_CONS = re.compile(r"^cons_(tm|gdtts|lddt)|^cons_cluster|^cons_n_clusters_target")
    prot_cons = [c for c in feats if PROT_CONS.match(c)]
    log("단백질 합의도 feature %d개: %s" % (len(prot_cons), prot_cons[:6]))

    sets = {"confidence only": groups["confidence"] + groups["model"],
            "structure only": groups["structure"] + groups["model"],
            "consensus only": groups["consensus"] + groups["model"],
            "confidence + structure": groups["confidence"] + groups["structure"] + groups["model"]}
    if groups["model"]:          # 쓸 때만. 기본값에서는 비어 있다
        sets["모델 표시 제외"] = [c for c in feats if feature_group(c) != "model"]
    if prot_cons:
        sets["단백질 합의도 제외"] = [c for c in feats if not PROT_CONS.match(c)]
    if groups["pocket"]:
        # 포켓을 넣은 이유가 곧 이 비교다. 후보들의 의견을 전혀 보지 않는
        # 유일한 계열이라, 다수가 틀린 구간에서 혼자 반대할 수 있는지가 핵심이다.
        sets["pocket only"] = groups["pocket"] + groups["model"]
        sets["consensus + pocket"] = (groups["consensus"] + groups["pocket"]
                                      + groups["model"])
        sets["all but pocket"] = [c for c in feats if feature_group(c) != "pocket"]
    if groups["physics"]:
        # 물리 feature를 넣은 이유가 곧 이 비교다. 합의도가 이미 말하는 것
        # 외에 더 보태는 게 있는가?
        sets["physics only"] = groups["physics"] + groups["model"]
        sets["consensus + physics"] = (groups["consensus"] + groups["physics"]
                                       + groups["model"])
        sets["all but physics"] = [c for c in feats if feature_group(c) != "physics"]
    for name, cols in sets.items():
        if cols:
            s, _ = cv_scores(df, cols, ("ridge", 100.0), args, folds, rng)
            evals["ridge %s (alpha=100)" % name] = evaluate(df, s, g, args.track, at_k)
    log("ridge (feature groups) done")
    chosen = {}
    for k in [int(x) for x in args.topk.split(",") if x]:
        rec = []
        s, _ = cv_scores(df, feats, ("topk", k, 100.0), args, folds, rng, record=rec)
        evals["ridge top-%d (alpha=100)" % k] = evaluate(df, s, g, args.track, at_k)
        chosen[("corr", k)] = rec
    log("ridge top-k done")
    for k in [int(x) for x in args.dtopk.split(",") if x]:
        rec = []
        s, _ = cv_scores(df, feats, ("dtopk", k, 100.0), args, folds, rng, record=rec)
        evals["ridge decorr top-%d (alpha=100)" % k] = evaluate(df, s, g, args.track, at_k)
        oof_store["ridge decorr top-%d (alpha=100)" % k] = s
        chosen[("decorr", k)] = rec
    log("ridge decorrelated top-k done (|r| <= %.2f)" % args.max_corr)
    # 무작위 k개 선별 기준선. 같은 k에 대해 서로 다른 feature 묶음을 R번 뽑아
    # 성적 분포를 낸다. decorr이 이 분포보다 확실히 위에 있어야 선별이 값을 한다.
    rand_tab = []
    for k in [int(x) for x in args.rand_topk.split(",") if x.strip()]:
        for r in range(args.rand_repeats):
            s, _ = cv_scores(df, feats, ("rtopk", k, 100.0, r), args, folds, rng)
            nm = "ridge random-%d #%d (alpha=100)" % (k, r + 1)
            evals[nm] = evaluate(df, s, g, args.track, at_k)
            rand_tab.append({"k": k, "repeat": r + 1,
                             "success": evals[nm]["success"].mean(),
                             "regret": evals[nm]["regret"].mean()})
    if rand_tab:
        rt = pd.DataFrame(rand_tab)
        log("random top-k done (%d개 조합)" % len(rt))
    s, _ = cv_scores(df, feats, ("pairwise", 0.01), args, folds, rng)
    evals["pairwise all (C=0.01)"] = evaluate(df, s, g, args.track, at_k)
    log("pairwise done")

    # xgboost. 같은 fold, 같은 지표, 같은 짝 bootstrap으로 Ridge와 나란히 둔다.
    # 'centred'는 Ridge와 입력이 완전히 같으므로 차이가 곧 모델 효과다.
    xgb_reps = [r.strip() for r in args.xgb_rep.split(",") if r.strip()]         if args.with_xgb else []
    for rp in xgb_reps:
        s, _ = cv_scores(df, feats, ("xgb", rp), args, folds, rng)
        evals["xgb all (%s)" % rp] = evaluate(df, s, g, args.track, at_k)
        oof_store["xgb all (%s)" % rp] = s
        log("xgb all (%s) done" % rp)
        if args.xgb_sets:
            for name, cols in sets.items():
                if cols:
                    s, _ = cv_scores(df, cols, ("xgb", rp), args, folds, rng)
                    evals["xgb %s (%s)" % (name, rp)] = evaluate(df, s, g, args.track, at_k)
            log("xgb (feature groups, %s) done" % rp)

    results = {k: summarise(v) for k, v in evals.items()}
    base_cols = ["regret", "median_regret", "success", "near_oracle", "spearman"]
    atk_cols = [c for c in pd.DataFrame(results).T.columns
                if c.startswith("success@")]
    table = pd.DataFrame(results).T[base_cols + sorted(
        atk_cols, key=lambda c: int(c.split("@")[1]))]
    pd.set_option("display.width", 220)
    print("\n" + table.round(3).to_string())

    primary = "ridge all (alpha=100)"
    single = ("consensus: lig SC-RMSD to others (low)" if args.track == "ligand"
              else "consensus: lDDT to others")
    pairs = [(primary, "ranking_score (raw)"), (primary, "random (expected)"),
             (primary, single), (primary, "ipTM prot-lig pair"),
             (primary, "pairwise all (C=0.01)"),
             (primary, "ridge consensus only (alpha=100)"),
             (primary, "ridge confidence only (alpha=100)")]
    name_of = {("corr", k): "ridge top-%d (alpha=100)" % k for _, k in
               [c for c in chosen if c[0] == "corr"]}
    name_of.update({("decorr", k): "ridge decorr top-%d (alpha=100)" % k for _, k in
                    [c for c in chosen if c[0] == "decorr"]})
    pairs += [(primary, nm) for nm in name_of.values()]
    pairs += [(nm, single) for nm in name_of.values()]
    pairs += [(name_of[("decorr", k)], name_of[("corr", k)])
              for kind, k in chosen if kind == "decorr" and ("corr", k) in chosen]
    pairs += [("ranking_score (raw)", "random (expected)")]
    # 2026-10-07 피드백: 실무의 하한은 무작위가 아니라 "최대 군집의 중심"이다.
    # 우리 함수가 그것보다 확실히 나은지가 핵심 질문이므로 짝비교에 넣는다.
    for bs in ("최대 군집의 중심", "최대 군집 (무작위로 가름)", "medoid 하나"):
        if bs in evals:
            pairs.append((primary, bs))
            for nm in name_of.values():
                pairs.append((nm, bs))
    # xgb가 짝비교에서 빠져 있어 지금까지 모든 xgb 주장이 점추정뿐이었다.
    for nm in ("xgb all (centred)", "xgb all (pct)"):
        if nm not in evals:
            continue
        for bs in (primary, "최대 군집의 중심", "pt2만 + ranking_score",
                   "ridge decorr top-20 (alpha=100)",
                   "ridge confidence only (alpha=100)"):
            if bs in evals and bs != nm:
                pairs.append((nm, bs))
    if "xgb all (pct)" in evals and "xgb all (centred)" in evals:
        pairs.append(("xgb all (pct)", "xgb all (centred)"))
    pairs = list(dict.fromkeys(pairs))
    for nm in ("pt2만 + ranking_score", "pt2만 (그 안에서 무작위)",
               "ridge 모델 표시 제외 (alpha=100)",
               "ridge 단백질 합의도 제외 (alpha=100)"):
        if nm in evals:
            pairs.append((primary, nm))
    if groups["pocket"]:
        pairs += [(primary, "ridge all but pocket (alpha=100)"),
                  ("ridge consensus + pocket (alpha=100)",
                   "ridge consensus only (alpha=100)"),
                  ("ridge pocket only (alpha=100)", single)]
    if groups["physics"]:
        pairs += [(primary, "ridge all but physics (alpha=100)"),
                  ("ridge consensus + physics (alpha=100)",
                   "ridge consensus only (alpha=100)"),
                  ("ridge physics only (alpha=100)", single)]
    ci, diff = bootstrap(evals, args.n_boot, args.seed, pairs)
    log("bootstrap done")
    print("\n95%% bootstrap intervals (%d resamples over targets):" % args.n_boot)
    print(ci.round(3).to_string())
    print("\nPaired differences (A - B; regret: negative = A picks better):")
    print(diff.round(3).to_string())

    # 여기서 먼저 저장한다. 아래의 구간별 집계나 보고에서 예외가 나도 비싼
    # 계산이 통째로 날아가지 않게 하기 위해서다 (2026-10-12에 두 번 겪었다).
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "results.csv")
    ci.to_csv(out / "bootstrap_ci.csv")
    diff.to_csv(out / "bootstrap_diff.csv")
    pd.concat([e.assign(method=nm) for nm, e in evals.items()]).to_csv(
        out / "per_target_all.csv", index=False)
    log("핵심 결과 먼저 저장 (results / bootstrap / per_target_all)")

    # 전체 평균은 희석된다. 후보가 전부 좋은 타겟과 전부 나쁜 타겟에서는
    # 무엇을 고르든 결과가 같기 때문이다. 아래 부분집합이 선택으로 결과가
    # 갈리는 구간이다. 단 이 구분은 정답으로 만든 것이라 이해를 돕는 렌즈일
    # 뿐, 사용자가 미리 골라낼 수 있는 것이 아니다. 새 타겟에 대한 정직한
    # 기대값은 여전히 위의 전체 표다.
    #
    subs = {}
    if "performance_group" in df.columns and df["performance_group"].notna().any():
        pg = df.groupby("target_id")["performance_group"].first()
        subs["no_easy"] = (set(pg[pg != "universally_easy"].index),
                           "every target except universally_easy")
        subs["selection_matters"] = (
            set(pg[~pg.isin(["universally_easy", "universally_hard"])].index),
            "targets whose candidates differ in accuracy AND contain a good one")
        # 구간 하나하나도 따로 잰다. 평균에 묻히는 차이를 보기 위한 것이다.
        # 특히 model_specific(한 생성 모델만 맞히는 타겟)에서는 "특정 모델만
        # 남기는" 규칙이 무너져야 정상이고, 거기서 우리 함수가 이겨야 함수의
        # 값어치가 "모델 고르기"가 아니라 "후보 판별"임이 증명된다.
        for grp in sorted(pg.dropna().unique()):
            subs["group_%s" % grp] = (set(pg[pg == grp].index),
                                      "performance_group == %s" % grp)
    sub_meta = {}
    for name, (keep, what) in subs.items():
        sub = {nm: e[e["target_id"].isin(keep)] for nm, e in evals.items()}
        n = sub[primary]["target_id"].nunique()
        if n < 50:
            continue
        tab_s = pd.DataFrame({k: summarise(v) for k, v in sub.items()}).T[
            ["regret", "median_regret", "success", "near_oracle", "spearman"]]
        ci_s, diff_s = bootstrap(sub, args.n_boot, args.seed, pairs)
        sub_meta[name] = int(n)
        print("\n=== subset '%s': %d targets -- %s" % (name, n, what))
        print(tab_s.round(3).to_string())
        print("\n95%% intervals and paired differences on this subset:")
        print(ci_s.round(3).to_string())
        print(diff_s.round(3).to_string())
        tab_s.to_csv(out / ("results_%s.csv" % name))
        ci_s.to_csv(out / ("bootstrap_ci_%s.csv" % name))
        diff_s.to_csv(out / ("bootstrap_diff_%s.csv" % name))
    if subs:
        log("subset tables written: %s" % sub_meta)

    # 구간별 집계. performance_group은 팀이 만든 타겟 구분이다. 후보들의
    # 정확도가 갈리는 타겟에서만 선택이 의미를 가지므로, 이득은 "mixed"와
    # "model_specific"에 있어야 하고 "universally_easy"(아무거나 맞음)와
    # "universally_hard"(무엇도 안 맞음)에서는 0에 가까워야 정상이다.
    shown = [primary, "pt2만 + ranking_score", "pt2만 (그 안에서 무작위)",
             "ridge 모델 표시 제외 (alpha=100)",
             "ridge 단백질 합의도 제외 (alpha=100)",
             "ridge physics only (alpha=100)",
             "ridge consensus + physics (alpha=100)",
             "ridge consensus only (alpha=100)",
             "ridge physics only (alpha=100)",
             "ridge pocket only (alpha=100)",
             "ridge confidence only (alpha=100)",
             "xgb all (centred)", "xgb all (pct)",
             single, "ranking_score (raw)", "random (expected)", "oracle"]
    # 중복이 있으면 (method, group) 쌍이 겹쳐 아래 pivot이 터진다.
    # 2026-10-12: "ridge physics only"가 두 번 적혀 있었고, 물리 feature가 실제로
    # 들어온 실행에서 처음 터졌다(그 전에는 --physics /dev/null 이라 가드에 걸렸다).
    shown = list(dict.fromkeys(shown))
    by_group = {}
    for key in ("ligand_class", "performance_group"):
        if key not in df.columns or df[key].isna().all():
            continue
        lut = df.groupby("target_id")[key].first()
        rows = []
        for nm in shown:
            if nm in evals:
                e = evals[nm].assign(**{key: lambda d: d.target_id.map(lut)})
                for c, sub in e.groupby(key):
                    rows.append({"method": nm, key: c, "n_targets": len(sub),
                                 "success": sub["success"].mean(),
                                 "regret": sub["regret"].mean()})
        tab = pd.DataFrame(rows)
        if not len(tab):
            continue
        by_group[key] = tab
        mets = ["success", "regret"] if args.track == "ligand" else ["regret"]
        for metric in mets:
            piv = tab.pivot(index=key, columns="method", values=metric)
            piv.insert(0, "n_targets", tab.groupby(key)["n_targets"].first())
            print("\nPer %s (%s):" % (key, metric))
            print(piv.round(3).to_string())
    by_class = by_group.get("ligand_class", pd.DataFrame())

    # 상위 k개 선택에서 fold마다 어떤 feature가 몇 번 뽑혔는지
    freq = []
    for (kind, k), rec in chosen.items():
        for f, n in pd.Series([x for fold in rec for x in fold]).value_counts().items():
            freq.append({"selection": kind, "k": k, "feature": f,
                         "folds_chosen": int(n), "group": feature_group(f)})
    freq = pd.DataFrame(freq)
    if len(freq):
        for kind, k in sorted(chosen, key=lambda t: (t[0], t[1])):
            if k <= 10 or kind == "decorr":
                print("\n%s top-%d features (folds chosen / %d):" % (kind, k, args.folds))
                print(freq[(freq.k == k) & (freq.selection == kind)].to_string(index=False))

    # 전체 데이터 기준 단변량 상관 (보고용. 선택은 학습 fold 안에서 했다)
    Xall = WithinTarget().fit(df[feats].values.astype(float), g).transform(
        df[feats].values.astype(float), g)
    good = -df["y_raw"].values if args.track == "ligand" else df["y_raw"].values
    r = within_corr(Xall, good, g)
    uni = pd.DataFrame({"feature": feats,
                        "spearman_all_targets": np.nansum(r, axis=0) / r.shape[0],
                        "spearman_varying_targets": np.nanmean(r, axis=0),
                        "n_targets_varying": np.sum(~np.isnan(r), axis=0),
                        "group": [feature_group(c) for c in feats]}).sort_values(
        "spearman_all_targets", key=lambda s: -s.abs())
    coef = pd.DataFrame({"feature": feats, "ridge_coef": coef_all,
                         "group": [feature_group(c) for c in feats]}).sort_values(
        "ridge_coef", key=lambda s: -s.abs())
    print("\nTop 15 features by within-target Spearman (constant targets count as 0):")
    print(uni.head(15).round(3).to_string(index=False))

    # 최종 모델. 배포할 가중치는 전체 타겟으로 다시 학습한다. 이 모델이
    # 학습 데이터에 매긴 점수는 성능 근거가 **아니다**. 성능 근거는 위의
    # 교차검증 숫자다. 결측 대체용 중앙값과 척도까지 함께 저장하며, 이것이
    # score_candidates.py가 필요로 하는 전부다.
    if args.save_model:
        Xall_raw = df[feats].values.astype(float)
        tf_fin = WithinTarget().fit(Xall_raw, g)
        Xs = tf_fin.transform(Xall_raw, g)
        yc = g.centre(reg_target(df["y_raw"].values, args.track)[:, None]).ravel()
        sel = np.arange(len(feats))
        cv_row = primary
        if args.save_select == "decorr":
            # 배포할 압축 모델. 교차검증에서 측정한 것과 같은 선택 규칙을
            # 전체 데이터에 한 번 적용한다.
            good_all = (-df["y_raw"].values if args.track == "ligand"
                        else df["y_raw"].values)
            sel = select_decorrelated(Xs, good_all, g, args.save_k, args.max_corr)
            cv_row = "ridge decorr top-%d (alpha=100)" % args.save_k
            log("final model uses %d of %d features: %s"
                % (len(sel), len(feats), [feats[i] for i in sel]))
        feats_fin = [feats[i] for i in sel]
        w_sel = ridge_coef(Xs[:, sel], yc, args.final_alpha)
        w_fin = np.zeros(len(feats))
        w_fin[sel] = w_sel
        model = {
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "track": args.track, "missing": args.missing,
            "label": ("team v4 sc_rmsd" if args.track == "ligand" else "label_lddt_ca"),
            "target_transform": ("-log1p(sc_rmsd)" if args.track == "ligand" else "lddt_ca"),
            "alpha": args.final_alpha, "fit_intercept": False,
            "n_targets": int(g.n), "n_candidates": int(len(df)),
            "candidates_per_target_in_training": int(round(len(df) / g.n)),
            # 학습에 쓴 생성 모델. feature 이름(is_*)에서 추측하면 안 된다 --
            # 선별을 거치면 일부만 남기 때문이다(실제로 is_pt2 하나만 남았다)
            "generators": sorted(df["model"].astype(str).unique().tolist()),
            "min_candidates": args.min_candidates,
            "feature_selection": args.save_select,
            "n_features": len(feats_fin),
            "n_features_considered": len(feats),
            "max_corr_between_selected": args.max_corr if args.save_select == "decorr" else None,
            # 이 설정에 대한 교차검증 수치 (위 표에서 가져옴)
            "cv_row": cv_row,
            "cv_success": results.get(cv_row, {}).get("success"),
            "cv_regret": results.get(cv_row, {}).get("regret"),
            "usage": ("score = sum_j w_j * (f_j - mean_j over the candidates of "
                      "THIS target) / scale_j, after filling missing f_j with "
                      "median_j; pick the candidate with the largest score. The "
                      "centring uses the new target's own candidates, so at least "
                      "min_candidates of them are needed and they should come "
                      "from the same generators as in training."),
            # 선택된 feature만 저장한다. 가중치가 0인 항목이 잔뜩 들어 있으면
            # 그 feature를 쓰는 모델로 오해할 수 있다.
            "features": [{"name": feats[i], "weight": float(w_fin[i]),
                          "median": float(tf_fin.med[i]), "scale": float(tf_fin.sd[i]),
                          "group": feature_group(feats[i])} for i in sel],
        }
        Path(args.save_model).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_model).write_text(json.dumps(model, indent=2), encoding="utf-8")
        pd.DataFrame({"candidate_id": df["candidate_id"], "target_id": df["target_id"],
                      "score": Xs @ w_fin}).to_csv(out / "final_train_scores.csv",
                                                   index=False)
        log("saved model (%d features, selection=%s) to %s"
            % (len(feats_fin), args.save_select, args.save_model))

    # ---- 최종 검증: 떼어둔 클러스터를 여기서 딱 한 번 채점한다 ----
    if len(hold_df):
        gh = Groups(hold_df["target_id"].values)
        Xtr_raw = df[feats].values.astype(float)
        Xho_raw = hold_df[feats].values.astype(float)
        tf_h = WithinTarget().fit(Xtr_raw, g)          # 척도는 학습분에서만
        Xs_tr, Xs_ho = tf_h.transform(Xtr_raw, g), tf_h.transform(Xho_raw, gh)
        yc_tr = g.centre(reg_target(df["y_raw"].values, args.track)[:, None]).ravel()
        good_tr = (-df["y_raw"].values if args.track == "ligand"
                   else df["y_raw"].values)

        eh = {"random (expected)": expected_random(hold_df, gh, args.track)}
        for nm, sc in baselines(hold_df, args.track).items():
            eh[nm] = evaluate(hold_df, sc, gh, args.track, at_k)

        def fit_and_score(cols, label):
            w = ridge_coef(Xs_tr[:, cols], yc_tr, args.final_alpha)
            eh[label] = evaluate(hold_df, Xs_ho[:, cols] @ w, gh, args.track, at_k)

        fit_and_score(np.arange(len(feats)), "ridge all (alpha=100)")
        for k in [int(x) for x in args.dtopk.split(",") if x]:
            sel_k = select_decorrelated(Xs_tr, good_tr, g, k, args.max_corr)
            fit_and_score(sel_k, "ridge decorr top-%d (alpha=100)" % k)

        tab_h = pd.DataFrame({k: summarise(v) for k, v in eh.items()}).T[
            ["regret", "median_regret", "success", "near_oracle", "spearman"]]
        hpairs = [(pr, bs) for pr in ["ridge decorr top-%d (alpha=100)" % args.save_k]
                  for bs in ["ranking_score (raw)", single, "random (expected)",
                             "ridge all (alpha=100)"]]
        ci_h, diff_h = bootstrap(eh, args.n_boot, args.seed, hpairs)
        print("\n=== 최종 검증 (홀드아웃) : 타겟 %d개 — 학습·선별에 쓰이지 않음"
              % gh.n)
        print(tab_h.round(3).to_string())
        print(ci_h.round(3).to_string())
        print(diff_h.round(3).to_string())
        tab_h.to_csv(out / "results_holdout.csv")
        ci_h.to_csv(out / "bootstrap_ci_holdout.csv")
        diff_h.to_csv(out / "bootstrap_diff_holdout.csv")
        pd.concat([e.assign(method=nm) for nm, e in eh.items()]).to_csv(
            out / "per_target_holdout.csv", index=False)
        log("홀드아웃 결과 저장 (타겟 %d개)" % gh.n)

    # ----------------------------------------------------------------
    # 2026-10-07 피드백 반영 보고 3종
    # ----------------------------------------------------------------

    # (1) 선별이 값을 하는가 — 무작위 k개 분포 대비 decorr 위치
    if rand_tab:
        rt = pd.DataFrame(rand_tab)
        rows = []
        for k, grp in rt.groupby("k"):
            d = results.get("ridge decorr top-%d (alpha=100)" % k, {})
            c = results.get("ridge top-%d (alpha=100)" % k, {})
            rows.append({
                "k": k, "무작위 평균": grp["success"].mean(),
                "무작위 최저": grp["success"].min(),
                "무작위 최고": grp["success"].max(),
                "decorr": d.get("success"), "corr top-k": c.get("success"),
                "decorr − 무작위최고": (d.get("success") - grp["success"].max()
                                   if d.get("success") is not None else None)})
        rand_cmp = pd.DataFrame(rows).set_index("k")
        print("\n선별이 값을 하는가 — 무작위로 k개 뽑았을 때와 비교 "
              "(repeats=%d, 성공률)" % args.rand_repeats)
        print(rand_cmp.round(4).to_string())
        print("  decorr이 '무작위 최고'보다 위에 있어야 선별이 값을 한 것이다.")
        rand_cmp.to_csv(out / "random_vs_selected.csv")
        rt.to_csv(out / "random_topk_repeats.csv", index=False)

    # (2) 불확실성 2종을 갈라 보고한다 (S23)
    #     데이터 불확실성 = bootstrap 구간(위 표). 타겟을 다시 뽑으면?
    #     모델 불확실성   = fold 간 변동. 다른 학습분으로 다시 학습하면?
    fold_of = pd.Series(folds, index=df["target_id"].values).groupby(level=0).first()
    frows = []
    for nm in [m for m in shown if m in evals]:
        e = evals[nm].copy()
        e["fold"] = e["target_id"].map(fold_of)
        per = e.groupby("fold")["success"].mean()
        if per.notna().any():
            frows.append({"method": nm, "mean": per.mean(), "min": per.min(),
                          "max": per.max(), "spread": per.max() - per.min(),
                          "std": per.std()})
    if frows:
        fv = pd.DataFrame(frows).set_index("method")
        print("\n불확실성 2종")
        print("  [데이터] 타겟을 다시 뽑았을 때의 변동 -> 위 bootstrap 95% 구간")
        print("  [모델]   다른 학습분으로 다시 학습했을 때의 변동 -> fold 간 성공률")
        print(fv.round(4).to_string())
        fv.to_csv(out / "fold_variation.csv")

    # (3) 오답 정리 (S39)
    wm = args.worst_method or next(
        (m for m in ("ridge decorr top-20 (alpha=100)", "ridge all (alpha=100)")
         if m in oof_store), "")
    if wm and wm in oof_store:
        head, kinds, cross, n_fail = dump_worst(
            df, oof_store[wm], g, args.track, out / "worst_targets.csv", args.worst_n)
        print("\n오답 정리 — %s 기준. 실패 %d / %d 타겟 (전체는 worst_targets.csv)"
              % (wm, n_fail, g.n))
        cols = [c for c in ("target_id", "regret", "picked_rmsd", "best_rmsd",
                            "n_good_candidates", "picked_model", "best_model",
                            "picked_cluster_frac", "best_cluster_frac",
                            "performance_group", "failure_kind", "miss_scale")
                if c in head]
        print(head[cols].to_string(index=False))
        if len(kinds):
            print("\n실패 사유 (실패한 %d개만)" % n_fail)
            print(kinds.to_string())
            kinds.to_frame("n_targets").to_csv(out / "failure_kinds.csv")
        if len(cross):
            print("\n사유 x 빗나간 정도")
            print(cross.to_string())
            cross.to_csv(out / "failure_cross.csv")

    table.to_csv(out / "results.csv")
    ci.to_csv(out / "bootstrap_ci.csv")
    diff.to_csv(out / "bootstrap_diff.csv")
    for key, tab in by_group.items():
        tab.to_csv(out / ("by_%s.csv" % key), index=False)
    freq.to_csv(out / "topk_chosen_features.csv", index=False)
    uni.to_csv(out / "univariate.csv", index=False)
    coef.to_csv(out / "ridge_coef.csv", index=False)
    pd.concat([e.assign(method=nm) for nm, e in evals.items()]).to_csv(
        out / "per_target_all.csv", index=False)
    (out / "meta.json").write_text(json.dumps({
        "track": args.track, "missing": args.missing,
        "n_targets": int(g.n), "n_candidates": int(len(df)), "n_features": len(feats),
        "feature_groups": {k: len(v) for k, v in groups.items()},
        "folds": {"k": args.folds, "seed": args.seed,
                  "candidates": [int(fsz[k]) for k in fsz.index],
                  "targets": [int(ftg[k]) for k in fsz.index]},
        "n_boot": args.n_boot, "max_targets": args.max_targets,
        "subsets": sub_meta,
        "holdout_fraction": args.holdout,
        "holdout_targets": int(hold_df["target_id"].nunique()) if len(hold_df) else 0,
        "runtime_s": round(time.time() - T0, 1), "features": feats,
    }, indent=2), encoding="utf-8")
    log("wrote results to %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
