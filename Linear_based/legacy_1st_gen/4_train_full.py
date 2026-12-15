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
import os

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression, Ridge

# 스크립트는 <작업폴더>/pipeline/ 에 있고 데이터와 결과는 그 상위에 있다.
# 기본 경로를 스크립트 폴더 기준으로 잡으면 pipeline/full/... 을 찾게 되므로
# 한 단계 위를 기준으로 삼는다. 폴더 구조를 바꾸면 여기도 바꿔야 한다.
ROOT = Path(__file__).resolve().parents[1]
DIST = Path(os.environ.get("SF_DISTILL_ROOT", "/__unset_SF_DISTILL_ROOT__"))

ID_COLS = {"candidate_id", "target_id", "pdb_id", "ligand_id", "ligand_ccd", "variant",
           "model", "seed", "sample", "native_sample_idx", "writer", "job_id",
           "cif_path", "protein_chain", "ligand_chain", "variant_reported",
           "cif_protein_chains", "cif_ligand_chains", "cif_ligand_comp_ids",
           "plddt_token_layout", "cons_ligand_skip_reason", "cons_medoid_model",
           "cons_cluster_model_counts", "cons_ligcluster_model_counts",
           "phys_skip_reason",
           # cluster id는 크기를 나타내는 양이 아니라 임의의 번호다. 2번 군집이
           # 1번보다 "크다"는 뜻이 아니므로 가중치를 주는 게 무의미하다. 이 번호가
           # 담은 정보는 cons_*cluster_frac / _n_models에 이미 들어 있다.
           "cons_cluster_id", "cons_ligcluster_id",
           # 군집 크기는 후보 개수에 비례하는 **절대 개수**다. 타겟당 후보를
           # 100개에서 200개로 늘리면 같은 구조인데 값이 두 배가 되고, 학습 때의
           # 척도로 나누는 모델은 그만큼 틀린 점수를 낸다. 같은 정보를 비율로
           # 담은 cons_*cluster_frac 을 대신 쓴다. 모든 타겟의 후보 수가 같은
           # 지금은 둘의 상관이 1.0이라 성능 차이가 없고, 나중에 후보 수를
           # 바꿔도 모델이 그대로 통한다.
           "cons_cluster_size", "cons_ligcluster_size"}
MODELS = ["af3", "bt2", "of3", "pt2"]
T0 = time.time()


def log(msg):
    print("[%6.1fs] %s" % (time.time() - T0, msg), flush=True)


def feature_group(col):
    if col.startswith("cons_"):
        return "consensus"
    if col.startswith(("geo_", "pb_", "phys_")):
        return "physics"
    if col.startswith("cif_") or col.startswith("flag_"):
        return "structure"
    if col.startswith("is_"):
        return "model"
    return "confidence"


# --------------------------------------------------------------------------
# 군집 대수 (희소 지시 행렬: 군집 x 행)
# --------------------------------------------------------------------------

class Groups:
    def __init__(self, labels):
        self.inv, self.uniq = pd.factorize(labels)
        self.n = len(self.uniq)
        rows = np.arange(len(self.inv))
        self.M = sparse.csr_matrix((np.ones(len(rows)), (self.inv, rows)),
                                   shape=(self.n, len(rows)))
        self.count = np.bincount(self.inv, minlength=self.n).astype(float)

    def sums(self, X):
        return np.asarray(self.M @ X)

    def means(self, X):
        return self.sums(X) / self.count[:, None]

    def centre(self, X):
        return X - self.means(X)[self.inv]


def within_corr(A, b, g):
    """A의 각 열과 b의 군집별 Pearson 상관. 단 두 값을 군집 안에서 순위로 바꾼 뒤
    계산하므로 결과는 군집별 Spearman이다. 행렬 연산으로 한 번에 구한다.
    (군집 수, 열 수) 배열을 돌려주며, 변화가 없는 군집은 NaN이다."""
    Ra = pd.DataFrame(A).groupby(g.inv).rank(method="average").values
    rb = pd.Series(b).groupby(g.inv).rank(method="average").values[:, None]
    Ra, rb = g.centre(Ra), g.centre(rb)
    num = g.sums(Ra * rb)
    den = np.sqrt(g.sums(Ra ** 2) * g.sums(rb ** 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num / den
    r[den < 1e-12] = np.nan
    return r


# --------------------------------------------------------------------------
# 데이터
# --------------------------------------------------------------------------

def prepare_features(df):
    """학습과 채점이 함께 쓰는 파생 컬럼. 생성 모델 one-hot과, pandas가 객체로
    읽어 오는 문자열·불리언 컬럼을 숫자로 바꾼다. score_candidates.py가 이
    함수를 가져다 쓰므로, 새 타겟도 학습 데이터와 똑같이 준비된다."""
    for m in MODELS:
        df["is_" + m] = (df["model"] == m).astype(float)
    for c in df.columns:
        if df[c].dtype == bool:
            df[c] = df[c].astype(float)
    tf = {True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}
    if "conf_has_clash_raw" in df:
        df["conf_has_clash_raw"] = df["conf_has_clash_raw"].map(tf)
    for c in [c for c in df.columns if c.endswith("_nn_same_model")
              or c == "flag_ligand_automorphisms_truncated"]:
        df[c] = df[c].map(tf)
    return df


def load(args):
    log("reading feature and label tables")
    cand = pd.read_csv(args.candidates, low_memory=False)
    cons = pd.read_csv(args.consensus, low_memory=False)
    df = cand.merge(cons.drop(columns=[c for c in ("target_id", "model", "seed", "sample")
                                       if c in cons]),
                    on="candidate_id", how="inner")
    del cand, cons
    if args.physics and Path(args.physics).is_file():
        phys = pd.read_csv(args.physics, low_memory=False)
        df = df.merge(phys.drop(columns=[c for c in ("target_id", "model", "seed", "sample")
                                         if c in phys]),
                      on="candidate_id", how="left")
        log("physics features merged: %d columns" % (phys.shape[1] - 5))
        del phys
    elif args.physics:
        log("no physics table at %s; continuing without it" % args.physics)

    if args.track == "ligand":
        team = pd.read_csv(args.team_labels, usecols=["system_id", "model", "seed",
                                                      "sample", "sc_rmsd", "ligand_rmsd"])
        team = team.rename(columns={"system_id": "target_id"})
        df = df.merge(team, on=["target_id", "model", "seed", "sample"], how="left")
        df["y_raw"] = df["sc_rmsd"]
        df["y_source"] = np.where(df["sc_rmsd"].notna(), "sc_rmsd", "")
        if args.missing == "ligand_rmsd":
            fill = df["sc_rmsd"].isna() & df["ligand_rmsd"].notna()
            df.loc[fill, "y_raw"] = df.loc[fill, "ligand_rmsd"]
            df.loc[fill, "y_source"] = "ligand_rmsd"
        df = df.drop(columns=["sc_rmsd", "ligand_rmsd"])
    else:
        lab = pd.read_csv(args.labels, usecols=["candidate_id", "label_lddt_ca"])
        df = df.merge(lab, on="candidate_id", how="left")
        df["y_raw"] = df.pop("label_lddt_ca")
        df["y_source"] = np.where(df["y_raw"].notna(), "label_lddt_ca", "")

    df = prepare_features(df)

    feats = [c for c in df.columns
             if c not in ID_COLS and c not in ("y_raw", "y_source")
             and not c.endswith("_nn_model")
             and pd.api.types.is_numeric_dtype(df[c])]
    leak = [c for c in feats if c.startswith("label_")
            or c in ("sc_rmsd", "ligand_rmsd", "lddt_pli", "lddt_lp", "bb_rmsd")]
    assert not leak, "GT-derived columns in features: %s" % leak

    n0, t0 = len(df), df["target_id"].nunique()
    df = df[df["y_raw"].notna()].copy()
    per = df.groupby("target_id")["y_raw"].transform("size")
    df = df[per >= args.min_candidates].copy()
    log("rows with a label: %d / %d  targets kept: %d / %d"
        % (len(df), n0, df["target_id"].nunique(), t0))

    if args.max_targets:
        keep = sorted(df["target_id"].unique(),
                      key=lambda t: hashlib.md5(("%s:%s" % (args.seed, t)).encode()).hexdigest())
        keep = set(keep[:args.max_targets])
        df = df[df["target_id"].isin(keep)].copy()
        log("--max-targets: using %d targets (%d rows)" % (len(keep), len(df)))

    full = pd.read_parquet(args.plinder_full,
                           columns=["system_id", "pli_unique_qcov__50__strong__component",
                                    "ligand_class"])
    full = full.rename(columns={"system_id": "target_id",
                                "pli_unique_qcov__50__strong__component": "cluster"})
    df = df.merge(full, on="target_id", how="left").reset_index(drop=True)

    # 팀이 만든 타겟별 구분(universally_easy / mixed / model_specific /
    # universally_hard / rare_success). 보고용으로만 쓴다. 타겟마다 하나의
    # 값이라 feature가 될 수 없다.
    df["performance_group"] = np.nan
    if args.target_master and Path(args.target_master).is_file():
        tm = pd.read_csv(args.target_master, low_memory=False)
        col = next((c for c in tm.columns if "performance_group" in c), None)
        if col and "system_id" in tm:
            tm = tm[["system_id", col]].rename(columns={"system_id": "target_id",
                                                        col: "performance_group"})
            df = df.drop(columns=["performance_group"]).merge(tm, on="target_id",
                                                              how="left")
            log("performance_group merged: %s"
                % df.groupby("target_id")["performance_group"].first()
                    .value_counts(dropna=False).to_dict())
        else:
            log("no performance_group column in %s" % args.target_master)
    elif args.target_master:
        log("no target_master at %s; breakdown by performance_group skipped"
            % args.target_master)

    # 최종 검증 세트. 클러스터 단위로 떼어내며, 이후 어디에도 쓰지 않는다 --
    # feature 거르기, feature 선별, 분할, 학습 전부 학습분만으로 한다. 마지막에
    # 딱 한 번 채점한다. 타겟이 아니라 클러스터로 나누는 이유는, 서열이 비슷한
    # 단백질이 양쪽에 걸치면 "처음 보는 단백질"이 아니게 되기 때문이다.
    hold = pd.Series(False, index=df.index)
    if args.holdout > 0:
        cl = df["cluster"].fillna(df["target_id"]).astype(str)
        keys = sorted(cl.unique())
        pick = {c for c in keys
                if int(hashlib.md5(("%s:holdout:%s" % (args.seed, c)).encode())
                       .hexdigest(), 16) % 10000 < args.holdout * 10000}
        hold = cl.isin(pick)
        log("holdout: 클러스터 %d/%d, 타겟 %d개, 후보 %d행 (학습에서 완전히 제외)"
            % (len(pick), len(keys), df.loc[hold, "target_id"].nunique(),
               int(hold.sum())))

    tr = df[~hold].reset_index(drop=True)
    ho = df[hold].reset_index(drop=True)

    miss = tr[feats].isna().mean()          # 거르기도 학습분 기준
    feats = [c for c in feats if miss[c] <= args.max_missing]
    g = Groups(tr["target_id"].values)
    Xf = tr[feats].values.astype(float)
    med = np.nanmedian(Xf, axis=0)
    idx = np.where(np.isnan(Xf))
    Xf[idx] = np.take(med, idx[1])
    wsd = g.centre(Xf).std(axis=0)
    feats = [c for c, s in zip(feats, wsd) if s > 1e-12]
    return tr, ho, feats


# --------------------------------------------------------------------------
# 분할, 변환, 모델
# --------------------------------------------------------------------------

def make_folds(df, k, seed):
    cl = df["cluster"].fillna(df["target_id"]).astype(str)
    size = cl.value_counts()
    order = sorted(size.index,
                   key=lambda c: hashlib.md5(("%s:%s" % (seed, c)).encode()).hexdigest())
    load_ = [0] * k
    fold_of = {}
    for c in order:
        f = min(range(k), key=lambda i: (load_[i], i))
        fold_of[c] = f
        load_[f] += int(size[c])
    return cl.map(fold_of).values


class WithinTarget:
    """중앙값으로 결측을 채우고, 타겟별로 중심화한 뒤, 타겟 내 표준편차로 나눈다."""

    def fit(self, X, g):
        self.med = np.nanmedian(X, axis=0)
        Xc = g.centre(self._impute(X))
        self.sd = Xc.std(axis=0)
        self.sd[self.sd < 1e-12] = 1.0
        return self

    def _impute(self, X):
        X = X.copy()
        idx = np.where(np.isnan(X))
        X[idx] = np.take(self.med, idx[1])
        return X

    def transform(self, X, g):
        return g.centre(self._impute(X)) / self.sd


def reg_target(y_raw, track):
    """값이 클수록 좋은 형태로 바꾼다. log1p를 쓰는 이유는 sc_rmsd가 100 A까지
    가는 극단적인 후보 몇 개가 최소제곱을 지배하지 않게 하려는 것이고, 순위는
    그대로 보존된다."""
    return -np.log1p(y_raw) if track == "ligand" else y_raw.astype(float)


def select_decorrelated(Xs, y_good, g, k, max_corr):
    """타겟 내 Spearman이 큰 순으로 k개를 고르되, 이미 고른 것으로 설명되는
    (|r| > max_corr) 후보는 건너뛴다. 상관 순으로만 고르면 거의 같은 값 k개가
    뽑히지만, 이렇게 하면 서로 다른 근거 k개가 뽑힌다.

    Xs는 이미 타겟별로 중심화·정규화된 상태여야 한다."""
    r = within_corr(Xs, y_good, g)
    score = np.abs(np.nansum(r, axis=0) / r.shape[0])
    C = np.corrcoef(Xs.T)
    C[~np.isfinite(C)] = 0.0
    picked = []
    for j in np.argsort(-score, kind="stable"):
        if len(picked) >= k:
            break
        if all(abs(C[j, p]) <= max_corr for p in picked):
            picked.append(j)
    return np.array(picked)


def sample_pairs(g, y_good, margin, per_group, rng):
    """같은 타겟의 후보 중, label 차이가 margin보다 큰 쌍을 무작위로 뽑는다."""
    order = np.argsort(g.inv, kind="stable")
    starts = np.concatenate([[0], np.cumsum(g.count)[:-1]]).astype(int)
    size = g.count.astype(int)
    gg = np.repeat(np.arange(g.n), per_group)
    a = order[starts[gg] + (rng.random(len(gg)) * size[gg]).astype(int)]
    b = order[starts[gg] + (rng.random(len(gg)) * size[gg]).astype(int)]
    keep = (a != b) & (np.abs(y_good[a] - y_good[b]) > margin)
    return a[keep], b[keep]


def cv_scores(df, feats, kind, args, folds, rng, record=None):
    """각 fold에서 학습에 쓰이지 않은 행에 대한 점수. kind는 ('ridge', alpha) |
    ('topk', k, alpha) | ('dtopk', k, alpha) | ('pairwise', C). record를 주면
    fold마다 고른 feature 목록을 담아 돌려준다."""
    X = df[feats].values.astype(float)
    tid = df["target_id"].values
    y_raw = df["y_raw"].values
    y_reg = reg_target(y_raw, args.track)
    y_good = -y_raw if args.track == "ligand" else y_raw.astype(float)
    margin = 0.5 if args.track == "ligand" else 0.01

    oof = np.full(len(df), np.nan)
    coefs = []
    for k in range(args.folds):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        gtr, gte = Groups(tid[tr]), Groups(tid[te])
        tf = WithinTarget().fit(X[tr], gtr)
        Xtr, Xte = tf.transform(X[tr], gtr), tf.transform(X[te], gte)
        cols = np.arange(len(feats))

        if kind[0] in ("topk", "dtopk"):
            if kind[0] == "topk":
                # 값이 변하지 않는 타겟은 0으로 치고, 합을 학습 타겟 전체 수로
                # 나눈다. 그래야 타겟 하나에서만 변하는 feature가 우연히 높은
                # 상관을 얻어 뽑히는 일이 없다.
                r = within_corr(Xtr, y_good[tr], gtr)
                score = np.abs(np.nansum(r, axis=0) / r.shape[0])
                cols = np.argsort(-score, kind="stable")[:kind[1]]
            else:
                cols = select_decorrelated(Xtr, y_good[tr], gtr, kind[1],
                                           args.max_corr)
            if record is not None:
                record.append([feats[c] for c in cols])

        if kind[0] in ("ridge", "topk", "dtopk"):
            alpha = kind[1] if kind[0] == "ridge" else kind[2]
            yc = gtr.centre(y_reg[tr][:, None]).ravel()
            w = Ridge(alpha=alpha, fit_intercept=False).fit(Xtr[:, cols], yc).coef_
        else:
            a, b = sample_pairs(gtr, y_good[tr], margin, args.pairs_per_target, rng)
            d = Xtr[a] - Xtr[b]
            lab = (y_good[tr][a] > y_good[tr][b]).astype(int)
            w = LogisticRegression(C=kind[1], fit_intercept=False,
                                   max_iter=2000).fit(d, lab).coef_.ravel()
        oof[te] = Xte[:, cols] @ w
        full_w = np.zeros(len(feats))
        full_w[cols] = w
        coefs.append(full_w)
    return oof, np.mean(coefs, axis=0)


# --------------------------------------------------------------------------
# 평가
# --------------------------------------------------------------------------

def evaluate(df, score, g, track):
    """타겟별 regret, 성공 여부(리간드는 2 A 이내), 준-oracle, Spearman."""
    y = df["y_raw"].values.astype(float)
    good = -y if track == "ligand" else y
    s = pd.Series(np.asarray(score, float))
    pick = s.groupby(g.inv).idxmax().values          # 군집별 최고 점수 행의 번호
    picked = y[pick]
    best = pd.Series(good).groupby(g.inv).max().values
    best = -best if track == "ligand" else best
    if track == "ligand":
        regret = picked - best
        success = (picked < 2.0).astype(float)
        near = (regret <= 0.5).astype(float)
    else:
        regret = best - picked
        success = np.full(g.n, np.nan)
        near = (regret <= 0.01).astype(float)
    rho = within_corr(np.asarray(score, float)[:, None], good, g).ravel()
    out = pd.DataFrame({"target_id": g.uniq, "regret": regret, "success": success,
                        "near_oracle": near, "spearman": rho})
    return out


def expected_random(df, g, track):
    y = df["y_raw"].values.astype(float)
    if track == "ligand":
        best = pd.Series(y).groupby(g.inv).transform("min").values
        reg = y - best
        return pd.DataFrame({"target_id": g.uniq,
                             "regret": g.means(reg[:, None]).ravel(),
                             "success": g.means((y < 2.0).astype(float)[:, None]).ravel(),
                             "near_oracle": g.means((reg <= 0.5).astype(float)[:, None]).ravel(),
                             "spearman": 0.0})
    best = pd.Series(y).groupby(g.inv).transform("max").values
    reg = best - y
    return pd.DataFrame({"target_id": g.uniq,
                         "regret": g.means(reg[:, None]).ravel(),
                         "success": np.nan,
                         "near_oracle": g.means((reg <= 0.01).astype(float)[:, None]).ravel(),
                         "spearman": 0.0})


def summarise(ev):
    out = {}
    for c in ["regret", "success", "near_oracle", "spearman"]:
        v = ev[c].dropna()
        out[c] = float(v.mean()) if len(v) else None
    out["median_regret"] = float(ev["regret"].median())
    return out


def expected_random_subset(df, g, track, mask, label):
    """후보의 일부(mask)만 쓰고 그 안에서 무작위로 고를 때의 기대 성적.

    regret은 **전체 후보 중 최선**을 기준으로 잰다. 쓸 수 있었던 후보를 스스로
    버린 것이므로 그 손해도 성적에 포함되어야 한다. 타겟에 해당 후보가 하나도
    없으면 그 타겟은 NaN으로 두고 평균에서 빠진다."""
    y = df["y_raw"].values.astype(float)
    m = mask.astype(float)
    cnt = g.sums(m[:, None]).ravel()
    best_all = (pd.Series(y).groupby(g.inv).transform("min").values if track == "ligand"
                else pd.Series(y).groupby(g.inv).transform("max").values)
    reg = (y - best_all) if track == "ligand" else (best_all - y)
    suc = ((y < 2.0) if track == "ligand" else np.full(len(y), np.nan)).astype(float)
    near = (reg <= (0.5 if track == "ligand" else 0.01)).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame({
            "target_id": g.uniq,
            "regret": g.sums((reg * m)[:, None]).ravel() / cnt,
            "success": g.sums((np.nan_to_num(suc) * m)[:, None]).ravel() / cnt,
            "near_oracle": g.sums((near * m)[:, None]).ravel() / cnt,
            "spearman": 0.0})
    out.loc[cnt == 0, ["regret", "success", "near_oracle", "spearman"]] = np.nan
    if track == "protein":
        out["success"] = np.nan
    return out


def baselines(df, track):
    b = {"oracle": -df["y_raw"].values if track == "ligand" else df["y_raw"].values}
    b["ranking_score (raw)"] = df["conf_ranking_score_raw"].values
    b["ranking_score (z per model)"] = df.groupby("model")["conf_ranking_score_raw"].transform(
        lambda s: (s - s.mean()) / (s.std() or 1)).values
    b["pLDDT (raw)"] = df["conf_plddt_raw"].values
    if "conf_iptm_pair_prot_lig" in df:
        b["ipTM prot-lig pair"] = df["conf_iptm_pair_prot_lig"].fillna(-1).values
    if "cons_ligscrmsd_pocket_mean_all" in df:
        v = df["cons_ligscrmsd_pocket_mean_all"]
        b["consensus: lig SC-RMSD to others (low)"] = -v.fillna(v.max()).values
    if "cons_lddt_mean_all" in df:
        b["consensus: lDDT to others"] = df["cons_lddt_mean_all"].fillna(0).values
    # 팀 평가에서 가장 정확한 생성 모델(pt2)만 쓰고 그 안에서 ranking_score로
    # 고르는 방법. 우리 함수가 고른 1등의 92%가 pt2라, "모델 고르기"와 "모델 안에서
    # 고르기"를 갈라 보기 위한 비교 대상이다. 큰 상수를 더해 pt2가 항상 앞서게 한다.
    if "is_pt2" in df and df["is_pt2"].to_numpy().any():
        b["pt2만 + ranking_score"] = (1e6 * df["is_pt2"].values
                                      + df["conf_ranking_score_raw"].values)
    return b


def bootstrap(evals, n_boot, seed, pairs):
    """타겟 단위 짝 bootstrap (모든 방법에 같은 재추출을 적용한다)."""
    names = list(evals)
    tids = evals[names[0]]["target_id"].values
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(tids), size=(n_boot, len(tids)))
    boot = {}
    for nm in names:
        e = evals[nm].set_index("target_id").loc[tids]
        boot[nm] = {}
        for m in ("success", "regret"):
            v = e[m].values.astype(float)
            if np.all(np.isnan(v)):
                continue
            V = v[draws]
            boot[nm][m] = np.nanmean(V, axis=1)
    rows = []
    for nm in names:
        r = {"method": nm}
        for m, v in boot[nm].items():
            r[m] = float(np.mean(v))
            r[m + "_lo"], r[m + "_hi"] = np.percentile(v, [2.5, 97.5]).tolist()
        rows.append(r)
    ci = pd.DataFrame(rows).set_index("method")
    drows = []
    for a, b in pairs:
        if a not in boot or b not in boot:
            continue
        r = {"comparison": "%s  -  %s" % (a, b)}
        for m in ("success", "regret"):
            if m not in boot[a] or m not in boot[b]:
                continue
            d = boot[a][m] - boot[b][m]
            r[m + "_diff"] = float(d.mean())
            r[m + "_lo"], r[m + "_hi"] = np.percentile(d, [2.5, 97.5]).tolist()
            r[m + "_P(A better)"] = float(np.mean(d > 0) if m == "success" else np.mean(d < 0))
        drows.append(r)
    return ci, pd.DataFrame(drows).set_index("comparison")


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
    ap.add_argument("--consensus", type=Path, default=ROOT / "full/consensus_full.csv")
    ap.add_argument("--labels", type=Path, default=ROOT / "full/labels_full.csv")
    ap.add_argument("--physics", type=Path, default=ROOT / "full/physics_full.csv",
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
    args = ap.parse_args(argv)
    if args.track == "protein":
        args.missing = "exclude"
    out = args.out or ROOT / "out/full_train" / ("%s_%s" % (args.track, args.missing))
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    df, hold_df, feats = load(args)
    groups = {k: [c for c in feats if feature_group(c) == k]
              for k in ["confidence", "structure", "consensus", "physics", "model"]}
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

    evals = {"random (expected)": expected_random(df, g, args.track)}
    for name, s in baselines(df, args.track).items():
        evals[name] = evaluate(df, s, g, args.track)
    log("baselines done")

    coef_all = None
    for alpha in [10.0, 100.0, 1000.0]:
        s, w = cv_scores(df, feats, ("ridge", alpha), args, folds, rng)
        evals["ridge all (alpha=%g)" % alpha] = evaluate(df, s, g, args.track)
        if alpha == 100.0:
            coef_all = w
    log("ridge (all features) done")
    if "is_pt2" in df.columns and df["is_pt2"].to_numpy().any():
        evals["pt2만 (그 안에서 무작위)"] = expected_random_subset(
            df, g, args.track, df["is_pt2"].values > 0, "pt2")
    sets = {"모델 표시 제외": [c for c in feats if feature_group(c) != "model"],
            "confidence only": groups["confidence"] + groups["model"],
            "structure only": groups["structure"] + groups["model"],
            "consensus only": groups["consensus"] + groups["model"],
            "confidence + structure": groups["confidence"] + groups["structure"] + groups["model"]}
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
            evals["ridge %s (alpha=100)" % name] = evaluate(df, s, g, args.track)
    log("ridge (feature groups) done")
    chosen = {}
    for k in [int(x) for x in args.topk.split(",") if x]:
        rec = []
        s, _ = cv_scores(df, feats, ("topk", k, 100.0), args, folds, rng, record=rec)
        evals["ridge top-%d (alpha=100)" % k] = evaluate(df, s, g, args.track)
        chosen[("corr", k)] = rec
    log("ridge top-k done")
    for k in [int(x) for x in args.dtopk.split(",") if x]:
        rec = []
        s, _ = cv_scores(df, feats, ("dtopk", k, 100.0), args, folds, rng, record=rec)
        evals["ridge decorr top-%d (alpha=100)" % k] = evaluate(df, s, g, args.track)
        chosen[("decorr", k)] = rec
    log("ridge decorrelated top-k done (|r| <= %.2f)" % args.max_corr)
    s, _ = cv_scores(df, feats, ("pairwise", 0.01), args, folds, rng)
    evals["pairwise all (C=0.01)"] = evaluate(df, s, g, args.track)
    log("pairwise done")

    results = {k: summarise(v) for k, v in evals.items()}
    table = pd.DataFrame(results).T[["regret", "median_regret", "success",
                                      "near_oracle", "spearman"]]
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
    for nm in ("pt2만 + ranking_score", "pt2만 (그 안에서 무작위)",
               "ridge 모델 표시 제외 (alpha=100)"):
        if nm in evals:
            pairs.append((primary, nm))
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
             "ridge 모델 표시 제외 (alpha=100)", single, "ranking_score (raw)",
             "random (expected)", "oracle"]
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
        w_sel = Ridge(alpha=args.final_alpha, fit_intercept=False).fit(
            Xs[:, sel], yc).coef_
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
            eh[nm] = evaluate(hold_df, sc, gh, args.track)

        def fit_and_score(cols, label):
            w = Ridge(alpha=args.final_alpha, fit_intercept=False).fit(
                Xs_tr[:, cols], yc_tr).coef_
            eh[label] = evaluate(hold_df, Xs_ho[:, cols] @ w, gh, args.track)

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
