#!/usr/bin/env python3
"""기반 모델과 무관한 평가 장비.

적재 · feature 준비 · fold 생성 · 도구별 보정 · 지표 · bootstrap · 보고가 여기 있다.
어느 기반 모델을 쓰든 이 부분은 **같아야 한다**. 미세하게라도 달라지면 과거 숫자와
대조할 수 없게 되고, "이번 변경이 도움이 됐나"를 말할 방법이 사라진다.

모델 적합은 여기 없다.

    Linear   ../../Linear_based/src/linear_fit.py
    XGBoost  ../../XGBoost_based/src/xgb_fit.py

2026-12 에 shared/pipeline/4_train_full.py 에서 갈라져 나왔다. 함수 본문은 그때
한 글자도 바꾸지 않았다.
"""

from __future__ import annotations
import os

import hashlib
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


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
    if col.startswith("pocket_"):
        return "pocket"
    # 원소쌍 접촉(cont_*)은 구조 하나만 보고 세는 값이라 물리와 같은 성격이다.
    # 둘 다 "다수가 틀려도 혼자 반대할 수 있는" 자기 완결형 출처다.
    if col.startswith(("geo_", "pb_", "phys_", "cont_")):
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

    if args.pocket and Path(args.pocket).is_file():
        pock = pd.read_csv(args.pocket, low_memory=False)
        df = df.merge(pock.drop(columns=[c for c in ("target_id", "model", "seed",
                                                     "sample") if c in pock]),
                      on="candidate_id", how="left")
        log("pocket features merged: %d columns" % (pock.shape[1] - 5))
        del pock
    elif args.pocket:
        log("no pocket table at %s; continuing without it" % args.pocket)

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

    if args.model_indicators == "none":
        feats = [c for c in feats if feature_group(c) != "model"]
    elif args.model_indicators == "pt2":
        feats = [c for c in feats if feature_group(c) != "model" or c == "is_pt2"]
    log("모델 표시: %s (feature %d개)"
        % (args.model_indicators,
           sum(1 for c in feats if feature_group(c) == "model")))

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


# --------------------------------------------------------------------------
# 순열 중요도 (2026-10-12) — "어떤 feature가 좋은가"를 success/regret으로 잰다
# --------------------------------------------------------------------------

# 묶음 단위로 재는 이유: 합의도 97개 중 상관 0.9 기준 독립적인 것은 49개뿐이다.
# 쌍둥이 feature 하나만 섞으면 나머지가 대신해 **둘 다 안 중요해 보인다**.
# 묶어서 섞으면 그 문제가 사라진다. 순서가 중요하다 -- 먼저 걸리는 규칙이 이긴다.
BLOCK_PATTERNS = [
    ("군집·중심",            r"^cons_(ligcluster|cluster|is_medoid|n_ligclusters|"
                             r"n_clusters|tm_to_medoid|rmsd_to_medoid)"),
    ("합의도 scrmsd_pocket", r"^cons_ligscrmsd_pocket"),
    ("합의도 scrmsd_global", r"^cons_ligscrmsd_global"),
    ("합의도 rmsd_ca",       r"^cons_rmsd_ca"),
    ("합의도 tm",            r"^cons_tm"),
    ("합의도 gdtts",         r"^cons_gdtts"),
    ("합의도 lddt",          r"^cons_lddt"),
    ("합의도 ligcdist",      r"^cons_ligcdist"),
    ("합의도 ligrmsd(대조군)", r"^cons_ligrmsd"),
    ("합의도 접촉(lDDT)",    r"^cons_contactlddt"),
    ("합의도 계산규모",       r"^cons_n_"),
    ("포켓",                 r"^pocket_"),
    ("원소쌍 접촉",           r"^cont_"),
    ("물리 geo",             r"^geo_"),
    ("물리 PoseBusters",     r"^pb_|^phys_"),
    ("confidence 사슬단위",   r"^conf_(ptm|iptm)_(protein|ligand|pair)"),
    ("confidence 원값",      r"^conf_"),
    ("pLDDT 3축",            r"^plddt_|^n_plddt"),
    ("PAE·PDE",              r"^pae_|^pde_"),
    ("접촉면 확률",           r"^contact_iface|^n_contact_tokens"),
    ("입력 정보(MSA·템플릿)",  r"^msa_|^n_templates"),
    ("크기",                 r"^summary_|^n_ligand_tokens"),
    ("구조 기하",             r"^cif_"),
    ("점검 flag",            r"^flag_"),
    ("모델 표시",             r"^is_(af3|bt2|of3|pt2)$"),
]


def feature_blocks(feats):
    """feature 이름을 묶음으로 나눈다. 어디에도 안 걸리면 '기타'."""
    out = {}
    for j, c in enumerate(feats):
        name = next((nm for nm, pat in BLOCK_PATTERNS if re.search(pat, c)), "기타")
        out.setdefault(name, []).append(j)
    return {k: np.array(v) for k, v in out.items() if v}


def permute_within_target(X, cols, g, rng):
    """지정 컬럼들을 **타겟 안에서만** 섞는다.

    묻는 것이 "이 feature의 타겟 안 순서가 쓸모 있나"이므로, 전역으로 섞어
    분포까지 망가뜨리면 질문이 달라진다. 묶음 전체에 **같은 순열**을 써서
    묶음 내부의 상관 구조는 그대로 두고 타겟 안 순서만 파괴한다.
    """
    n = len(X)
    key = rng.random(n)
    src = np.lexsort((key, g.inv))              # 타겟별로 무작위 순서
    dst = np.lexsort((np.arange(n), g.inv))     # 타겟별로 원래 순서
    perm = np.empty(n, dtype=int)
    perm[dst] = src
    Z = X.copy()
    Z[:, cols] = X[np.ix_(perm, cols)]
    return Z


def calibrate_conf(X, feats, models, tr, mode, y_raw, thresh=2.0):
    """A4(2026-10-12 개정) 집행 — 도구별 보정.

    도구마다 같은 이름의 지표를 다르게 정의한다(cross-confidence 문제).
    af3는 전역 iptm에 단백질-리간드 쌍 값을 넣고 bt2는 아니며, gpde는 af3에서
    척도가 뒤집혀 있다. 원값끼리 비교가 안 되므로 공통 척도로 올린 뒤 쓴다.

      pct       도구별 전역 백분위. label이 필요 없고 싸다. 다만 도구 사이의
                품질 차이까지 지운다("af3의 최고 = bt2의 최고"로 본다).
      isotonic  도구별 등위 회귀. 원값 -> P(2 A 이내)로 매핑한다. 도구 사이의
                품질 차이가 보존된다. label이 필요하므로 **학습분에서만** 적합한다.

    매핑은 tr(학습분)에서만 적합하고 전체 행에 적용한다. 보정 대상은
    confidence 계열뿐이다 -- 합의도·구조·포켓은 우리가 같은 정의로 계산하므로
    도구 간 척도 문제가 없다.

    X를 제자리에서 바꾸지 않고 바뀐 사본을 돌려준다.
    """
    if mode == "none":
        return X
    cols = [i for i, c in enumerate(feats) if feature_group(c) == "confidence"]
    if not cols:
        return X
    Z = X.copy()
    good = (y_raw < thresh).astype(float)
    in_tr = np.zeros(len(X), bool)
    in_tr[tr] = True
    for m in np.unique(models):
        rows = np.where(models == m)[0]
        fit_rows = rows[in_tr[rows]]
        if len(fit_rows) < 50:
            continue
        for j in cols:
            v_all, v_fit = X[rows, j], X[fit_rows, j]
            ok_fit = ~np.isnan(v_fit)
            if ok_fit.sum() < 50 or np.nanstd(v_fit) < 1e-12:
                continue
            ok_all = ~np.isnan(v_all)
            out = np.full(len(rows), np.nan)
            if mode == "pct":
                ref = np.sort(v_fit[ok_fit])
                out[ok_all] = np.searchsorted(ref, v_all[ok_all], side="right") / len(ref)
            else:
                from sklearn.isotonic import IsotonicRegression
                iso = IsotonicRegression(out_of_bounds="clip", increasing="auto")
                iso.fit(v_fit[ok_fit], good[fit_rows][ok_fit])
                out[ok_all] = iso.predict(v_all[ok_all])
            Z[rows, j] = out
    return Z


def run_perm(Xte, gte, te, predict, blocks, repeats, out, seed, n_total):
    """검증분에서 묶음마다 타겟 안 순서를 섞고 다시 예측해 둔다.

    out[(묶음, 반복)] 은 전체 길이의 배열이고, 이 fold가 맡은 te 자리를 채운다.
    fold를 다 돌면 평소의 oof와 같은 모양이 되므로, evaluate()에 그대로 넣어
    success/regret 하락폭을 낼 수 있다 -- 그래야 "학습 손실을 줄였나"가 아니라
    **우리가 실제로 재는 지표**로 중요도를 말하게 된다.
    """
    if not blocks or repeats <= 0 or out is None:
        return
    prng = np.random.default_rng(seed)
    for bname, bcols in blocks.items():
        for r in range(repeats):
            key = (bname, r)
            if key not in out:
                out[key] = np.full(n_total, np.nan)
            out[key][te] = predict(permute_within_target(Xte, bcols, gte, prng))


# --------------------------------------------------------------------------
# 평가
# --------------------------------------------------------------------------

def evaluate(df, score, g, track, at_k=()):
    """타겟별 regret, 성공 여부(리간드는 2 A 이내), 준-oracle, Spearman.

    at_k를 주면 "상위 k개 안에 2 A 이내가 있는가"(success@k)와 그때의
    regret@k도 함께 낸다."""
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
    # 2026-10-07 피드백: "Top-k 로 기준 잡기". 1등 하나만 보는 것이 아니라
    # 상위 k개를 넘겼을 때 그 안에 정답권이 있는가를 같이 잰다. 실제 사용에서
    # 상위 몇 개를 사람이 보거나 다음 단계로 넘기는 경우가 많다.
    if track == "ligand" and at_k:
        order = s.groupby(g.inv).rank(ascending=False, method="first")
        ys = pd.Series(y)
        for kk in at_k:
            if kk <= 1:
                continue
            ymin = ys.where(order <= kk).groupby(g.inv).min().values
            out["success@%d" % kk] = (ymin < 2.0).astype(float)
            out["regret@%d" % kk] = ymin - best
    return out


def perm_report(df, g, args, perm_oof, perm_base, blocks, at_k):
    """섞었을 때의 성적 하락폭을 묶음별·구간별로 낸다.

    success는 떨어진 만큼, regret은 늘어난 만큼이 중요도다(둘 다 +가 중요).
    반복 간 최소/최대를 함께 내 흔들림을 숨기지 않는다. evaluate()는 (묶음,
    반복)마다 한 번만 부르고 구간 5개는 그 결과를 잘라 쓴다.
    """
    segs = {"전체": None}
    if "performance_group" in df.columns and df["performance_group"].notna().any():
        pg = df.groupby("target_id")["performance_group"].first()
        segs["selection_matters"] = set(
            pg[~pg.isin(["universally_easy", "universally_hard"])].index)
        for grp in ("mixed", "model_specific", "universally_easy"):
            if (pg == grp).any():
                segs["group_%s" % grp] = set(pg[pg == grp].index)

    def means(e, keep):
        v = e if keep is None else e[e["target_id"].isin(keep)]
        return float(v["success"].mean()), float(v["regret"].mean())

    rows = []
    for bname, bcols in blocks.items():
        ev = [evaluate(df, perm_oof[(bname, r)], g, args.track, at_k)
              for r in range(args.perm_repeats) if (bname, r) in perm_oof]
        if not ev:
            continue
        for sname, keep in segs.items():
            b_s, b_r = means(perm_base, keep)
            m = [means(e, keep) for e in ev]
            ds = [b_s - a for a, _ in m]
            dr = [r - b_r for _, r in m]
            rows.append({"묶음": bname, "feature수": int(len(bcols)),
                         "구간": sname, "반복": len(ev),
                         "성공률하락": float(np.mean(ds)),
                         "하락최소": float(np.min(ds)),
                         "하락최대": float(np.max(ds)),
                         "regret증가": float(np.mean(dr)),
                         "기준성공률": b_s, "기준regret": b_r})
    if not rows:
        return pd.DataFrame()
    pi = pd.DataFrame(rows)
    pi["_o"] = pi["구간"].map({nm: i for i, nm in enumerate(segs)})
    pi = pi.sort_values(["_o", "성공률하락"], ascending=[True, False])
    return pi.drop(columns="_o")


def dump_worst(df, score, g, track, path, n, near=5.0, big=10.0):
    """2026-10-07 피드백: "정답만 생각하지 말고 오답인 애들도 정리해서 보기."

    2026-10-12 개정. 처음 판에는 두 가지 결함이 있었다.
      - **성공한 타겟까지 분류**해서 집계가 쓸모없었다(79%가 섞여 들어왔다)
      - "후보에 정답이 없음"이 **best 2.5 A**와 **best 50 A**를 한 칸에 담았다.
        전자는 "그나마 나은 후보조차 못 골랐다"이지 어쩔 수 없는 일이 아니다

    그래서 축을 둘로 나눈다.
      failure_kind  왜 틀렸나  (실패한 타겟만)
      miss_scale    얼마나 크게 빗나갔나

    군집 판정에는 cons_ligcluster_id(진짜 군집 번호)를 쓴다. 이 컬럼은 feature로는
    제외돼 있지만(임의의 번호라 가중치가 무의미) df에는 남아 있다. 비율로 대신하면
    크기가 같은 다른 군집을 같은 군집으로 세게 된다.
    """
    y = df["y_raw"].to_numpy(float)
    s_ = pd.Series(np.asarray(score, float))
    pick = s_.groupby(g.inv).idxmax().to_numpy()
    bestrow = pd.Series(-y if track == "ligand" else y).groupby(g.inv).idxmax().to_numpy()
    picked, best = y[pick], y[bestrow]
    n_good = pd.Series((y < 2.0).astype(float)).groupby(g.inv).sum().to_numpy()

    out = pd.DataFrame({"target_id": g.uniq, "regret": picked - best,
                        "picked_rmsd": picked, "best_rmsd": best,
                        "n_good_candidates": n_good.astype(int)})
    out["is_success"] = (picked < 2.0) if track == "ligand" else np.nan
    for col in ("model", "seed", "sample"):
        if col in df.columns:
            out["picked_" + col] = df[col].to_numpy()[pick]
            out["best_" + col] = df[col].to_numpy()[bestrow]
    if "performance_group" in df.columns:
        out["performance_group"] = df["performance_group"].to_numpy()[pick]

    # --- 군집 관계 -------------------------------------------------------
    same = largest_pick = largest_best = None
    if "cons_ligcluster_id" in df.columns:
        cid = pd.to_numeric(df["cons_ligcluster_id"], errors="coerce").to_numpy()
        fr = (df["cons_ligcluster_frac"].fillna(0).to_numpy(float)
              if "cons_ligcluster_frac" in df.columns else np.zeros(len(df)))
        mx = pd.Series(fr).groupby(g.inv).max().to_numpy()
        out["picked_cluster_id"] = cid[pick]
        out["best_cluster_id"] = cid[bestrow]
        out["picked_cluster_frac"] = fr[pick]
        out["best_cluster_frac"] = fr[bestrow]
        out["largest_cluster_frac"] = mx
        same = (cid[pick] == cid[bestrow]) & ~np.isnan(cid[pick])
        largest_pick = np.isclose(fr[pick], mx)
        largest_best = np.isclose(fr[bestrow], mx)

    # --- 왜 틀렸나 (실패한 타겟만) ---------------------------------------
    kind = np.full(g.n, "", dtype=object)
    fail = picked >= 2.0 if track == "ligand" else np.ones(g.n, bool)
    kind[~fail] = "정답"
    if same is None:
        kind[fail] = "군집 정보 없음"
    else:
        kind[fail & same] = "같은 군집 안에서 틀림"
        kind[fail & ~same & largest_pick & ~largest_best] = "다수결 실패 — 소수파가 정답"
        kind[fail & ~same & ~largest_pick & largest_best] = "소수파를 골라 틀림"
        kind[fail & ~same & ~largest_pick & ~largest_best] = "둘 다 소수 군집"
    # 고를 게 없었던 경우가 위 판정보다 우선한다
    kind[fail & (best >= near)] = "정답권 없음 — 전부 멀다"
    kind[fail & (best >= 2.0) & (best < near)] = "정답권 없음 — 근접 후보 있었음"
    out["failure_kind"] = kind

    # --- 얼마나 크게 빗나갔나 -------------------------------------------
    scale = np.full(g.n, "", dtype=object)
    scale[fail & (picked < near)] = "근접 (2~%g A)" % near
    scale[fail & (picked >= near) & (picked < big)] = "중간 (%g~%g A)" % (near, big)
    scale[fail & (picked >= big)] = "완전히 빗나감 (%g A+)" % big
    out["miss_scale"] = scale

    out = out.sort_values("regret", ascending=False)
    out.to_csv(path, index=False)
    bad = out[out["failure_kind"] != "정답"]
    cross = (pd.crosstab(bad["failure_kind"], bad["miss_scale"])
             if len(bad) else pd.DataFrame())
    return out.head(n), bad["failure_kind"].value_counts(), cross, int(len(bad))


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
    cols = ["regret", "success", "near_oracle", "spearman"]
    cols += [c for c in ev.columns if c.startswith(("success@", "regret@"))]
    for c in cols:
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
    # 2026-10-07 피드백: 실무의 기본값은 무작위가 아니라 "가장 큰 군집의 중심
    # 후보를 고른다"이다. 하한을 무작위로 두면 우리 성적이 실제보다 좋아 보이고
    # "무작위->oracle 간격의 N%" 같은 표현의 분모가 부풀려진다.
    #
    # 1순위 = 리간드 군집 비율(큰 군집), 2순위 = 그 안에서 중심(나머지와 평균
    # 거리가 가장 짧은 후보). 2순위는 타겟 내 백분위라 0~1이고 1000으로 나누므로,
    # 후보 100개 기준 군집 비율의 최소 차이(0.01)를 절대 넘지 못한다 = 사전식 정렬.
    if "cons_ligcluster_frac" in df:
        frac = df["cons_ligcluster_frac"].fillna(0).to_numpy(float)
        b["최대 군집 (무작위로 가름)"] = frac
        if "cons_ligscrmsd_pocket_mean_all" in df:
            d = df["cons_ligscrmsd_pocket_mean_all"]
            centre = (-d.fillna(d.max())).groupby(df["target_id"]).rank(pct=True)
            b["최대 군집의 중심"] = frac + centre.to_numpy(float) / 1000.0
    if "cons_is_medoid" in df:
        b["medoid 하나"] = df["cons_is_medoid"].fillna(0).to_numpy(float)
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
