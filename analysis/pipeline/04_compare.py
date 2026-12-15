#!/usr/bin/env python3
"""세 가지 비교 범위의 표를 만든다.

    ① 같은 기반 모델끼리      설정만 다른 경우
    ② 전체 모델끼리          4,603계 판은 Linear · XGBoost, test 판은 GNN 까지
    ③ 기반 모델만 다른 경우    feature set 이 같아 **모델 효과만** 남는 비교

차이는 평균만 보지 않고 **같은 계를 짝지어** 부트스트랩 구간을 낸다. 두 방법이 같은
4,603개 계를 봤으므로 짝비교가 맞다. 독립 표본으로 보면 구간이 넓어져 있는 차이를
놓친다.

**② 가 두 벌인 이유**는 out/compare/gnn_in_scope2.md 에 적는다. GNN 은 고정 분할의
dev 로 학습했으므로 dev 계의 점수는 제 답을 보고 낸 것이다. 모든 계열에게 똑같이
처음인 계는 test 923계뿐이라, 계열끼리 맞댈 때는 축을 거기로 좁힌다.

    python pipeline/04_compare.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SELF = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SELF / "src"))

METRICS = ["success", "regret", "near_oracle", "spearman"]


def load_runs(cfg):
    runs = {}
    for name, rel in cfg["source_runs"].items():
        p = SELF / rel
        if not p.exists():
            raise SystemExit("원본이 없다: %s" % p)
        d = pd.read_csv(p)
        runs[name] = d
        print("  읽음 %-6s %7d행 · 방법 %d개 · 계 %d개"
              % (name, len(d), d["method"].nunique(), d["target_id"].nunique()))
    return runs


def load_scored(rel):
    """03번 채점기가 낸 계별 표. per_target_all.csv 와 열이 같아 그대로 붙는다."""
    p = SELF / rel
    if not p.exists():
        raise SystemExit("채점 결과가 없다: %s — 03번을 먼저 돌린다." % p)
    d = pd.read_parquet(p)
    if "split" in d.columns:
        d = d.drop(columns=["split"])
    print("  읽음 채점  %7d행 · 방법 %d개 · 계 %d개"
          % (len(d), d["method"].nunique(), d["target_id"].nunique()))
    return d


def frozen_test_systems(rel, eligible_only=True):
    """고정 분할의 test 계. GNN 이 학습에도 모델 선택에도 쓰지 않은 계다."""
    fz = pd.read_parquet(SELF / rel)
    sel = fz["cv_fold"] < 0
    if eligible_only:
        sel &= fz["eligible"].astype(bool)
    return set(fz.loc[sel, "system_id"])


def common_systems(d):
    """모든 방법이 점수를 낸 계만 남긴다. 짝비교는 같은 계 위에서만 뜻이 있다."""
    per = d.groupby("method")["target_id"].apply(set)
    keep = set.intersection(*per.tolist())
    return keep


def check_methods(runs, cfg):
    """설정에 적힌 방법이 실제로 있는지 먼저 본다. 없으면 조용히 빠지지 않고 멈춘다."""
    missing = []
    for grp, spec in cfg["within_model"].items():
        have = set(runs[spec["run"]]["method"])
        missing += [(grp, spec["run"], m) for m in spec["methods"] if m not in have]
    for pair in cfg["same_features_diff_model"]:
        have = set(runs[pair["run"]]["method"])
        missing += [(pair["label"], pair["run"], m)
                    for m in (pair["a"], pair["b"]) if m not in have]
    have = set(runs[cfg["across_models"]["run"]]["method"])
    if cfg["across_models"]["baseline"] not in have:
        missing.append(("across_models", cfg["across_models"]["run"],
                        cfg["across_models"]["baseline"]))
    if missing:
        for g, r, m in missing:
            print("  없음: [%s] %s 에 '%s'" % (g, r, m))
        raise SystemExit("설정에 적힌 방법 %d개를 찾지 못했다." % len(missing))
    print("  설정의 방법 이름 전부 확인됨")


def summarise(d, methods=None):
    sub = d if methods is None else d[d["method"].isin(methods)]
    cols = [c for c in sub.columns if c in METRICS or c.startswith(("success@", "regret@"))]
    g = sub.groupby("method")
    out = g[cols].mean()
    out["n_systems"] = g.size()
    for m in METRICS:
        if m in cols:
            out[m + "_se"] = g[m].std(ddof=1) / np.sqrt(g.size())
    return out.reset_index()


def paired(d, a, b, metric="success", n_boot=2000, seed=0):
    """A - B 의 짝 부트스트랩 구간. 계를 직접 재추출한다."""
    pa = d[d["method"] == a].set_index("target_id")[metric].astype(float)
    pb = d[d["method"] == b].set_index("target_id")[metric].astype(float)
    common = pa.index.intersection(pb.index)
    diff = (pa.loc[common] - pb.loc[common]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"A": a, "B": b, "metric": metric, "n_systems": int(len(common)),
            "A_mean": float(pa.loc[common].mean()), "B_mean": float(pb.loc[common].mean()),
            "diff": float(diff.mean()), "lo": float(lo), "hi": float(hi),
            "P(A better)": float(np.mean(boots > 0)),
            "significant": bool(lo > 0 or hi < 0)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=SELF / "configs" / "compare.yaml")
    ap.add_argument("--out", type=Path, default=SELF / "out" / "compare")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    runs = load_runs(cfg)
    check_methods(runs, cfg)
    a.out.mkdir(parents=True, exist_ok=True)
    met, nb, sd = cfg["metric"], cfg["n_boot"], cfg["seed"]

    # ① 같은 기반 모델끼리
    rows = []
    for grp, spec in cfg["within_model"].items():
        d = runs[spec["run"]]
        s = summarise(d, spec["methods"])
        # groupby 는 이름순으로 정렬한다. top-1 · top-3 · top-10 처럼 **뜻이 있는
        # 순서**가 설정에 적혀 있으므로 그 순서를 되살린다.
        s = s.set_index("method").loc[spec["methods"]].reset_index()
        s.insert(0, "group", grp)
        s.insert(1, "run", spec["run"])
        s.insert(2, "order", range(len(s)))
        # 그 묶음 안에서 가장 좋은 것을 기준으로 짝비교
        best = s.loc[s[met].idxmax(), "method"]
        s["vs_best_diff"] = np.nan
        s["vs_best_lo"] = np.nan
        s["vs_best_hi"] = np.nan
        for i, m in enumerate(s["method"]):
            if m == best:
                continue
            r = paired(d, m, best, met, nb, sd)
            s.loc[s.index[i], ["vs_best_diff", "vs_best_lo", "vs_best_hi"]] = \
                [r["diff"], r["lo"], r["hi"]]
        s["best_in_group"] = s["method"] == best
        rows.append(s)
    scope1 = pd.concat(rows, ignore_index=True)
    scope1.to_csv(a.out / "scope1_within_model.csv", index=False)

    # ③ 기반 모델만 다른 경우
    rows = []
    for pair in cfg["same_features_diff_model"]:
        d = runs[pair["run"]]
        for m in METRICS:
            r = paired(d, pair["a"], pair["b"], m, nb, sd)
            r["label"] = pair["label"]
            r["run"] = pair["run"]
            rows.append(r)
    scope3 = pd.DataFrame(rows)[["label", "run", "metric", "A", "B", "n_systems",
                                 "A_mean", "B_mean", "diff", "lo", "hi",
                                 "P(A better)", "significant"]]
    scope3.to_csv(a.out / "scope3_same_features.csv", index=False)

    # ② 전체 모델끼리
    am = cfg["across_models"]
    d = runs[am["run"]]
    # 동점이 많다. 안정 정렬이라야 돌릴 때마다 순서가 같다.
    s = summarise(d).sort_values(met, ascending=False, kind="mergesort")
    s = s[s["method"] != "oracle"]
    base = am["baseline"]
    rows = []
    for m in s["method"].head(am["top_n"]):
        if m == base:
            continue
        rows.append(paired(d, m, base, met, nb, sd))
    scope2 = s.head(am["top_n"]).merge(
        pd.DataFrame(rows).rename(columns={"A": "method"})[
            ["method", "diff", "lo", "hi", "P(A better)", "significant"]],
        on="method", how="left")
    scope2.insert(0, "run", am["run"])
    scope2.to_csv(a.out / "scope2_across_models.csv", index=False)

    # ②-고정 test — GNN 까지 한 축에 올린다.
    #
    # 4,603계 판에는 GNN 을 못 올린다. GNN 은 고정 분할의 dev 로 학습했으므로
    # dev 계의 점수는 제 답을 보고 낸 것이다. test 923계만이 모든 계열에게
    # 똑같이 처음 보는 계다. 그래서 축을 test 로 좁히고 거기에 다 올린다.
    ft = cfg.get("across_models_frozen_test")
    scope2b = None
    if ft:
        keep = frozen_test_systems(ft["frozen_split"], ft.get("eligible_only", True))
        d1 = runs[ft["run"]]
        d1 = d1[d1["target_id"].isin(keep)]
        d2 = load_scored(ft["scored"])
        d2 = d2[d2["target_id"].isin(keep)]
        dft = pd.concat([d1, d2], ignore_index=True)
        # 계열마다 그래프가 없어 빠진 계가 조금씩 다르다. 교집합만 쓴다.
        common = common_systems(dft)
        dropped = len(keep) - len(common)
        dft = dft[dft["target_id"].isin(common)]
        print("  ②-고정 test: 계 %d (eligible test %d 중 %d개는 한 계열이라도 "
              "점수가 없어 뺌) · 방법 %d개"
              % (len(common), len(keep), dropped, dft["method"].nunique()))

        s2 = summarise(dft).sort_values(met, ascending=False, kind="mergesort")
        s2 = s2[s2["method"] != "oracle"]
        base2 = ft["baseline"]
        pick = list(s2["method"].head(ft["top_n"]))
        for m in ft.get("must_include", []):          # GNN 이 20위 밖이어도 보여준다
            if m not in set(s2["method"]):
                raise SystemExit("②-고정 test 에 '%s' 가 없다." % m)
            if m not in pick:
                pick.append(m)
        if base2 not in pick:
            pick.append(base2)
        rows = [paired(dft, m, base2, met, nb, sd) for m in pick if m != base2]
        scope2b = s2[s2["method"].isin(pick)].merge(
            pd.DataFrame(rows).rename(columns={"A": "method"})[
                ["method", "diff", "lo", "hi", "P(A better)", "significant"]],
            on="method", how="left")
        scope2b.insert(0, "n_common", len(common))
        scope2b.to_csv(a.out / "scope2b_across_models_frozen_test.csv", index=False)

    (a.out / "gnn_in_scope2.md").write_text("""# GNN 을 ② 에 올리는 법 — 축을 test 로 좁힌다

## 전에 못 올렸던 이유와, 그중 틀렸던 것

두 가지를 들었었다. 하나는 사실이 아니었다.

**"포즈별 예측값이 없다" — 틀렸다.** `GNN_based/out/evaluate_ranking*/` 에
`{split}_predictions_{실험}.csv` 가 있고 `system_id · pose_id · pred_score` 를 담는다.
`out/train_gnn/*/` 만 보고 없다고 단정했던 것이다. 열 이름과 pose_id 표기만 다르고,
`analysis/pipeline/02b_import_gnn_predictions.py` 가 규격으로 옮긴다.

**"분할이 다르다" — 사실이었고, 이것이 진짜 장벽이었다.** GNN 은 자기 분할
(train 3,221 / val 427 / test 393)로 돌았다. 그 test 393계 중 고정 분할의 test 와
겹치는 것은 **79계뿐**이고, 나머지 314계는 다른 계열이 학습에 쓴 계다.

## 어떻게 풀었나 — 고정 분할로 다시 학습

저장된 가중치로 4,603계를 그냥 추론하면 안 된다. GNN 이 학습에 쓴 계가 섞여
누수다. 그래서 분할을 맞춰 처음부터 다시 돌린다.

    GNN_based/pipeline/01_split/make_frozen_split.py   고정 분할 -> GNN 분할 형식
    GNN_based/pipeline/03_train/shell/run_train_frozen.sh    그 분할로 재학습
    GNN_based/pipeline/04_eval/shell/run_eval_frozen.sh      test 923계 예측 덤프
    analysis/pipeline/02b_import_gnn_predictions.py           규격으로 옮김

새로 쪼개지 않는다. 기존 포즈 표의 `split` 열만 다시 매기므로 특징 추출
(`graphs.bin`)을 건드리지 않는다. 가른 방식:

    test   cv_fold = -1        923계   학습에도 모델 선택에도 쓰지 않는다
    val    cv_fold = 4         694계   조기 종료용. dev 안에서만 뗀다
    train  cv_fold = 0 ~ 3   2,986계

누수 확인도 같이 한다. `prepare_splits.py` 의 서열 클러스터 1,437개 중
고정 분할의 dev 와 test 양쪽에 걸친 것은 **0개**다.

## 그래서 ② 가 두 벌이다

| 표 | 계 | 올라가는 것 | 쓰임 |
|---|---|---|---|
| `scope2_across_models.csv` | 4,603 | Linear · XGBoost · 기준선 | 방법이 많아 순위를 넓게 본다 |
| `scope2b_across_models_frozen_test.csv` | test 교집합 | **+ GNN** | 계열끼리 맞대는 자리 |

4,603계 판에 GNN 을 못 올리는 것은 여전하다. GNN 은 고정 분할의 dev 로 학습했으니
dev 계의 점수는 제 답을 보고 낸 것이다. test 923계만이 **모든 계열에게 똑같이 처음
보는 계**다. 그래서 축을 test 로 좁히고 거기에 다 올린다.

test 안에서도 계열마다 빠진 계가 조금씩 다르다 — GNN 은 그래프가 없는 계를 못 센다.
그래서 **모든 방법이 점수를 낸 계의 교집합**만 쓴다. 그 수는 표의 `n_common` 에 있다.
""", encoding="utf-8")

    meta = {"config": str(a.config), "metric": met, "n_boot": nb, "seed": sd,
            "scope1_rows": int(len(scope1)), "scope2_rows": int(len(scope2)),
            "scope3_rows": int(len(scope3)),
            "scope2b_rows": int(len(scope2b)) if scope2b is not None else 0,
            "scope2b_n_common": int(scope2b["n_common"].iloc[0])
                                if scope2b is not None and len(scope2b) else 0,
            "note": "지표 정의는 shared/src/eval_core.py 의 evaluate() 와 같다. "
                    "03번 채점기가 evalA 공개 수치를 4,603계 전부에서 재현함(selfcheck)."}
    (a.out / "compare_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("  썼음: scope1 %d행 · scope2 %d행 · scope2b %d행 · scope3 %d행 "
          "+ gnn_in_scope2.md"
          % (len(scope1), len(scope2),
             0 if scope2b is None else len(scope2b), len(scope3)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
