#!/usr/bin/env python3
"""
저장된 scoring function을 구조가 알려지지 않은 타겟의 후보들에 적용해, 어느
후보를 고를지 알려준다.

이 프로젝트의 최종 산출물이다. 정답 구조도, label도, PLINDER 주석도 쓰지
않는다. 입력은 학습 때와 똑같이 예측 결과 자체에서 만든 표 세 개다.

    1_parse_candidates.py  ->  후보 표    (생성 모델 confidence, 구조 기하)
    2_consensus.py         ->  합의도 표  (후보들끼리 얼마나 일치하는가)
    (archive/physics_features.py -> 물리 표. 판정 결과 제외됐다)

여기에 `4_train_full.py --save-model`이 쓴 모델 JSON이 더해진다.

    점수 = Σ_j w_j * (f_j - 이 타겟 후보들의 평균_j) / 척도_j

평균을 그 타겟의 후보들에서 구하는 이유는, 이 점수가 언제나 한 타겟 안의
후보끼리만 비교하기 때문이다. 타겟마다 더해지는 상수는 순위를 바꾸지 않는다.
결측값은 학습 때 기록한 중앙값으로 채우고 척도도 학습 때 값을 쓰므로, 새
타겟도 학습 데이터와 똑같은 방식으로 변환된다.

분명히 해둘 점 두 가지.
  * 후보는 집합으로 들어와야 한다. 순위를 가르는 힘의 대부분이 합의도에서
    나오므로, 구조 하나만 떼어 점수를 매기는 용도가 아니다.
  * 후보는 학습 때와 같은 방식으로 생성해야 한다(같은 생성 모델, 비슷한
    개수). 모델 파일이 두 조건을 기록해 두며, 다르면 이 스크립트가 경고한다.

사용법
------
    python pipeline/5_score_candidates.py --model out/models/model_ligand_20.json \\
        --candidates <후보 CSV> --consensus <합의도 CSV> -o <결과 CSV>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

def _load(mod_name, file_name):
    """단계 번호로 시작하는 파일은 `import 1_...`이 문법 오류라 그냥 가져올 수
    없다. 파일 경로로 직접 읽어 모듈로 만든다. sys.modules에 넣어 두므로 같은
    파일을 두 번 읽지 않는다."""
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(
        mod_name, Path(__file__).resolve().parent / file_name)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod

prepare_features = _load("train_full", "4_train_full.py").prepare_features


def read_inputs(args):
    df = pd.read_csv(args.candidates, low_memory=False)
    dup = ("target_id", "model", "seed", "sample")
    for path in (args.consensus, args.physics):
        if not path:
            continue
        if not Path(path).is_file():
            raise SystemExit("no such file: %s" % path)
        other = pd.read_csv(path, low_memory=False)
        df = df.merge(other.drop(columns=[c for c in dup if c in other]),
                      on="candidate_id", how="left")
    return prepare_features(df)


def score(df, model, allow_missing=False):
    feats = [f["name"] for f in model["features"]]
    w = np.array([f["weight"] for f in model["features"]])
    med = np.array([f["median"] for f in model["features"]])
    sd = np.array([f["scale"] for f in model["features"]])

    # 학습 때 중앙값으로 채운 feature는 순위에 아무 기여도 하지 않는다. 그래서
    # feature가 많이 빠진 채로 돌리면 점수처럼 보이지만 아무것도 가리지 못하는
    # 값이 나온다. 기본값을 거부로 둔다. feature가 없다는 건 타겟이 어려운 게
    # 아니라 입력 표를 잘못 줬다는 뜻이다.
    missing = [c for c in feats if c not in df.columns]
    if missing:
        msg = ("%d of %d features are not in the input tables, e.g. %s"
               % (len(missing), len(feats), missing[:5]))
        if not allow_missing:
            raise SystemExit(
                "refusing to score: " + msg
                + "\n  check that --candidates / --consensus / --physics point at "
                  "the right files (one per kind, for THIS target).\n"
                  "  --allow-missing-features overrides this, but the ranking then "
                  "ignores those features.")
        print("WARNING: " + msg + "\n  they are filled with their training "
              "medians, so they do not affect the ranking", file=sys.stderr)
        df = pd.concat([df, pd.DataFrame(np.nan, index=df.index,
                                         columns=missing)], axis=1)

    X = df[feats].apply(pd.to_numeric, errors="coerce").values.astype(float)
    nan_frac = float(np.isnan(X).mean())
    if nan_frac > 0.5 and not allow_missing:
        raise SystemExit("refusing to score: %.0f%% of the feature values are "
                         "missing. The input tables do not look like the output "
                         "of parse_candidates.py / consensus.py for this target."
                         % (100 * nan_frac))
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])

    grp = df["target_id"].values if "target_id" in df else np.zeros(len(df))
    means = pd.DataFrame(X).groupby(grp).transform("mean").values
    s = ((X - means) / sd) @ w

    out = pd.DataFrame({c: df[c] for c in ("candidate_id", "target_id", "model",
                                           "seed", "sample") if c in df})
    out["score"] = s
    out["rank"] = out.groupby(grp)["score"].rank(ascending=False,
                                                 method="first").astype(int)
    out["n_candidates"] = out.groupby(grp)["score"].transform("size").astype(int)
    out = out.sort_values(["target_id", "rank"] if "target_id" in out else ["rank"])
    return out, {"n_features": len(feats), "n_features_missing": len(missing),
                 "nan_fraction_before_impute": round(nan_frac, 4)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--candidates", required=True, type=Path)
    ap.add_argument("--consensus", type=Path)
    ap.add_argument("--physics", type=Path)
    ap.add_argument("-o", "--out", required=True, type=Path)
    ap.add_argument("--allow-missing-features", action="store_true",
                    help="feature가 없어도 학습 때 중앙값으로 채워서 점수를 "
                         "낸다(그 feature는 순위에 영향을 주지 못한다). "
                         "기본값은 일부러 꺼 둔다")
    args = ap.parse_args(argv)

    model = json.loads(Path(args.model).read_text(encoding="utf-8"))
    df = read_inputs(args)
    out, info = score(df, model, args.allow_missing_features)

    print("model: track=%s, %d features, trained on %d targets (%s)"
          % (model["track"], info["n_features"], model["n_targets"],
             model["created"]))
    print("input: %d candidates, %d target(s); features absent %d, "
          "missing values %.1f%%"
          % (len(df), out["target_id"].nunique() if "target_id" in out else 1,
             info["n_features_missing"], 100 * info["nan_fraction_before_impute"]))

    want = model.get("candidates_per_target_in_training")
    small = out.groupby("target_id")["n_candidates"].first() if "target_id" in out \
        else pd.Series([len(df)])
    if want and (small < 0.5 * want).any():
        print("WARNING: trained with ~%d candidates per target; %d target(s) here "
              "have fewer than half that. Agreement features carry most of the "
              "signal, so expect the ranking to be weaker."
              % (want, int((small < 0.5 * want).sum())), file=sys.stderr)
    gens = set(df["model"].unique()) if "model" in df else set()
    # 모델 파일이 학습에 쓴 생성 모델을 적어 두면 그것을 쓴다. 옛 모델 파일에는
    # 이 항목이 없어서 feature 이름으로 추측하는데, 그때는 선별에서 살아남은
    # is_* 만 보이므로 실제보다 적게 나온다(경고가 잘못 뜬다)
    trained_gens = set(model.get("generators") or
                       {f["name"][3:] for f in model["features"]
                        if f["name"].startswith("is_")})
    if gens and trained_gens and gens != trained_gens:
        print("WARNING: generators here %s differ from training %s"
              % (sorted(gens), sorted(trained_gens)), file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    top = out[out["rank"] == 1]
    print("\npicked candidate per target:")
    print(top.head(20).to_string(index=False))
    if len(top) > 20:
        print("... %d targets total" % len(top))
    print("\nwrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
