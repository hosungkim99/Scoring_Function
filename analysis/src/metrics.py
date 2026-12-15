"""공통 채점. 지표 정의는 ../../shared/src/eval_core.py 의 것을 **그대로 가져다 쓴다**.

여기서 다시 구현하지 않는다. 다시 구현하면 미세하게 달라지고, 그 순간 과거 수치와
대조할 수 없게 된다. evaluate() 를 import 해서 쓰는 것이 유일한 안전장치다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_SF = Path(__file__).resolve().parents[2]
for _p in (_SF / "shared" / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_core import Groups, evaluate            # noqa: E402

import contract                                   # noqa: E402

AT_K = (3, 5, 10)


def score_predictions(pred, labels, split, which="test", at_k=AT_K,
                      eligible_only=True, name="model"):
    """예측 하나를 고정 분할 위에서 채점한다.

    which 는 'test' | 'dev' | 'all'. eligible_only 를 켜면 라벨이 아예 없는 계를
    뺀다 (3세대의 eligible 열 그대로). 돌려주는 것은 (계별 표, 한 줄 요약)."""
    contract.validate_predictions(pred, name)

    keep = split if which == "all" else split[split["split"] == which]
    if eligible_only:
        keep = keep[keep["eligible"]]
    sys_ok = set(keep["system_id"])

    df = pred[pred["system_id"].isin(sys_ok)].merge(
        labels, on=["system_id", "pose_id"], how="inner")
    df = df[df["y_raw"].notna()]
    if df.empty:
        raise ValueError("%s: 채점할 행이 없다 (분할·라벨 join 결과 0행)" % name)

    # 점수가 전부 비어 있는 계는 순위를 매길 수 없다. 조용히 0점으로 치면 그 계가
    # 실패로 집계되어 비교가 왜곡되므로, 빼고 몇 개를 뺐는지 남긴다.
    n_sys_in = df["system_id"].nunique()
    ok = df.groupby("system_id")["score"].transform(lambda v: v.notna().any())
    df = df[ok & df["score"].notna()]
    dropped = n_sys_in - df["system_id"].nunique()
    if dropped:
        print("  주의: %s — 점수가 전부 빈 계 %d개를 뺐다 (%d개 중)"
              % (name, dropped, n_sys_in))
    if df.empty:
        raise ValueError("%s: 점수가 전부 비었다" % name)

    df = df.rename(columns={"system_id": "target_id"}).reset_index(drop=True)
    g = Groups(df["target_id"].values)
    per = evaluate(df, df["score"].values, g, "ligand", at_k=at_k)
    per.insert(0, "method", name)
    per.insert(1, "split", which)
    sm = summarise(per, name, which)
    sm["n_systems_dropped_no_score"] = int(dropped)
    return per, sm


def summarise(per, name="model", which="test"):
    """계별 표를 한 줄로. 평균과 표준오차를 같이 둔다 — 차이를 눈대중하지 않기 위함이다."""
    cols = [c for c in per.columns
            if c in ("regret", "success", "near_oracle", "spearman")
            or c.startswith(("success@", "regret@"))]
    row = {"method": name, "split": which, "n_systems": int(len(per))}
    for c in cols:
        v = per[c].astype(float)
        row[c] = float(v.mean())
        row[c + "_se"] = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan
    return pd.DataFrame([row])


def paired_bootstrap(per_a, per_b, metric="success", n_boot=2000, seed=0):
    """같은 계를 짝지어 차이의 95% 구간을 낸다. 계를 직접 재추출한다.

    두 방법이 같은 계를 봤으므로 짝비교가 맞다. 독립 표본으로 보면 구간이 넓어져
    있는 차이를 놓친다."""
    a = per_a.set_index("target_id")[metric].astype(float)
    b = per_b.set_index("target_id")[metric].astype(float)
    common = a.index.intersection(b.index)
    d = (a.loc[common] - b.loc[common]).values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"metric": metric, "n_systems": int(len(common)),
            "diff": float(d.mean()), "lo": float(lo), "hi": float(hi),
            "P(A better)": float(np.mean(boots > 0))}
