#!/usr/bin/env python3
"""이미 나온 per_target_all.csv 로 짝 bootstrap 구간을 다시 낸다.

4_train_full.py 를 통째로 다시 돌리지 않고, 원하는 두 방법의 차이와 95% 구간만
계산한다. 타겟 단위로 복원추출하며 **모든 방법에 같은 재추출을 적용**한다
(짝비교). 본 스크립트의 bootstrap은 4_train_full.py 의 것과 같은 방식이다.

  python pipeline/paired_ci.py --per-target ../Linear_based/out/models/evalA/per_target_all.csv \\
      --pair "ridge decorr top-20 (alpha=100)" "최대 군집의 중심"

  # 모든 방법을 하나의 기준선과 비교
  python pipeline/paired_ci.py --per-target ... --vs "최대 군집의 중심"

  # performance_group 별로 나눠 보기
  python pipeline/paired_ci.py --per-target ... --vs "최대 군집의 중심" \\
      --target-master <경로>/target_master.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ("success", "regret")


def load_matrix(path, metric):
    """method x target 행렬. 열 순서는 모든 방법에서 같다."""
    df = pd.read_csv(path, low_memory=False)
    if metric not in df.columns:
        sys.exit("%s 컬럼이 없다: %s" % (metric, path))
    m = df.pivot_table(index="method", columns="target_id", values=metric,
                       aggfunc="first")
    return m


def paired(mat, a, b, n_boot, seed, metric, keep=None):
    if a not in mat.index or b not in mat.index:
        return None
    cols = mat.columns if keep is None else [c for c in mat.columns if c in keep]
    va = mat.loc[a, cols].to_numpy(float)
    vb = mat.loc[b, cols].to_numpy(float)
    ok = ~(np.isnan(va) | np.isnan(vb))
    va, vb = va[ok], vb[ok]
    if len(va) < 50:
        return None
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(va), size=(n_boot, len(va)))   # 같은 재추출을 둘에
    da = va[draws].mean(axis=1) - vb[draws].mean(axis=1)
    lo, hi = np.percentile(da, [2.5, 97.5])
    better = float(np.mean(da > 0) if metric == "success" else np.mean(da < 0))
    return {"n_targets": int(len(va)), "A_mean": float(va.mean()),
            "B_mean": float(vb.mean()),
            "diff": float(da.mean()), "lo": float(lo), "hi": float(hi),
            "P(A better)": better,
            "판정": "A 우세" if (lo > 0 if metric == "success" else hi < 0)
                    else ("B 우세" if (hi < 0 if metric == "success" else lo > 0)
                          else "구간이 0을 포함 — 차이 없음")}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-target", type=Path, required=True)
    ap.add_argument("--pair", nargs=2, action="append", default=[],
                    metavar=("A", "B"))
    ap.add_argument("--vs", default="", help="이 기준선과 모든 방법을 비교한다")
    ap.add_argument("--target-master", type=Path, default=None,
                    help="performance_group 별로도 나눠 본다")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260922)
    ap.add_argument("-o", "--out", type=Path, default=None)
    args = ap.parse_args()

    subsets = {"전체": None}
    if args.target_master and args.target_master.is_file():
        tm = pd.read_csv(args.target_master, low_memory=False)
        col = next((c for c in tm.columns if "performance_group" in c), None)
        if col and "system_id" in tm:
            pg = tm.set_index("system_id")[col]
            for grp, idx in pg.groupby(pg).groups.items():
                subsets[str(grp)] = set(idx)
            easy_hard = {"universally_easy", "universally_hard"}
            subsets["selection_matters"] = set(pg[~pg.isin(easy_hard)].index)

    rows = []
    for metric in METRICS:
        mat = load_matrix(args.per_target, metric)
        pairs = list(args.pair)
        if args.vs:
            pairs += [[m, args.vs] for m in mat.index if m != args.vs]
        for a, b in pairs:
            for sname, keep in subsets.items():
                r = paired(mat, a, b, args.n_boot, args.seed, metric, keep)
                if r:
                    rows.append({"metric": metric, "subset": sname,
                                 "A": a, "B": b, **r})
    if not rows:
        sys.exit("비교할 쌍이 없다. --pair 또는 --vs 를 확인하라")
    out = pd.DataFrame(rows)
    out.insert(2, "비교", out.pop("A") + "  -  " + out.pop("B"))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    for metric in METRICS:
        sub = out[out["metric"] == metric]
        if len(sub):
            print("\n=== %s (타겟 단위 짝 bootstrap %d회) ===" % (metric, args.n_boot))
            print(sub.drop(columns=["metric"]).to_string(index=False,
                                                         float_format="%.4f"))
    if args.out:
        out.to_csv(args.out, index=False)
        print("\n저장: %s" % args.out)


if __name__ == "__main__":
    main()
