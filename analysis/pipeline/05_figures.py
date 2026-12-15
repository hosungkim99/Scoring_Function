#!/usr/bin/env python3
"""비교 결과를 그림으로 낸다. PNG 와 같은 수치의 CSV 를 함께 저장한다.

색은 **기반 모델에 고정**한다(Linear 파랑 · XGBoost 주황 · GNN 청록 · 기준선 회색).
그림마다 계열이 늘거나 줄어도 색을 다시 칠하지 않는다. 주황·청록은 흰 배경 대비가
3:1 에 못 미치므로 **직접 라벨을 붙이고 표를 같이 둔다**.

    python pipeline/05_figures.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SELF = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SELF / "src"))

import vizstyle as vz                             # noqa: E402

import matplotlib.pyplot as plt                   # noqa: E402


def short(m, n=34):
    m = str(m)
    return m if len(m) <= n else m[:n - 1] + "…"


def dotplot(ax, labels, vals, errs, colors, fmt="%.3f", pad=None):
    """가로 점 그림. 값이 좁은 구간에 몰려 있어 막대보다 점이 읽기 쉽다."""
    y = np.arange(len(labels))[::-1]
    for yi, v, e, c in zip(y, vals, errs, colors):
        if np.isfinite(e):
            ax.plot([v - e, v + e], [yi, yi], color=c, lw=2.0, alpha=0.45,
                    solid_capstyle="round", zorder=2)
        ax.plot([v], [yi], "o", ms=8, color=c, mec=vz.SURFACE, mew=2, zorder=3)
        # 점이 아니라 수염 끝을 기준으로 붙인다. 점 기준이면 글자가 수염을 덮는다.
        ax.annotate(fmt % v, (v + e if np.isfinite(e) else v, yi),
                    textcoords="offset points", xytext=(9, 0),
                    va="center", fontsize=9.5, color=vz.INK)
    ax.set_yticks(y)
    ax.set_yticklabels([short(l) for l in labels], fontsize=9.5)
    ax.grid(axis="y", visible=False)
    if pad:
        lo = min(np.asarray(vals) - np.nan_to_num(errs))
        hi = max(np.asarray(vals) + np.nan_to_num(errs))
        ax.set_xlim(lo - (hi - lo) * pad[0], hi + (hi - lo) * pad[1])


def legend_families(ax, fams):
    h = [plt.Line2D([], [], marker="o", ls="", ms=8, color=vz.FAMILY[f],
                    mec=vz.SURFACE, mew=1.5, label=f) for f in fams]
    ax.legend(handles=h, loc="lower right", ncol=len(h), fontsize=9.5)


# ─────────────────────────────────────────────────────── ①
def fig1_within_model(out, tabdir):
    s = pd.read_csv(SELF / "out/compare/scope1_within_model.csv")
    groups = [g for g in s["group"].unique() if g != "Ridge feature 묶음"]
    sizes = [(s["group"] == g).sum() for g in groups]
    rows = sum(sizes)

    # 칸마다 줄 수가 다르므로 높이를 줄 수에 비례해 준다. 그래야 점 간격이 고르다.
    # **x축을 하나로 묶는다.** 칸마다 축을 따로 주면 아주 작은 차이가 칸 폭을 꽉 채워
    # 큰 차이처럼 보인다. 축이 같아야 "정칙화 세기는 거의 영향이 없다"가 눈에 보인다.
    fig, axes = plt.subplots(len(groups), 1, sharex=True,
                             figsize=(8.8, 0.34 * rows + 0.62 * len(groups) + 1.2),
                             gridspec_kw={"height_ratios": sizes})
    axes = np.atleast_1d(axes)
    lo = float((s["success"] - s["success_se"]).min())
    hi = float((s["success"] + s["success_se"]).max())
    span = hi - lo
    for ax, g in zip(axes, groups):
        d = s[s["group"] == g].sort_values("order")
        cols = [vz.FAMILY[vz.family_of(m)] for m in d["method"]]
        dotplot(ax, list(d["method"]), d["success"].to_numpy(),
                d["success_se"].to_numpy(), cols)
        ax.set_xlim(lo - span * 0.06, hi + span * 0.14)
        ax.set_ylim(-0.6, len(d) - 0.4)
        ax.set_title(g, fontsize=11.5, fontweight="bold", color=vz.INK, loc="left", pad=6)
    axes[-1].set_xlabel("success (상위 1개가 2 Å 이내일 비율) · 수염은 ±1 표준오차")
    fig.suptitle("① 같은 기반 모델끼리 — 설정만 바꿨을 때", x=0.012, y=0.995,
                 ha="left", va="top", fontsize=14.5, fontweight="bold", color=vz.INK)
    fig.text(0.012, 0.962, "타겟 4,603개 · 네 칸의 x축은 같다 ·"
                           " 수염은 ±1 표준오차 · 순서는 configs/compare.yaml 그대로",
             ha="left", va="top", fontsize=9.5, color=vz.INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    s.to_csv(tabdir / "fig1_within_model.csv", index=False)
    return vz.save(fig, "fig1_within_model.png", out)


# ─────────────────────────────────────────────────────── ③
def fig2_model_effect(out, tabdir):
    s3 = pd.read_csv(SELF / "out/compare/scope3_same_features.csv")
    d = s3[s3["metric"] == "success"].reset_index(drop=True)
    n = len(d)
    fig, ax = plt.subplots(figsize=(9.6, 1.15 * n + 2.4))
    y = np.arange(n)[::-1].astype(float)
    for yi, r in zip(y, d.itertuples()):
        ax.plot([r.B_mean, r.A_mean], [yi, yi], color=vz.INK2, lw=1.6, alpha=0.45, zorder=1)
        ax.plot([r.B_mean], [yi], "o", ms=11, color=vz.LINEAR, mec=vz.SURFACE, mew=2, zorder=3)
        ax.plot([r.A_mean], [yi], "o", ms=11, color=vz.XGBOOST, mec=vz.SURFACE, mew=2, zorder=3)
        # 이름표는 점의 바깥쪽에 둔다. 안쪽에 두면 둘이 가까울 때 서로 겹친다.
        ax.annotate("Ridge %.4f" % r.B_mean, (r.B_mean, yi), xytext=(-13, 0),
                    textcoords="offset points", ha="right", va="center",
                    fontsize=10, color=vz.LINEAR)
        ax.annotate("XGBoost %.4f" % r.A_mean, (r.A_mean, yi), xytext=(13, 0),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=10, color=vz.XGBOOST)
        ax.annotate("차이 %+.4f   95%% 구간 %+.4f ~ %+.4f"
                    % (r.diff, r.lo, r.hi),
                    ((r.A_mean + r.B_mean) / 2, yi), xytext=(0, -20),
                    textcoords="offset points", ha="center", va="top",
                    fontsize=9.5, color=vz.INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(list(d["label"]), fontsize=11)
    ax.grid(axis="y", visible=False)
    lo = float(d[["A_mean", "B_mean"]].min().min())
    hi = float(d[["A_mean", "B_mean"]].max().max())
    span = hi - lo
    ax.set_xlim(lo - span * 0.95, hi + span * 0.95)
    ax.set_ylim(-0.70, n - 0.30)
    ax.set_xlabel("success · 같은 계를 짝지은 부트스트랩 2,000회 · 타겟 4,603개")
    ax.set_title("③ feature set 은 같고 기반 모델만 다를 때", fontsize=13,
                 fontweight="bold", color=vz.INK, loc="left", pad=52)
    ax.text(0.0, 1.075, "'중심화' 표현은 Ridge 와 입력이 완전히 같다 →"
                        " 둘의 차이가 곧 모델 효과다",
            transform=ax.transAxes, fontsize=10, color=vz.INK2, va="bottom")
    h = [plt.Line2D([], [], marker="o", ls="", ms=9, color=vz.FAMILY[f],
                    mec=vz.SURFACE, mew=1.5, label=f) for f in ("Linear", "XGBoost")]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0.0, 1.0),
              ncol=2, fontsize=10, borderaxespad=0.0, columnspacing=1.6)
    fig.tight_layout()
    d.to_csv(tabdir / "fig2_model_effect.csv", index=False)
    return vz.save(fig, "fig2_model_effect.png", out)


# ─────────────────────────────────────────────────────── ②
def fig3_across_models(out, tabdir):
    s = pd.read_csv(SELF / "out/compare/scope2_across_models.csv")
    s = s.sort_values("success", ascending=False, kind="mergesort")
    cols = [vz.FAMILY[vz.family_of(m)] for m in s["method"]]
    fig, ax = plt.subplots(figsize=(9.0, 0.42 * len(s) + 2.6))
    dotplot(ax, list(s["method"]), s["success"].to_numpy(), s["success_se"].to_numpy(),
            cols, pad=(0.12, 0.30))
    ax.set_xlabel("success · 수염은 ±1 표준오차 · 타겟 4,603개")
    vz.title(ax, "② 전체 모델끼리 — 4,603계 전부에서",
             "GNN 은 이 축에 없다. 고정 분할의 dev 로 학습해서 dev 계는 제 답을 보고"
             " 냈다 · GNN 까지 맞댄 것은 그림 7")
    fams = [f for f in ["Linear", "XGBoost", "기준선"]
            if f in {vz.family_of(m) for m in s["method"]}]
    legend_families(ax, fams)
    fig.tight_layout()
    s.to_csv(tabdir / "fig3_across_models.csv", index=False)
    return vz.save(fig, "fig3_across_models.png", out)


# ─────────────────────────────────────────────────────── ① feature 묶음
def fig4_feature_groups(out, tabdir):
    s = pd.read_csv(SELF / "out/compare/scope1_within_model.csv")
    d = s[s["group"] == "Ridge feature 묶음"].copy()
    name = {"ridge confidence only (alpha=100)": "confidence 만",
            "ridge structure only (alpha=100)": "structure 만",
            "ridge consensus only (alpha=100)": "consensus 만",
            "ridge confidence + structure (alpha=100)": "confidence + structure",
            "ridge all (alpha=100)": "전부"}
    d["short"] = d["method"].map(name).fillna(d["method"])
    d = d.sort_values("success", ascending=False, kind="mergesort")
    fig, ax = plt.subplots(figsize=(8.4, 0.52 * len(d) + 2.1))
    dotplot(ax, list(d["short"]), d["success"].to_numpy(), d["success_se"].to_numpy(),
            [vz.LINEAR] * len(d), pad=(0.16, 0.30))
    ax.set_xlabel("success · 수염은 ±1 표준오차")
    vz.title(ax, "① 같은 Ridge, feature 묶음만 바꿨을 때",
             "어느 묶음이 성능을 지고 있는지 — 모델이 아니라 입력의 기여를 가른다")
    fig.tight_layout()
    d.to_csv(tabdir / "fig4_feature_groups.csv", index=False)
    return vz.save(fig, "fig4_feature_groups.png", out)


# ─────────────────────────────────────────────────────── ③ 계별 차이
def fig5_paired_diff(out, tabdir):
    d = pd.read_csv(SELF / "../XGBoost_based/out/models/xgb/per_target_all.csv",
                    usecols=["target_id", "method", "regret", "success"])
    A, B = "xgb all (centred)", "ridge all (alpha=100)"
    a = d[d["method"] == A].set_index("target_id")
    b = d[d["method"] == B].set_index("target_id")
    common = a.index.intersection(b.index)
    dr = (a.loc[common, "regret"] - b.loc[common, "regret"]).to_numpy()
    ds = (a.loc[common, "success"] - b.loc[common, "success"]).to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.8))

    # 두 모델이 **같은 포즈를 고른** 타겟은 차이가 정확히 0 이고, 전체의 큰 몫을
    # 차지한다. 그대로 그리면 0 막대 하나가 나머지를 전부 가린다. 빼고 그리되
    # 몇 개를 뺐는지 축에 적는다.
    same = int(np.sum(np.isclose(dr, 0.0)))
    nz = dr[~np.isclose(dr, 0.0)]
    clip = 5.0
    over_lo = int(np.sum(nz < -clip))
    over_hi = int(np.sum(nz > clip))
    ax1.hist(np.clip(nz, -clip, clip), bins=61, color=vz.XGBOOST, alpha=0.9,
             edgecolor=vz.SURFACE, linewidth=0.6)
    # 0 바로 옆 칸이 2,300개를 넘고 꼬리는 한 자리 수다. 선형 눈금이면 꼬리가 바닥에
    # 붙어 보이지 않는다. 로그 눈금으로 두어 **양쪽 꼬리의 두께**를 읽게 한다.
    ax1.set_yscale("log")
    ax1.set_ylim(0.7, None)
    ax1.axvline(0, color=vz.INK2, lw=1.0, zorder=1, alpha=0.6)
    ax1.axvline(float(nz.mean()), color=vz.LINEAR, lw=2.2, zorder=4)
    ax1.annotate("평균 %+.3f Å" % nz.mean(), (float(nz.mean()), ax1.get_ylim()[1]),
                 xytext=(9, -6), textcoords="offset points", va="top",
                 fontsize=10, color=vz.LINEAR)
    ax1.set_xlabel("regret 차이 (XGBoost − Ridge, Å) · ±%g Å 로 자름 (왼쪽 %d · 오른쪽 %d)"
                   % (clip, over_lo, over_hi))
    ax1.set_ylabel("타겟 수 (로그 눈금)")
    vz.title(ax1, "고름이 갈린 타겟의 regret 차이",
             "두 모델이 같은 포즈를 고른 %s개는 뺐다 · 남은 %s개 · 0 보다 왼쪽이 XGBoost 우세"
             % ("{:,}".format(same), "{:,}".format(len(nz))))

    cat = pd.Series(ds).map({-1.0: "Ridge 만 성공", 0.0: "둘 다 같음", 1.0: "XGBoost 만 성공"})
    vc = cat.value_counts().reindex(["XGBoost 만 성공", "둘 다 같음", "Ridge 만 성공"])
    colors = [vz.XGBOOST, vz.INK2, vz.LINEAR]
    yb = np.arange(len(vc))[::-1]
    for yi, (lab, n), c in zip(yb, vc.items(), colors):
        ax2.barh([yi], [n], color=c, height=0.5, edgecolor=vz.SURFACE, linewidth=1.5)
        ax2.annotate("%s개  (%.1f%%)" % ("{:,}".format(int(n)), 100 * n / len(ds)), (n, yi),
                     xytext=(9, 0), textcoords="offset points", va="center",
                     fontsize=10.5, color=vz.INK)
    ax2.set_yticks(yb)
    ax2.set_yticklabels(list(vc.index), fontsize=10.5)
    ax2.grid(axis="y", visible=False)
    ax2.set_xlim(0, len(ds) * 1.26)
    ax2.set_xlabel("타겟 수 (전체 %s개)" % "{:,}".format(len(ds)))
    vz.title(ax2, "성공 여부가 갈린 타겟",
             "평균 차이 %+.4f 는 위아래 두 칸의 차이에서만 나온다" % ds.mean())
    fig.tight_layout()
    pd.DataFrame({"target_id": common, "regret_diff": dr, "success_diff": ds}) \
        .to_csv(tabdir / "fig5_paired_diff.csv", index=False)
    return vz.save(fig, "fig5_paired_diff.png", out)


# ─────────────────────────────────────────────────────── ② Top-k
def fig6_topk(out, tabdir):
    d = pd.read_csv(SELF / "../XGBoost_based/out/models/xgb/per_target_all.csv")
    pick = ["xgb all (centred)", "xgb all (pct)", "ridge all (alpha=100)",
            "최대 군집의 중심", "ranking_score (raw)"]
    ks = [1, 3, 5, 10]
    rows = []
    for m in pick:
        sub = d[d["method"] == m]
        if sub.empty:
            continue
        for k in ks:
            col = "success" if k == 1 else "success@%d" % k
            if col in sub:
                rows.append({"method": m, "k": k, "success": float(sub[col].mean())})
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    # 같은 계열 안에서는 선 모양으로 가른다. 기준선 둘이 모두 회색이라 색만으로는
    # 구별되지 않는다.
    style = {"xgb all (centred)": "-", "xgb all (pct)": "--",
             "ridge all (alpha=100)": "-", "최대 군집의 중심": "-",
             "ranking_score (raw)": ":"}
    ends = []
    for m, g in t.groupby("method", sort=False):
        c = vz.FAMILY[vz.family_of(m)]
        ax.plot(g["k"], g["success"], style.get(m, "-"), marker="o", ms=8, color=c,
                mec=vz.SURFACE, mew=1.8, label=short(m, 30))
        ends.append((float(g.iloc[-1]["k"]), float(g.iloc[-1]["success"]), c))
    # 끝값 이름표가 겹치지 않도록 위아래로 벌린다.
    ends.sort(key=lambda e: e[1])
    span = t["success"].max() - t["success"].min()
    minsep = span * 0.055
    placed = []
    for k, v, c in ends:
        y = v if not placed else max(v, placed[-1] + minsep)
        placed.append(y)
        ax.annotate("%.3f" % v, (k, y), xytext=(12, 0), textcoords="offset points",
                    va="center", fontsize=10, color=c)
    ax.set_xticks(ks)
    ax.set_xlim(0.7, max(ks) * 1.17)
    ax.set_xlabel("k — 상위 몇 개를 넘기는가")
    ax.set_ylabel("success@k")
    vz.title(ax, "② 상위 k개 안에 정답권이 있을 비율",
             "1등 하나만 보지 않는다. 실제로는 상위 몇 개를 다음 단계로 넘긴다"
             " · 타겟 4,603개")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=9.5)
    fig.tight_layout()
    t.to_csv(tabdir / "fig6_topk.csv", index=False)
    return vz.save(fig, "fig6_topk.png", out)


def fig7_frozen_test(out, tabdir):
    """②-고정 test — 모든 계열이 처음 보는 계에서만 맞댄다."""
    p = SELF / "out/compare/scope2b_across_models_frozen_test.csv"
    if not p.exists():
        print("  건너뜀 fig7 — %s 가 없다 (GNN 재학습 전)" % p.name)
        return None
    s = pd.read_csv(p).sort_values("success", ascending=False, kind="mergesort")
    n = int(s["n_common"].iloc[0])
    cols = [vz.FAMILY[vz.family_of(m)] for m in s["method"]]
    fig, ax = plt.subplots(figsize=(9.4, 0.42 * len(s) + 2.7))
    dotplot(ax, list(s["method"]), s["success"].to_numpy(), s["success_se"].to_numpy(),
            cols, pad=(0.12, 0.30))
    ax.set_xlabel("success · 수염은 ±1 표준오차 · 타겟 %d개" % n)
    vz.title(ax, "② 전체 모델끼리 — GNN 까지 한 축에",
             "축을 고정 분할의 test 로 좁혔다. 모든 계열에게 똑같이 처음인 계는"
             " 여기뿐이다 (out/compare/gnn_in_scope2.md)")
    fams = [f for f in ["Linear", "XGBoost", "GNN", "기준선"]
            if f in {vz.family_of(m) for m in s["method"]}]
    legend_families(ax, fams)
    fig.tight_layout()
    s.to_csv(tabdir / "fig7_frozen_test.csv", index=False)
    return vz.save(fig, "fig7_frozen_test.png", out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=SELF / "out" / "figures")
    a = ap.parse_args(argv)
    vz.apply()
    a.out.mkdir(parents=True, exist_ok=True)
    tab = a.out / "tables"
    tab.mkdir(exist_ok=True)
    for fn in (fig1_within_model, fig2_model_effect, fig3_across_models,
               fig4_feature_groups, fig5_paired_diff, fig6_topk,
               fig7_frozen_test):
        p = fn(a.out, tab)
        if p:
            print("  그림 %s" % p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
