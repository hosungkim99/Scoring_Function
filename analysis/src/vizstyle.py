"""모든 비교 그림이 같은 시스템으로 보이도록 하는 공통 스타일.

색은 dataviz 검증 팔레트에서 가져왔고 validate_palette.js 를 통과했다.

    slot1 blue   #257de0  Linear 계열 (Ridge · top-k · pairwise)
    slot2 orange #f47230  XGBoost 계열
    slot3 aqua   #00b894  GNN 계열
    2차 잉크      #666666  기준선 (합의도 · confidence · 무작위)

    CVD 최악 인접쌍 aqua↔orange ΔE 12.6 (deutan) · 정상시야 ΔE 28.1 — 전부 통과.
    다만 orange(2.88:1) 와 aqua(2.54:1) 는 흰 배경 대비 3:1 미달이다.
    **직접 라벨을 반드시 붙이고, 같은 수치를 CSV 로도 저장한다**(스킬 요구사항).

기반 모델은 색으로 고정한다. 그림마다 계열이 늘거나 줄어도 색을 다시 칠하지 않는다.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))

# 한글 폰트. 없으면 한글이 □ 로 나오므로 조용히 넘어가지 않고 알린다.
KO_FONT = os.environ.get("KO_FONT", os.path.join(HERE, "assets", "fonts", "NanumGothic.ttf"))
if os.path.exists(KO_FONT):
    font_manager.fontManager.addfont(KO_FONT)
    FONT = font_manager.FontProperties(fname=KO_FONT).get_name()
else:
    FONT = "DejaVu Sans"
    print("주의: 한글 폰트가 없다(%s). 한글이 깨져 나온다." % KO_FONT)

# ── 기반 모델별 고정 색 ────────────────────────────────────
LINEAR   = "#257de0"
XGBOOST  = "#f47230"
GNN      = "#00b894"
BASELINE = "#666666"
FAMILY = {"Linear": LINEAR, "XGBoost": XGBOOST, "GNN": GNN, "기준선": BASELINE}

INK     = "#191919"
INK2    = "#666666"
GRID    = "#e7e7e7"
SURFACE = "#ffffff"
SEQ     = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#257de0", "#1b64be", "#0e3d7e"]


def apply():
    plt.rcParams.update({
        # NanumGothic 에 Å(U+00C5)·①②③(U+2460~) 가 없다. 목록으로 주면 없는 글리프만
        # DejaVu Sans 로 떨어진다(matplotlib 3.6+ 의 폰트 대체). 한글은 그대로 NanumGothic.
        "font.family": [FONT, "DejaVu Sans"], "font.size": 11,
        "axes.unicode_minus": False,   # NanumGothic 에 U+2212 가 없다
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "savefig.dpi": 200, "savefig.bbox": "tight",
        "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8,
        "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.grid": True, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 10,
        "xtick.direction": "out", "ytick.direction": "out",
        "lines.linewidth": 2.0, "lines.solid_capstyle": "round",
    })


def title(ax, t, sub=None):
    ax.set_title(t, fontsize=13, fontweight="bold", color=INK, loc="left",
                 pad=34 if sub else 10)
    if sub:
        ax.text(0.0, 1.016, sub, transform=ax.transAxes, fontsize=10,
                color=INK2, va="bottom", linespacing=1.5)


def family_of(method):
    """방법 이름에서 기반 모델을 읽는다. 색을 순서가 아니라 **정체**에 묶기 위함이다."""
    m = str(method).lower()
    if "xgb" in m:
        return "XGBoost"
    if "gnn" in m or "gat" in m or "egnn" in m:
        return "GNN"
    if m.startswith("ridge") or "pairwise" in m or "decorr" in m or m.startswith("top-"):
        return "Linear"
    return "기준선"


def save(fig, name, outdir):
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, name)
    fig.savefig(p)
    plt.close(fig)
    return p
