#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`out/` 아래에 무엇이 있는지를 **세어서** 색인으로 적는다.

왜 손으로 안 적나
-----------------
`out/` 은 설계된 구조가 아니라 **실행이 쌓이는 곳**이다. 돌릴 때마다 폴더가 하나
늘어난다. 그래서 사람이 README 에 목록을 적어 두면 반드시 어긋난다 — 실제로
`README.md` 가 7개를 적는 동안 폴더는 13개가 돼 있었다.

이 도구는 폴더를 직접 읽어 색인을 만든다. 다시 돌리면 다시 맞는다.

무엇을 읽나
-----------
각 폴더의 `RUN_COMPLETE.json` 과 `*_report.json` 에서 **그 실행이 스스로 적어 둔**
값을 꺼낸다. 이 파일이 손으로 숫자를 적는 일은 없다.

이름과 내용이 어긋난 폴더
-------------------------
`evaluate_ranking_test_keep2` 처럼 이름에 `test` 가 들어 있는데 기록은 `val` 인
폴더가 있다. 예전에 `evaluate_ranking.py` 가 고정 폴더에만 쓸 수 있어서, 돌린 뒤
사람이 손으로 폴더 이름을 바꿔 둔 흔적이다. (지금은 `--out-name` 이 있다.)
**이름을 고치지 않는다** — 지나간 기록이고, 과거 문서가 그 이름으로 가리킨다.
대신 색인에 ⚠ 로 표시한다.

실행:
    python make_out_index.py                 # out/INDEX.md 를 쓴다
    python make_out_index.py --print         # 저장하지 않고 미리보기
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[2]          # GNN_based

# 폴더 이름 앞부분 -> 그 폴더를 만든 스크립트
MAKER = {
    "prepare_splits": "01_split/prepare_splits.py",
    "prepare_splits_frozen": "01_split/make_frozen_split.py",
    "extract_features": "02_preprocess/extract_features.py",
    "train_gnn": "03_train/train_gnn.py",
    "train_classical": "03_train/train_classical.py",
    "evaluate_ranking": "04_eval/evaluate_ranking.py",
    "aggregate_by_difficulty": "04_eval/aggregate_by_difficulty.py",
    "analyze_failures": "99_tools/analyze_failures.py",
}


def maker_of(name):
    for k in sorted(MAKER, key=len, reverse=True):
        if name == k or name.startswith(k + "_"):
            return MAKER[k], k
    return "?", name


def human(n):
    for unit in ("B", "K", "M", "G"):
        if n < 1024 or unit == "G":
            return "%.0f%s" % (n, unit)
        n /= 1024


def dir_size(p):
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def read_facts(d):
    """그 실행이 스스로 적어 둔 값만 꺼낸다. 없으면 빈 칸으로 둔다."""
    facts = {}
    rc = d / "RUN_COMPLETE.json"
    if rc.is_file():
        try:
            j = json.loads(rc.read_text(encoding="utf-8"))
        except Exception:
            j = {}
        for k in ("status", "split", "systems", "poses", "best", "exp_name"):
            # 값이 표가 아니라 덩어리(dict/list)면 한 칸에 못 넣는다. 거른다.
            if k in j and isinstance(j[k], (str, int, float)):
                facts[k] = j[k]
        if isinstance(j.get("scorers"), list):
            facts["scorers"] = len(j["scorers"])
    for rep in sorted(d.glob("*_report.json")):
        try:
            j = json.loads(rep.read_text(encoding="utf-8"))
        except Exception:
            continue
        for k in ("status", "split", "systems_processed", "graphs_written",
                  "cache_total_records", "resumed"):
            if k in j and k not in facts and isinstance(j[k], (str, int, float, bool)):
                facts[k] = j[k]
        if isinstance(j.get("splits"), dict):            # make_frozen_split.py
            facts["split"] = " / ".join(
                "%s %d" % (s, v.get("systems", 0)) for s, v in j["splits"].items())
    return facts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", type=Path, default=WORK / "out")
    ap.add_argument("--print", dest="preview", action="store_true")
    a = ap.parse_args(argv)

    if not a.out_root.is_dir():
        raise SystemExit("없음: %s" % a.out_root)

    dirs = sorted(d for d in a.out_root.iterdir() if d.is_dir())
    rows, warn = [], []
    for d in dirs:
        script, base = maker_of(d.name)
        f = read_facts(d)
        # 이름이 test 라는데 기록은 val 인 경우(또는 그 반대)
        flag = ""
        split = str(f.get("split", ""))
        if split in ("test", "val"):
            if ("_test" in d.name and split == "val") or \
               ("_val" in d.name and split == "test"):
                flag = " ⚠"
                warn.append((d.name, split))
        note = []
        if f.get("split"):
            note.append("split %s" % f["split"])
        if f.get("systems"):
            note.append("계 %s" % f["systems"])
        # 이어서 돌린(resumed) 실행은 systems_processed 가 **이번에 더한 수**다.
        # 폴더 전체를 말하는 수는 cache_total_records 다. 둘을 섞지 않는다.
        if f.get("cache_total_records"):
            note.append("그래프 %s개 누적" % f"{f['cache_total_records']:,}")
            if f.get("systems_processed"):
                note.append("마지막 실행에서 계 %s개 추가" % f["systems_processed"])
        elif f.get("systems_processed"):
            note.append("계 %s" % f["systems_processed"])
        if f.get("scorers"):
            note.append("채점자 %d" % f["scorers"])
        if f.get("best"):
            note.append("최고 `%s`" % f["best"])
        rows.append((d.name + flag, script,
                     len([x for x in d.iterdir()]), human(dir_size(d)),
                     " · ".join(note) or "—",
                     "○" if (d / "README.md").is_file() else "—"))

    out = []
    out.append("# out/ — 실행 기록 색인\n")
    out.append("`pipeline/99_tools/make_out_index.py` 가 **폴더를 직접 읽어 만듭니다.**  ")
    out.append("손으로 고치지 마세요. 폴더가 늘면 다시 돌리면 됩니다.\n")
    out.append("생성 %s · 폴더 %d개\n"
               % (dt.date.today().isoformat(), len(dirs)))
    out.append("## 읽는 법\n")
    out.append("```")
    out.append("out/<스크립트 이름>/            그 스크립트가 남긴 것")
    out.append("out/<스크립트 이름>_<꼬리>/     같은 스크립트를 조건 바꿔 다시 돌린 것")
    out.append("```\n")
    out.append("아래 수치는 각 폴더의 `RUN_COMPLETE.json` · `*_report.json` 에서  ")
    out.append("**그 실행이 스스로 적어 둔 값**을 꺼낸 것입니다.\n")
    out.append("| 폴더 | 만든 스크립트 | 파일 | 용량 | 그 실행이 남긴 수치 | 문서 |")
    out.append("|---|---|---|---|---|---|")
    for name, script, nf, size, note, doc in rows:
        out.append("| `%s` | `%s` | %d | %s | %s | %s |"
                   % (name, script, nf, size, note, doc))
    out.append("")
    nodoc = [r[0] for r in rows if r[5] == "—"]
    if nodoc:
        out.append("### 아직 폴더 문서가 없는 곳\n")
        out.append("`make_run_readme.py` 에 그 단계의 명세가 없어서입니다.  ")
        out.append("명세를 더하면 생깁니다 — 그 파일의 `STAGES` 를 보세요.\n")
        for n in nodoc:
            out.append("- `%s`" % n)
        out.append("")
    if warn:
        out.append("## ⚠ 이름과 내용이 어긋나는 폴더\n")
        out.append("예전에는 `evaluate_ranking.py` 가 고정된 폴더에만 쓸 수 있어서,  ")
        out.append("돌린 뒤 사람이 손으로 폴더 이름을 바꿔 두었습니다.  ")
        out.append("그 과정에서 이름과 내용이 어긋난 것이 남았습니다.\n")
        out.append("| 폴더 | 이름이 말하는 것 | 기록에 있는 것 |")
        out.append("|---|---|---|")
        for name, split in warn:
            said = "test" if "_test" in name else "val"
            out.append("| `%s` | %s | **%s** |" % (name, said, split))
        out.append("")
        out.append("**이름을 고치지 않습니다.** 지나간 실행의 기록이고,  ")
        out.append("과거 문서가 이 이름으로 가리키기 때문입니다.  ")
        out.append("지금은 `evaluate_ranking.py --out-name` 으로 처음부터 제 이름을 줍니다.\n")

    text = "\n".join(out)
    if a.preview:
        print(text)
        return 0
    p = a.out_root / "INDEX.md"
    p.write_text(text, encoding="utf-8")
    print("  폴더 %d개 · 어긋난 이름 %d개 -> %s" % (len(dirs), len(warn), p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
