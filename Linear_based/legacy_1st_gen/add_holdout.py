# -*- coding: utf-8 -*-
"""4_train_full.py에 --holdout(클러스터 단위 최종 검증 세트)을 추가한다."""
import io

p = r'C:\Users\08hsk\OneDrive\Desktop\casp_mqa\pipeline\4_train_full.py'
s = io.open(p, encoding='utf-8').read()
R = []

# 1) load(): 클러스터 단위로 홀드아웃을 떼고, feature 거르기를 학습분만으로 한다
R.append((
"""    miss = df[feats].isna().mean()
    feats = [c for c in feats if miss[c] <= args.max_missing]
    g = Groups(df["target_id"].values)
    Xf = df[feats].values.astype(float)
    med = np.nanmedian(Xf, axis=0)
    idx = np.where(np.isnan(Xf))
    Xf[idx] = np.take(med, idx[1])
    wsd = g.centre(Xf).std(axis=0)
    feats = [c for c, s in zip(feats, wsd) if s > 1e-12]
    return df, feats""",
"""    # 최종 검증 세트. 클러스터 단위로 떼어내며, 이후 어디에도 쓰지 않는다 --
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
    return tr, ho, feats"""))

# 2) main(): 반환값 셋으로
R.append(("    df, feats = load(args)", "    df, hold_df, feats = load(args)"))

# 3) 옵션
R.append((
"""    ap.add_argument("--max-targets", type=int, default=0,""",
"""    ap.add_argument("--holdout", type=float, default=0.0,
                    help="이 비율만큼 클러스터를 최종 검증용으로 떼어 둔다. "
                         "떼어낸 몫은 feature 선별·분할·학습 어디에도 쓰이지 "
                         "않고 마지막에 한 번만 채점한다 (예: 0.2)")
    ap.add_argument("--max-targets", type=int, default=0,"""))

# 4) 홀드아웃 채점: 최종 모델 저장 직후에 수행
R.append((
"""    table.to_csv(out / "results.csv")""",
"""    # ---- 최종 검증: 떼어둔 클러스터를 여기서 딱 한 번 채점한다 ----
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
        print("\\n=== 최종 검증 (홀드아웃) : 타겟 %d개 — 학습·선별에 쓰이지 않음"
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

    table.to_csv(out / "results.csv")"""))

# 5) meta.json 기록
R.append(('        "subsets": sub_meta,',
          '        "subsets": sub_meta,\n'
          '        "holdout_fraction": args.holdout,\n'
          '        "holdout_targets": int(hold_df["target_id"].nunique()) if len(hold_df) else 0,'))

for a, b in R:
    n = s.count(a)
    assert n == 1, (n, a[:60])
    s = s.replace(a, b)
io.open(p, 'w', encoding='utf-8', newline='\n').write(s)
print('교체 %d곳' % len(R))
