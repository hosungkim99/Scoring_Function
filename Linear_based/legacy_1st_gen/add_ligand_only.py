# -*- coding: utf-8 -*-
"""2_consensus.py에 --ligand-only(배포용 빠른 모드)를 추가한다."""
import io

p = r'C:\Users\08hsk\OneDrive\Desktop\casp_mqa\pipeline\2_consensus.py'
s = io.open(p, encoding='utf-8').read()
R = []

# 1) 타겟 처리 시작부에 플래그
R.append((
'''    t0 = time.time()
    n = len(cands)
    coords = [c["coords"] for c in cands]''',
'''    t0 = time.time()
    n = len(cands)
    coords = [c["coords"] for c in cands]
    # 배포용 빠른 모드. 최종 모델이 쓰는 feature에 단백질 합의도가 없으므로
    # TM·GDT·lDDT와 단백질 군집을 건너뛴다. 컬럼은 그대로 두고 빈 값을 넣어
    # 스키마를 유지한다(빠진 컬럼이 있으면 이어붙일 때 값이 밀린다).
    lig_only = getattr(args, "ligand_only", False)'''))

# 2) 쌍 계산에서 TM/GDT 건너뛰기
R.append((
'''        t, best_d2 = tm_score_batch(A, B, d0, n_iter=args.tm_iters,
                                    n_seeds=args.tm_seeds)
        tm[ii, jj] = tm[jj, ii] = t
        g = gdt_ts_from_d2(best_d2)
        gdt[ii, jj] = gdt[jj, ii] = g''',
'''        if not lig_only:
            t, best_d2 = tm_score_batch(A, B, d0, n_iter=args.tm_iters,
                                        n_seeds=args.tm_seeds)
            tm[ii, jj] = tm[jj, ii] = t
            g = gdt_ts_from_d2(best_d2)
            gdt[ii, jj] = gdt[jj, ii] = g'''))

# 3) lDDT는 빠른 모드에서 강제로 끈다
R.append(('    lddt = None\n    if args.lddt:',
          '    lddt = None\n    if args.lddt and not lig_only:'))

# 4) 단백질 지표 요약: 빠른 모드에서는 같은 순서로 빈 값
R.append((
'''    aggregate(tm, models, seeds, True, "cons_tm", out_rows)
    aggregate(rmsd, models, seeds, False, "cons_rmsd_ca", out_rows)
    aggregate(gdt, models, seeds, True, "cons_gdtts", out_rows)''',
'''    def blank(prefix, suffixes):
        for row in out_rows:
            for suf in suffixes:
                row[prefix + suf] = ""

    if lig_only:                      # 계산하지 않은 지표는 빈 값으로, 같은 순서로
        blank("cons_tm", AGG_SUFFIXES)
        aggregate(rmsd, models, seeds, False, "cons_rmsd_ca", out_rows)
        blank("cons_gdtts", AGG_SUFFIXES)
    else:
        aggregate(tm, models, seeds, True, "cons_tm", out_rows)
        aggregate(rmsd, models, seeds, False, "cons_rmsd_ca", out_rows)
        aggregate(gdt, models, seeds, True, "cons_gdtts", out_rows)'''))

# 5) medoid: 빠른 모드에서는 TM 대신 CA RMSD로 고른다
R.append((
'''    # ---- medoid: 나머지 후보들과의 평균 TM이 가장 높은 후보 ----
    mean_tm = (tm.sum(axis=1) - np.diag(tm)) / max(1, n - 1)
    medoid = int(np.argmax(mean_tm))
    for i, row in enumerate(out_rows):
        row["cons_is_medoid"] = (i == medoid)
        row["cons_tm_to_medoid"] = float(tm[i, medoid])
        row["cons_rmsd_to_medoid"] = float(rmsd[i, medoid])
        row["cons_medoid_model"] = models[medoid]''',
'''    # ---- medoid: 나머지 후보들과의 평균 TM이 가장 높은 후보. 빠른 모드에서는
    #      TM이 없으므로 평균 CA RMSD가 가장 작은 후보로 대신한다 ----
    if lig_only:
        medoid = int(np.argmin(rmsd.sum(axis=1) / max(1, n - 1)))
    else:
        medoid = int(np.argmax((tm.sum(axis=1) - np.diag(tm)) / max(1, n - 1)))
    for i, row in enumerate(out_rows):
        row["cons_is_medoid"] = (i == medoid)
        row["cons_tm_to_medoid"] = "" if lig_only else float(tm[i, medoid])
        row["cons_rmsd_to_medoid"] = float(rmsd[i, medoid])
        row["cons_medoid_model"] = models[medoid]'''))

# 6) 단백질 군집: 빠른 모드에서는 건너뛴다
R.append((
'''    prot_labels = add_clusters(1.0 - tm, 1.0 - args.cluster_tm, "cons_cluster")''',
'''    if lig_only:
        prot_labels = None
        blank("cons_cluster", CLUSTER_SUFFIXES)
    else:
        prot_labels = add_clusters(1.0 - tm, 1.0 - args.cluster_tm, "cons_cluster")'''))

R.append((
'''        row["cons_n_clusters_target"] = int(prot_labels.max()) + 1''',
'''        row["cons_n_clusters_target"] = (
            "" if prot_labels is None else int(prot_labels.max()) + 1)'''))

# 7) 타겟 보고: TM 기반 항목은 빠른 모드에서 None
R.append((
'''    off = ~np.eye(n, dtype=bool)
    model_names = sorted(set(models))
    marr = np.asarray(models)
    cross = {}
    for a in model_names:
        for b in model_names:
            sel = np.outer(marr == a, marr == b) & (off if a == b else True)
            v = tm[sel]
            if v.size:
                cross["%s-%s" % (a, b)] = round(float(v.mean()), 4)''',
'''    off = ~np.eye(n, dtype=bool)
    model_names = sorted(set(models))
    marr = np.asarray(models)
    cross = {}
    if not lig_only:
        for a in model_names:
            for b in model_names:
                sel = np.outer(marr == a, marr == b) & (off if a == b else True)
                v = tm[sel]
                if v.size:
                    cross["%s-%s" % (a, b)] = round(float(v.mean()), 4)'''))

R.append((
'''        "tm_d0": round(d0, 4),
        "tm_offdiag_mean": round(float(tm[off].mean()), 4),
        "tm_offdiag_min": round(float(tm[off].min()), 4),''',
'''        "ligand_only": lig_only,
        "tm_d0": round(d0, 4),
        "tm_offdiag_mean": (None if lig_only else round(float(tm[off].mean()), 4)),
        "tm_offdiag_min": (None if lig_only else round(float(tm[off].min()), 4)),'''))

R.append((
'''        "n_protein_clusters": int(prot_labels.max()) + 1,''',
'''        "n_protein_clusters": (None if prot_labels is None
                               else int(prot_labels.max()) + 1),'''))

# 8) 출력 문구가 None을 만나도 깨지지 않게
R.append((
'''        print("  %s: %d cand, %d pairs, mean TM %.4f, %d protein cluster(s), "
              "%s ligand cluster(s), %.1fs"
              % (t["target_id"], t["n_candidates"], t["n_pairs"],
                 t["tm_offdiag_mean"], t["n_protein_clusters"],
                 t["n_ligand_clusters"], t["seconds"]))''',
'''        print("  %s: %d cand, %d pairs, mean TM %s, %s protein cluster(s), "
              "%s ligand cluster(s), %.1fs"
              % (t["target_id"], t["n_candidates"], t["n_pairs"],
                 "-" if t["tm_offdiag_mean"] is None else "%.4f" % t["tm_offdiag_mean"],
                 t["n_protein_clusters"], t["n_ligand_clusters"], t["seconds"]))'''))

# 9) 명령줄 옵션과 설정 기록
R.append((
'''    ap.add_argument("--lddt", action="store_true",''',
'''    ap.add_argument("--ligand-only", action="store_true",
                    help="배포용 빠른 모드. 리간드 관련 합의도만 계산하고 "
                         "TM/GDT/lDDT와 단백질 군집은 건너뛴다(컬럼은 빈 값으로 "
                         "남는다). 최종 모델이 쓰는 feature에는 단백질 합의도가 "
                         "없다")
    ap.add_argument("--lddt", action="store_true",'''))

R.append((
'''            "sc_rmsd": args.sc_rmsd, "bond_tol": args.bond_tol,''',
'''            "ligand_only": args.ligand_only,
            "sc_rmsd": args.sc_rmsd, "bond_tol": args.bond_tol,'''))

for a, b in R:
    n = s.count(a)
    assert n == 1, (n, a[:70])
    s = s.replace(a, b)
io.open(p, 'w', encoding='utf-8', newline='\n').write(s)
print('교체 %d곳' % len(R))
