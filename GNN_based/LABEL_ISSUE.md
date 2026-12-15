# `sc_rmsd` 라벨 이상 보고

**대상 파일** `<라벨 CSV>`  
**관련 스크립트** `eval_oracle_v3_fixed.py`  
**발견 경위** GNN 기반 포즈 선별 모델의 실패 사례를 분석하다가 확인  
**작성일** 2026-11-25

---

## 한 줄 요약

**단백질 사슬이 2개 이상인 타겟에서, 좌표가 사실상 같은 두 포즈에 서로 다른 `sc_rmsd` 가 붙습니다.** 값이 두 무리로 갈리고 그 사이가 약 3Å 벌어집니다. 같은 CSV 안의 `ligand_rmsd` 는 두 포즈를 같게 봅니다.

---

## 1. 최소 재현 — `7dh1__1__1.A_1.B__1.C_1.D`, 예측 프로그램 `pt2`

포즈 25개(seed 5 × sample 5)의 `sc_rmsd` 가 **두 무리로 깨끗하게 갈립니다.**

```
무리 A (12개)   0.2284 ~ 0.2593      폭 0.031
                 ────── 그 사이에 값이 하나도 없음 ──────
무리 B (13개)   3.3446 ~ 3.3569      폭 0.012
```

무리 B 의 폭이 **0.012Å** 입니다. 연속적인 구조 차이라면 이렇게 좁게 모일 수 없습니다. 두 갈래 중 하나가 선택된 것처럼 보입니다.

### 같은 CSV 의 다른 열은 두 무리를 같게 봅니다

| seed, sample | `ligand_rmsd` | `sc_rmsd` | `lddt_pli` |
|---|---|---|---|
| 4, 4 | 0.2342 | **0.2284** | 0.9970 |
| 2, 4 | 0.2405 | **0.2334** | 0.9966 |
| 1, 3 | 0.2601 | **3.3526** | 0.6164 |
| 4, 2 | 0.2578 | **3.3569** | 0.6202 |

`ligand_rmsd` 는 네 포즈 모두 0.23~0.26 입니다. `sc_rmsd` 와 `lddt_pli` 만 함께 움직입니다.

### 다른 타겟에서도 같은 모양 — `4l5o__1__1.A_1.B__1.G`

| seed, sample | `ligand_rmsd` | `sc_rmsd` | `lddt_pli` |
|---|---|---|---|
| 2, 0 | 0.4026 | **0.2424** | 0.9889 |
| 2, 3 | 0.5576 | **0.2455** | 0.9889 |
| 1, 4 | 0.4698 | **3.4744** | 0.7121 |
| 4, 0 | 0.4177 | **3.4872** | 0.7094 |

이 타겟은 **GT 리간드 사슬이 하나(`1.G`)** 입니다. 리간드 사본이 여러 개여서 생기는 문제는 아닙니다.

---

## 2. 좌표를 직접 겹쳐 확인했습니다

CSV 를 믿지 않고 예측 구조(`cif`)를 직접 읽어, 두 포즈의 단백질을 CA 기준으로 겹친 뒤 리간드 위치를 비교했습니다. (정답 구조는 읽지 않았습니다. 예측 포즈 두 개를 서로 비교한 것입니다.)

| 타겟 | `sc_rmsd` (큰 쪽 / 작은 쪽) | **두 포즈의 리간드 거리** |
|---|---|---|
| `7dh1__1__1.A_1.B__1.C_1.D` | 3.35 / 0.25 | **0.04 Å** |
| `7dpk__1__1.A_1.B__1.C_1.D` | 3.37 / 0.27 | **0.04 Å** |
| `7z0w__4__1.G_1.H__1.S` | 4.97 / 0.17 | **0.05 Å** |
| `6f05__5__1.F_1.J__1.GA` | 4.05 / 0.53 | **0.08 Å** |
| `3c8e__1__1.A_1.B__1.C_1.D` | 3.12 / 0.27 | **0.12 Å** |
| `6hjs__1__1.A_1.B__1.C_1.D` | 2.98 / 0.34 | **0.12 Å** |
| `4l5o__1__1.A_1.B__1.G` | 3.46 / 0.24 | **0.13 Å** |
| `7dcw__1__1.A_1.B__1.E_1.F` | 3.00 / 1.13 | **0.14 Å** |
| `4f0b__1__1.A_1.B__1.C` | 5.07 / 0.64 | **0.14 Å** |
| `2pv7__1__1.A_1.B__1.C_1.D` | 9.02 / 0.33 | **0.22 Å** |

`2pv7` 은 리간드가 0.22Å 떨어진 두 포즈에 **9.02 와 0.33** 이 붙었습니다.

검사한 23개 타겟 중 **17개**가 이 모양이었습니다(두 포즈 거리 1Å 미만). 나머지 6개는 실제로 다른 배치로 보입니다.

---

## 3. 배제된 설명들

CSV 에 기록된 메타데이터로 확인했습니다. `7dh1` 의 두 무리에서 **아래 값들이 모두 섞여 나타납니다.**

| 가설 | 기록된 값 | 판정 |
|---|---|---|
| 사슬 대응이 포즈마다 갈렸다 | `best_chain_mapping` 이 두 무리 모두에 `{"A":"1.A","B":"1.B"}` 와 `{"A":"1.B","B":"1.A"}` 가 섞여 있음 (무리 A 10:2, 무리 B 9:4) | **아님** |
| GT 리간드 사본 선택이 갈렸다 | `gt_ligand_chain` 이 두 무리 모두에 `1.D` 와 `virtual:1.A->1.B` 가 섞여 있음 | **아님** |
| 단백질 정렬 품질이 달랐다 | `align_rmsd` 가 무리 A 0.293~0.336, 무리 B 0.300~0.332 — 겹칩니다 | **아님** |
| 사슬 대응 후보 수가 달랐다 | `n_chain_mappings_tested` / `n_chain_mappings_valid` 모두 `2 / 2` | **아님** |
| 평가가 실패했다 | `mapping_status` 모두 `ok` | **아님** |
| 특정 예측 프로그램의 문제다 | 아래 4절 참조 — 네 프로그램에 고르게 분포 | **아님** |
| 리간드 사본이 여러 개라서 생긴다 | `4l5o` 는 GT 리간드가 하나인데도 같은 현상 | **아님** |

> **기록된 메타데이터가 두 무리에서 동일한데 `sc_rmsd` 만 약 3.1Å 차이가 납니다.** 갈림의 원인은 CSV 에 기록되지 않은 어딘가에 있습니다.

---

## 4. 규모 — 전체 CSV 집계

```
포즈 396,986 · 시스템 4,045

                 포즈        sc 만 불합격    ligand 만 불합격
사슬 1개       269,191         0.79%           3.92%
사슬 2개 이상  127,795        17.31%           2.29%
```

(불합격 = 2.0Å 기준. "sc 만 불합격" = `ligand_rmsd < 2` 인데 `sc_rmsd >= 2`)

두 지표는 정의가 달라 어느 정도 어긋나는 것이 정상입니다. 사슬 1개 타겟이 그 모습입니다(0.79% 대 3.92%, 양방향). **사슬 2개 이상에서만 한쪽으로 22배 쏠립니다.**

### 강한 불일치 (`sc_rmsd >= 2` 인데 `ligand_rmsd < 1`)

```
포즈      16,988 / 396,986  =  4.3%
시스템       635 /   4,045  = 15.7%
  사슬 수   1개 47 · 2개 555 · 3개 31 · 4개 2      (사슬 2개 이상 92.6%)
  분할      train 500 · val 73 · test 62
sc_rmsd 중앙값 4.49  대  ligand_rmsd 중앙값 0.52

예측 프로그램별 포즈 수
  pt2 4,755 · bt2 4,331 · af3 4,314 · of3 3,588
```

**프로그램 분포가 고른 것이 중요합니다.** 네 프로그램은 품질이 서로 다릅니다(2Å 기준 포즈 합격률 pt2 0.70, af3 0.67, bt2 0.67, of3 0.63). 실제 구조 오류라면 프로그램마다 다르게 나타나야 하는데, 불일치는 포즈 수에 비례해 고르게 생깁니다. **누가 만든 포즈인지와 무관하다**는 뜻입니다.

### 양상이 두 가지입니다

| | 예 | 모양 |
|---|---|---|
| **한 시스템 안에서 포즈가 갈림** | `7dh1` (1절) | 포즈 25개가 0.23 무리와 3.35 무리로 나뉨 |
| **시스템 전체가 어긋남** | `5hfk`, `4pua`, `4oke` | 포즈 **100개 전부**가 `sc_rmsd >= 2` 인데 `ligand_rmsd < 1` |

후자의 예입니다.

| system_id | 어긋난 포즈 | `sc_rmsd` 중앙값 | `ligand_rmsd` 중앙값 |
|---|---|---|---|
| `4oke__1__1.A_1.B__1.E_1.F_1.G_1.H` | 100 / 100 | 2.851 | 0.380 |
| `4pua__1__1.A_2.A__1.B_1.C` | 100 / 100 | 5.587 | 0.307 |
| `4pua__1__1.A_2.A__2.B_2.C` | 100 / 100 | 5.537 | 0.309 |
| `5hfk__1__1.A_1.B__1.C_1.D` | 100 / 100 | 5.870 | 0.356 |
| `5nux__1__1.A_2.A__2.E` | 99 / 100 | 3.822 | 0.339 |

**재현은 이쪽이 쉽습니다.** 포즈를 고를 필요 없이 시스템 전체가 같은 모양입니다. 목록 상위 10개 시스템이 모두 `disagree_fraction >= 0.97` 입니다.

사슬 이름을 보면 `1.A_1.B`(같은 entity 의 두 사슬)와 `1.A_2.A`(서로 다른 entity)가 모두 나옵니다. 동종 이량체에만 생기는 것은 아닙니다.

### 영향받는 시스템 목록

**`label_issue_systems.csv`** — 이 문서와 같은 폴더에 있습니다. 강한 불일치 포즈를 하나 이상 가진 시스템 635개입니다.

| 열 | 내용 |
|---|---|
| `system_id` | 시스템 식별자 |
| `n_poses` | 두 지표가 모두 있는 포즈 수 |
| `n_disagree` | 그중 `sc_rmsd >= 2` 이면서 `ligand_rmsd < 1` 인 포즈 수 |
| `disagree_fraction` | `n_disagree / n_poses` |
| `n_protein_chains` · `n_ligand_chains` | `system_id` 에서 센 값 |
| `sc_rmsd_median` · `ligand_rmsd_median` | 불일치 포즈들에서의 중앙값 |
| `split` | 이 프로젝트의 분할 (train / val / test) |

`n_disagree` 가 큰 순서로 정렬돼 있습니다. 맨 위 몇 줄이 재현하기 가장 쉬운 사례입니다.

---

## 5. 재현 명령

환경: `<환경 루트>/envs/vina_gpu/bin/python`

### 최소 재현 (10초)

```bash
python -I - <<'PY'
import pandas as pd
pd.set_option('display.width', 250)
path = '<라벨 CSV>'
d = pd.read_csv(path, low_memory=False)
cols = ['seed', 'sample', 'ligand_rmsd', 'sc_rmsd', 'lddt_pli', 'align_rmsd',
        'best_chain_mapping', 'gt_ligand_chain', 'n_chain_mappings_valid', 'mapping_status']
for sid in ('7dh1__1__1.A_1.B__1.C_1.D', '4l5o__1__1.A_1.B__1.G'):
    s = d[(d['system_id'] == sid) & (d['model'] == 'pt2')].sort_values('sc_rmsd')
    print(sid)
    print(s[cols].to_string(index=False))
    print()
PY
```

### 전체 집계 (40초)

```bash
python -I - <<'PY'
import pandas as pd
path = '<라벨 CSV>'
d = pd.read_csv(path, low_memory=False,
                usecols=['system_id', 'model', 'sc_rmsd', 'ligand_rmsd'])
d = d.dropna(subset=['sc_rmsd', 'ligand_rmsd'])
d['multi'] = d['system_id'].str.split('__').str[2].str.contains('_')
for name, mask in (('사슬 1개   ', ~d['multi']), ('사슬 2개 이상', d['multi'])):
    s = d[mask]
    x, y = s['sc_rmsd'] < 2, s['ligand_rmsd'] < 2
    print('{} 포즈 {:>7,} · sc 만 불합격 {:5.2f}% · ligand 만 불합격 {:5.2f}%'.format(
        name, len(s), 100 * (~x & y).mean(), 100 * (x & ~y).mean()))
big = d[(d['sc_rmsd'] >= 2) & (d['ligand_rmsd'] < 1)]
print('강한 불일치 포즈 {:,} · 시스템 {:,}'.format(len(big), big['system_id'].nunique()))
PY
```

### 영향 시스템 목록 다시 만들기 (40초)

```bash
python -I - <<'PY'
from pathlib import Path
import pandas as pd

path = '<라벨 CSV>'
d = pd.read_csv(path, low_memory=False,
                usecols=['system_id', 'model', 'sc_rmsd', 'ligand_rmsd'])
d = d.dropna(subset=['sc_rmsd', 'ligand_rmsd'])

parts = d['system_id'].str.split('__')
d['n_protein_chains'] = parts.str[2].fillna('').str.count('_') + 1
d['n_ligand_chains'] = parts.str[3].fillna('').str.count('_') + 1
d['disagree'] = (d['sc_rmsd'] >= 2) & (d['ligand_rmsd'] < 1)

by_system = d.groupby('system_id')
out = pd.DataFrame({'n_poses': by_system.size(),
                    'n_disagree': by_system['disagree'].sum(),
                    'n_protein_chains': by_system['n_protein_chains'].first(),
                    'n_ligand_chains': by_system['n_ligand_chains'].first()})
hits = d[d['disagree']].groupby('system_id')
out['disagree_fraction'] = (out['n_disagree'] / out['n_poses']).round(4)
out['sc_rmsd_median'] = hits['sc_rmsd'].median().round(3)
out['ligand_rmsd_median'] = hits['ligand_rmsd'].median().round(3)

split_of = {}
for name in ('train', 'val', 'test'):
    f = Path('out/prepare_splits') / (name + '.csv')
    if f.is_file():
        for s in pd.read_csv(f, usecols=['system_id'])['system_id'].unique():
            split_of[s] = name
out['split'] = [split_of.get(s, '') for s in out.index]

out = out[out['n_disagree'] > 0].sort_values(['n_disagree', 'disagree_fraction'],
                                             ascending=False)
out.to_csv('label_issue_systems.csv')
print('시스템 {:,}개를 label_issue_systems.csv 에 썼습니다'.format(len(out)))
print(out['split'].value_counts().to_dict())
print(out['n_protein_chains'].value_counts().sort_index().to_dict())
print(out.head(10).to_string())
PY
```

`GNN_based` 폴더에서 실행하면 `split` 열이 채워집니다. 다른 곳에서 돌리면 그 열만 비고 나머지는 같습니다.

### 좌표 직접 비교

`GNN_based/pipeline/99_tools/compare_pose_pair.py` 입니다. 두 예측 포즈의 단백질을 CA 기준으로 겹친 뒤 리간드 거리를 냅니다. 서열이 같은 사슬끼리 바꿔 대응시킨 경우도 함께 계산합니다.

---

## 6. 확인을 부탁드리는 것

1. `sc_rmsd` 와 `lddt_pli` 를 산출하는 채점 경로에서, **동종 이량체(또는 사슬이 여러 벌인 복합체)의 수용체 맥락이 포즈마다 다르게 선택될 수 있는 지점**이 있는지
2. 그 선택이 `best_chain_mapping` · `gt_ligand_chain` 과 **독립적으로** 일어날 수 있는지 (위 3절에서 그 둘은 배제됐습니다)
3. 두 무리 중 어느 쪽이 옳은 값인지
4. 영향 범위가 위 집계(시스템 635개)와 일치하는지

참고로 `results_common4603_v3_final.csv` 와 교차 대조해 봤으나 이 현상은 드러나지 않았습니다(어긋나는 시스템 126개뿐이고, 위 17개 타겟은 한 개도 포함되지 않음). 두 CSV 가 같은 계열의 산출물이라 같은 방식으로 어긋나는 것으로 보입니다.

---

## 7. 이 프로젝트에 미치는 영향

`GNN_based` 는 `sc_rmsd < 2.0` 을 학습 라벨이자 평가 기준으로 씁니다. 영향권은 **train 500 · val 73 · test 62** 개 시스템입니다.

val 427개 타겟을 모델 결과와 대조하면 영향이 고르지 않습니다.

| 모델 결과 | 타겟 | 영향받은 타겟 | 비율 |
|---|---|---|---|
| 1등을 맞게 고름 | 311 | 40 | 12.9% |
| **1등을 틀리게 고름** | 59 | 22 | **37.3%** |
| 좋은 포즈가 없다고 집계됨 | 57 | 11 | 19.3% |

**모델의 실패로 집계된 쪽에 3배 가까이 농축돼 있습니다.** 우연한 어긋남이라면 세 범주가 비슷해야 합니다.

"아깝게 놓쳤다"고 집계된 23개 중 **17개**는 좌표를 직접 겹쳐 보니 두 포즈가 1Å 이내였습니다(2절).

반면 "좋은 포즈가 하나도 없다"고 본 57개 중 포즈 대부분이 어긋난 것은 3개뿐이라, 평가 상한에 미치는 영향은 작습니다.

라벨이 정리될 때까지 모델 학습과 성능 비교를 보류합니다. 이 문서의 숫자는 모두 재현 가능하며, 위 명령으로 직접 확인하실 수 있습니다.
