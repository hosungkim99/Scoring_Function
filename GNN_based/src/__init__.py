"""GNN pose selection — 여러 파이프라인 단계가 공통으로 import 하는 모듈 묶음.

pipeline/ 의 실행 스크립트는 모델 종류와 무관하게 한 벌만 두고, 모델·손실·데이터셋의
실제 구현은 여기에 모읍니다. 어떤 모델을 쓸지는 configs/<실험>.yaml 이 정합니다.

채워질 모듈 (각 단계에서 작성):
    graph_builder.py  — gemmi + RDKit 기반 6Å 포켓 그래프 및 원자 피처   (Step 2)
    consensus.py      — spyrmsd 기반 100x100 RMSD 행렬 및 클러스터 밀도  (Step 2)
    dataset.py        — LMDB/.pt 로더 및 target-grouped batching          (Step 3)
    models.py         — GATPoseScorer · EGNNPoseScorer 등                 (Step 3)
    losses.py         — Dynamic Margin Ranking + Gaussian Decay           (Step 3)

pipeline/ 의 스크립트에서 쓰려면 WORK_DIR 을 sys.path 에 넣고 `from src import ...`
형태로 import 합니다(각 스크립트 상단에서 처리).
"""

__version__ = '0.1.0'
