#!/usr/bin/env python3
"""파이프라인 스크립트의 위치를 한 곳에서 관리합니다.

스크립트들은 서로를 importlib 로 불러 함수를 그대로 재사용합니다(코드 규칙 2 — 같은
계산을 두 번 구현하지 않는다). 예전에는 `Path(__file__).with_name('05_audit_input_roles.py')`
처럼 **형제 파일**임을 전제했습니다. 폴더로 나누면 그 전제가 깨집니다.

그래서 어느 파일이 어느 폴더에 있는지를 아래 REGISTRY 한 곳에만 적고, 나머지 코드는
`locate(이름)` 으로 묻습니다. 폴더를 옮길 때 고치는 곳은 이 표뿐입니다. 러너 .sh 의
script_path 와 의존 파일 목록도 이 표에서 생성합니다(손으로 고치지 않습니다).

불러올 때 REGISTRY 의 모든 경로에 파일이 실제로 있는지 확인합니다. 파일을 옮기고
등록을 빼먹으면 스크립트가 일을 시작하기 전에 멈춥니다.

이 파일은 로직을 담지 않습니다. 경로만 압니다.
"""
from pathlib import Path

# 이 파일은 pipeline/common/ 에 있으므로 두 단계 위가 pipeline/ 입니다.
PIPELINE_ROOT = Path(__file__).resolve().parent.parent

# 파일 이름 -> pipeline/ 기준 상대 경로.
# 번호는 기록이 인용하는 식별자이므로 바뀌지 않습니다. 바뀌는 것은 오른쪽 폴더뿐입니다.
REGISTRY = {
    '01_pilot_contacts.py': '01_feature_generation/01_pilot_contacts.py',
    '02_build_pose_index.py': '00_dataset/02_build_pose_index.py',
    '03_select_representative_systems.py': '00_dataset/03_select_representative_systems.py',
    '04_audit_selected_structures.py': '00_dataset/04_audit_selected_structures.py',
    '05_audit_input_roles.py': '00_dataset/05_audit_input_roles.py',
    '06_map_ligand_atoms.py': '01_feature_generation/06_map_ligand_atoms.py',
    '07_contact_features.py': '01_feature_generation/07_contact_features.py',
    '08_contact_features_expanded.py': '01_feature_generation/08_contact_features_expanded.py',
    '09_label_exploration.py': '00_dataset/09_label_exploration.py',
    '10_label_stratified.py': '00_dataset/10_label_stratified.py',
    '11_surface_features.py': '01_feature_generation/11_surface_features.py',
    '12_ligand_descriptors.py': '01_feature_generation/12_ligand_descriptors.py',
    '13_water_metal_features.py': '01_feature_generation/13_water_metal_features.py',
    '14_pocket_features.py': '01_feature_generation/14_pocket_features.py',
    '15_ligand_geometry.py': '01_feature_generation/15_ligand_geometry.py',
    '16_interaction_features.py': '01_feature_generation/16_interaction_features.py',
    '17_integrate_features.py': '01_feature_generation/17_integrate_features.py',
    '18_make_split.py': '00_dataset/18_make_split.py',
    '19_combined_extractor.py': '01_feature_generation/19_combined_extractor.py',
    '20_combined_extractor_full.py': '01_feature_generation/20_combined_extractor_full.py',
    '21_combined_shard.py': '01_feature_generation/21_combined_shard.py',
    '22_pocket_shard.py': '01_feature_generation/22_pocket_shard.py',
    '23_gnina_smoke.py': '01_feature_generation/23_gnina_smoke.py',
    '24_build_labels.py': '00_dataset/24_build_labels.py',
    '25_evaluate.py': '04_validation/25_evaluate.py',
    '26_integrate_all.py': '01_feature_generation/26_integrate_all.py',
    '27_gnina_shard.py': '01_feature_generation/27_gnina_shard.py',
    '28_baseline_model.py': '03_train/28_baseline_model.py',
    '29_ranking_model.py': '03_train/29_ranking_model.py',
    '30_graded_model.py': '03_train/30_graded_model.py',
    '31_combined_model.py': '03_train/31_combined_model.py',
    '32_feature_selection.py': '02_feature_selection/32_feature_selection.py',
    '33_combination_search.py': '02_feature_selection/33_combination_search.py',
    '34_union_test.py': '02_feature_selection/34_union_test.py',
    '35_test_evaluation.py': '05_test/35_test_evaluation.py',
    '36_subset_distribution.py': '02_feature_selection/36_subset_distribution.py',
    '37_freeze_model.py': '03_train/37_freeze_model.py',
    '38_rank_diagnosis.py': '04_validation/38_rank_diagnosis.py',
    '39_baseline_contrast.py': '07_benchmark/39_baseline_contrast.py',
    '40_learner_ladder.py': '03_train/40_learner_ladder.py',
    '41_consensus_features.py': '01_feature_generation/41_consensus_features.py',
    '42_validity_features.py': '01_feature_generation/42_validity_features.py',
    '43_interaction_features.py': '01_feature_generation/43_interaction_features.py',
    '44_integrate_v2.py': '01_feature_generation/44_integrate_v2.py',
    '45_reselect.py': '02_feature_selection/45_reselect.py',
    '46_toolcheck.py': '01_feature_generation/46_toolcheck.py',
    '47_learned_scores.py': '01_feature_generation/47_learned_scores.py',
    '99_diag_mapping_hang.py': '99_tools/99_diag_mapping_hang.py',
}


def pipeline_root():
    """pipeline/ 의 절대 경로를 돌려줍니다."""
    return PIPELINE_ROOT


def locate(name):
    """스크립트 이름으로 절대 경로를 찾습니다. 예: locate('05_audit_input_roles.py')"""
    rel = REGISTRY.get(name)
    if rel is None:
        raise KeyError('등록표에 없는 스크립트입니다: ' + str(name)
                       + '. common/paths.py 의 REGISTRY 에 추가하세요.')
    return PIPELINE_ROOT / rel


def relative(name):
    """pipeline/ 기준 상대 경로를 돌려줍니다. 러너의 script_path 생성에 씁니다."""
    return locate(name).relative_to(PIPELINE_ROOT).as_posix()


def folder_of(name):
    """이름의 앞 두 자리 번호로 그 번호가 속한 폴더를 돌려줍니다(루트면 빈 문자열).

    러너(NN_run_x.sh)에도 씁니다. 러너는 같은 번호의 스크립트와 같은 폴더에 둡니다.
    그래서 러너용 표를 따로 두지 않습니다 — 새 러너가 생겨도 고칠 곳이 없습니다.
    """
    num = str(name)[:2]
    for key, rel in sorted(REGISTRY.items()):
        if key[:2] == num:
            return rel.rsplit('/', 1)[0] if '/' in rel else ''
    raise KeyError('등록표에 그 번호의 스크립트가 없습니다: ' + str(num)
                   + ' (' + str(name) + ')')


# 러너(.sh)는 단계 폴더가 아니라 그 아래 shell/ 에 있습니다. 2026-12 재편 때 옮겼고,
# GNN_based/pipeline 과 같은 모양입니다. folder_of 는 같은 번호의 .py 가 있는 단계 폴더를
# 돌려주므로, 러너 경로를 만들 때는 여기에서 shell/ 을 한 겹 덧붙입니다.
RUNNER_SUBDIR = 'shell'


def runner_relative(runner_name):
    """러너 이름으로 pipeline/ 기준 상대 경로를 돌려줍니다."""
    folder = folder_of(runner_name)
    tail = RUNNER_SUBDIR + '/' + runner_name
    return folder + '/' + tail if folder else tail


def names():
    """등록된 스크립트 이름을 번호 순으로 돌려줍니다."""
    return sorted(REGISTRY)


_COMMON_CACHE = {}


def load_common(module_name):
    """common/<이름>.py 를 불러옵니다. 같은 이름은 한 번만 읽습니다.

    스크립트는 `_io = _paths.load_common('io')` 처럼 쓰고, 원래 그 파일에 있던
    이름은 `save_csv = _io.save_csv` 같은 호환 별칭으로 남깁니다. 그래서 이 함수를
    쓰는 스크립트의 호출부는 한 글자도 바뀌지 않습니다.
    """
    import importlib.util
    import sys
    # 스크립트마다 paths.py 를 따로 불러오므로, 한 프로세스 안에서 공통 모듈이 한 벌만
    # 되도록 sys.modules 에 등록합니다. 그래서 사슬 어디서 불러도 같은 함수 객체입니다.
    key = 'scoring_common_' + module_name
    if key in sys.modules:
        return sys.modules[key]
    if module_name not in _COMMON_CACHE:
        p = PIPELINE_ROOT / 'common' / (module_name + '.py')
        if not p.is_file():
            raise FileNotFoundError('공통 모듈이 없습니다: ' + str(p))
        spec = importlib.util.spec_from_file_location(key, p)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception:
            del sys.modules[key]
            raise
        _COMMON_CACHE[module_name] = mod
    return _COMMON_CACHE[module_name]


_SRC_CACHE = {}


def load_src(module_name):
    """src/<이름>.py 를 불러옵니다. load_common 과 같은 방식입니다.

    `common/` 은 어느 프로젝트에나 통하는 밑바탕(경로·입출력·구조·평가)을 담고,
    `src/` 는 **이 파이프라인의 여러 단계가 함께 쓰는 로직**을 담습니다. 예전에는
    그런 로직이 번호 스크립트 안에 있어서, 뒤 번호가 앞 번호를 통째로 불러와야만
    닿을 수 있었습니다(28 -> 29 -> ... -> 45 로 15단계). 그 사슬을 끊으려고
    공유되는 부분만 src/ 로 옮겼습니다.
    """
    import importlib.util
    import sys
    key = 'scoring_src_' + module_name
    if key in sys.modules:
        return sys.modules[key]
    if module_name not in _SRC_CACHE:
        p = PIPELINE_ROOT.parent / 'src' / (module_name + '.py')
        if not p.is_file():
            raise FileNotFoundError('src 모듈이 없습니다: ' + str(p))
        spec = importlib.util.spec_from_file_location(key, p)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception:
            del sys.modules[key]
            raise
        _SRC_CACHE[module_name] = mod
    return _SRC_CACHE[module_name]


def verify():
    """등록표의 모든 경로에 파일이 있는지 확인합니다. 없으면 예외를 냅니다."""
    missing = [name + ' -> ' + rel for name, rel in sorted(REGISTRY.items())
               if not (PIPELINE_ROOT / rel).is_file()]
    if missing:
        raise FileNotFoundError('등록표의 경로에 파일이 없습니다: ' + ', '.join(missing))
    return len(REGISTRY)


# 불러올 때 즉시 확인합니다. 등록을 빼먹은 채로 일이 시작되지 않게 합니다.
verify()
