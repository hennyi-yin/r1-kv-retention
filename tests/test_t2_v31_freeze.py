"""Decisions replay real validation evidence; corruption and comparator leakage must fail."""
import copy
import io
import json
from pathlib import Path
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import t2_v31_freeze as F
import t3_v3_analysis as A


@pytest.fixture(scope='module')
def evidence():
    return F.baseline_evidence(F.TASK_P, 'p'), F.baseline_evidence(F.TASK_U, 'u')


def test_baselines_are_selected_independently_from_validation_predictions(evidence):
    p, u = evidence
    assert p['selected_baseline'] == 'random' and p['early_late_mean_em']['random'] == 24/48
    assert u['selected_baseline'] == 'sink_recent' and u['early_late_mean_em']['sink_recent'] == 29/48
    F.check_decisions(F.load(F.DECISION), F.load(F.SPEC), p, u)


@pytest.mark.parametrize('change', ['task_u_baseline', 'reward', 'primary', 'runner', 'holm', 'final'])
def test_scope_or_analysis_changes_cannot_reuse_the_approved_decision(evidence, change):
    decision, spec = F.load(F.DECISION), F.load(F.SPEC)
    if change == 'task_u_baseline': spec['task_u_equivalence'][0]['b'] = '<validation_selected_baseline>'
    elif change == 'reward': decision['method']['reward_version'] = 'changed-reward'
    elif change == 'primary': decision['primary_baseline']['primary_policy'] = 'rl:main:fixed'
    elif change == 'runner': decision['final_runner']['task_p_slots']['rl']['ablation'] = 0
    elif change == 'holm': spec['holm_family'] = spec['holm_family'][:1]
    elif change == 'final': decision['final_evaluation_authorized'] = True
    with pytest.raises(ValueError): F.check_decisions(decision, spec, *evidence)


def test_task_u_equivalence_uses_its_own_baseline_in_the_actual_analyzer():
    rows = []
    for i in range(6):
        for schedule in ['early_drop', 'late_drop']:
            for method, seed in [('sink_recent', None), ('random', None)] + [('rl', s) for s in [7917,15511,29009]]:
                em = float(i % 2) if method != 'random' else 0.0
                rows.append({'status':'ok', 'task_id':'synthetic_code', 'case_id':f'fixture-validation-u-{i}',
                    'prompt_version':'fixture-only', 'method_id':method, 'schedule_id':schedule,
                    'exact_match':em, 'position_stratum':['first','middle','last'][i%3],
                    'run_config_id':'fixture', 'checkpoint_id':f'v3-control-fixed-s{seed}-best' if seed else None,
                    'policy_seed':seed, 'training_setting':'fixed', 'training_stage':'control', 'training_precision':'bf16'})
    result = A.analyze(rows, {'fixture':{'precision':'bf16'}}, {**F.load(F.SPEC),'bootstrap_resamples':200})
    contrast = result['task_u_equivalence'][0]
    assert contrast['b'] == 'sink_recent' and contrast['ci95'] == [0.0,0.0]
    assert contrast['verdict'] == 'equivalent'


def archive(entries):
    data = io.BytesIO()
    with zipfile.ZipFile(data, 'w') as z:
        for name, value in entries: z.writestr(name, value)
    return data.getvalue()


@pytest.mark.parametrize('change', ['corrupt', 'extra', 'traversal', 'duplicate'])
def test_archive_is_checked_before_any_extraction(tmp_path, change):
    entries = [('run/manifest.json', b'original')]
    inventory = {'run/manifest.json':F.sha(b'original')}
    if change == 'corrupt': entries[0] = ('run/manifest.json', b'corrupted')
    elif change == 'extra': entries.append(('unexpected', b'extra'))
    elif change == 'traversal': entries = [('../outside',b'x')];inventory={'../outside':F.sha(b'x')}
    elif change == 'duplicate': entries.append(entries[0])
    with pytest.raises(ValueError): F.unpack(archive(entries), inventory, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_relocation_does_not_mask_gate_or_score_corruption():
    native={'diagnosis_sha256':'derived-path-bound-hash', 'gate_sha256':'original-gate',
        'pilot_index':{'checkpoints':[{'run_id':'r', 'checkpoint_path':'/machine-a/r/best.pt',
            'initial_checkpoint_path':'/machine-a/r/initial.pt','final_checkpoint_path':'/machine-a/r/final.pt'}]}}
    relocated=copy.deepcopy(native)
    relocated['diagnosis_sha256']='new-derived-hash'
    for k in ['checkpoint_path','initial_checkpoint_path','final_checkpoint_path']:
        relocated['pilot_index']['checkpoints'][0][k]=relocated['pilot_index']['checkpoints'][0][k].replace('machine-a','machine-b')
    F.close(F.normalized_freeze(native),F.normalized_freeze(relocated))
    relocated['gate_sha256']='forged-gate'
    with pytest.raises(ValueError):F.close(F.normalized_freeze(native),F.normalized_freeze(relocated))
    F.close({'correlation':.35+1e-16},{'correlation':.35})
    with pytest.raises(ValueError):F.close({'em':.6876},{'em':.6875})


def test_delivered_receipt_binds_exact_files_and_rejects_corruption(tmp_path):
    import shutil
    package = ROOT/'artifacts/t2_v31_freeze_20261206'
    receipt = F.load(package/'verification.json')
    for name, expected in receipt['bound_files'].items():
        assert F.sha((ROOT/name).read_bytes()) == expected
    for name, expected in receipt['package_files'].items():
        assert F.sha((package/name).read_bytes()) == expected
    frozen = F.load(package/'training_freeze.json')
    assert frozen['diagnosis_sha256'] == F.sha((package/'diagnosis_replay.json').read_bytes())
    shutil.copytree(package,tmp_path/'package')
    target=tmp_path/'package/training_freeze.json'
    target.write_bytes(target.read_bytes()+b'corruption')
    with pytest.raises(ValueError,match='Frozen package hash mismatch'):
        F.verify(tmp_path/'package')
