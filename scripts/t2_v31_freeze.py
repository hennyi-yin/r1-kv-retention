"""Offline, relocatable replay of the real pilot evidence and canonical training freeze.

No model loading, training, final generation, hash bypass or edits to original evidence.
Run from a checkout containing the three pinned Git objects (git fetch origin first).
"""
import argparse
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import zipfile

import torch

from t2v3.audit import verify_run
from t2v3.contract import matrix, source_identity
from t2v3.evaluation import summarize_rows
from t2v3.freeze import create as canonical_freeze, verify as verify_training_freeze
from t2v3.task_adapter import strict_em
from t3.schedules import TEST_SCHEDULES

ROOT = Path(__file__).resolve().parents[1]
DECISION = ROOT / 'configs/t2/v31_decision_20261206.json'
SPEC = ROOT / 'artifacts/t3_v3/analysis_spec.json'
PILOT = '4ad82b99c6aa870cab6e151bdf9710fb4cb26aee'
TASK_P = '61c2032192c02d9adcc62cedaf0f76bdf6d6fe82'
TASK_U = 'ce3e919b6c07c03f38d7792a97674739a7813cd9'
ART = 'artifacts/t1_v31_pilots_20261206/'
ARCHIVE_SHA = '69fe765e9fc02843d911792fa511633126f01ccc5675dfb89827e6e1690c383f'
BASELINES = ['sink_recent', 'k_norm', 'random', 'position_prior']


def sha(data):
    return hashlib.sha256(data).hexdigest()


def blob(commit, path):
    return subprocess.check_output(['git', 'show', f'{commit}:{path}'], cwd=ROOT)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def close(actual, expected, path='root'):
    """Only numerical replay allows <=1e-12 roundoff; identities/hashes stay exact."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError('Replay keys differ: ' + path)
        for key in expected:
            close(actual[key], expected[key], path + '/' + key)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError('Replay length differs: ' + path)
        for i, (a, b) in enumerate(zip(actual, expected)):
            close(a, b, path + '/' + str(i))
    elif isinstance(expected, float) and isinstance(actual, (int, float)):
        if not math.isfinite(actual) or not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError('Replay number differs: ' + path)
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError('Replay value differs: ' + path)


def unpack(raw, inventory, destination):
    """Reject traversal, extra/duplicate entries, and corruption before writing anything."""
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != set(inventory):
            raise ValueError('Archive entry coverage differs')
        for name in names:
            target = (destination / name).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError('Unsafe archive path')
            if sha(archive.read(name)) != inventory[name]:
                raise ValueError('Raw archive hash mismatch: ' + name)
        for name in names:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))


def baseline_evidence(commit, task):
    """Select only from validation; recompute EM from all saved baseline predictions."""
    if task == 'p':
        folder, prompt, filename = 't3_taskp', 'synp-v3-qwen3-nonthinking-code-cue', 'baselines_validation.json'
    else:
        folder, prompt, filename = 't3_tasku', 'qwen3-nonthinking-prefix-v2-code-cue', 'calibration.json'
    path = f'artifacts/{folder}/evidence/{filename}'
    payload = blob(commit, path)
    evidence = json.loads(payload)
    labels = [json.loads(line) for line in gzip.decompress(blob(commit,
        f'artifacts/{folder}/data/validation/{prompt}/labels.jsonl.gz')).splitlines()]
    labels = {label['case_id']: label for label in labels}
    if len(labels) != 24 or evidence['split'] != 'validation' or evidence['precision'] != 'bf16':
        raise ValueError('Wrong baseline calibration scope')
    rows = evidence['rows']
    for row in rows:
        if row['case_id'] not in labels or row['em'] != strict_em(row['prediction'], labels[row['case_id']]):
            raise ValueError('Baseline prediction does not replay')
    expected = {(cid, m, s) for cid in labels for m in BASELINES for s in TEST_SCHEDULES}
    selected = [r for r in rows if r['method'] in BASELINES]
    if len(selected) != len(expected) or {(r['case_id'], r['method'], r['schedule']) for r in selected} != expected:
        raise ValueError('Incomplete baseline calibration')
    scores = {m: sum(r['em'] for r in selected if r['method'] == m and r['schedule'] in ['early_drop', 'late_drop']) / 48
              for m in BASELINES}
    best = max(BASELINES, key=scores.__getitem__)
    return {'commit': commit, 'file': path, 'sha256': sha(payload), 'validation_cases': 24,
            'early_late_mean_em': scores, 'selected_baseline': best}


def check_decisions(decision, spec, p, u):
    if (decision['decision'] != 'continue_v3_without_method_changes'
            or decision['pilot_commit'] != PILOT or decision['task_p_baseline_commit'] != TASK_P
            or decision['task_u_commit'] != TASK_U):
        raise ValueError('Wrong decision or evidence commits')
    if decision['method'] != {'trainer_version': 'group-loo-prefix-v3.1',
            'reward_version': 'all-askable-spans-full-survival-v1', 'precision': 'bf16',
            'validation_selection_schedules': ['fixed_448', 'id_shock'],
            'hyperparameters_changed': False, 'task_p_settings_changed': False}:
        raise ValueError('Learning method was not frozen unchanged')
    if (decision['primary_baseline']['method'] != p['selected_baseline'] or p['selected_baseline'] != 'random'
            or decision['primary_baseline']['primary_policy'] != 'rl:main:shock'
            or decision['primary_baseline']['primary_schedules'] != ['early_drop', 'late_drop']
            or spec['validation_selected_baseline'] != 'random'):
        raise ValueError('Task P baseline differs from validation selection')
    task_u = decision['task_u']
    if (task_u['option'] != 'a' or task_u['learned_policy_slots'] != {'control': 3}
            or task_u['policy_seeds'] != [7917, 15511, 29009]
            or task_u['equivalence_a'] != 'rl:control:fixed' or task_u['equivalence_margin'] != 0.05
            or task_u['equivalence_schedules'] != ['early_drop', 'late_drop']
            or task_u['equivalence_b'] != u['selected_baseline'] or u['selected_baseline'] != 'sink_recent'
            or spec['task_u_validation_selected_baseline'] != 'sink_recent'
            or spec['task_u_equivalence_margin'] != 0.05
            or spec['task_u_equivalence'] != [{'name': 'Task U: Task U control policy vs Task U validation-selected sink_recent',
                'task': 'synthetic_code', 'a': 'rl:control:fixed', 'b': 'sink_recent', 'schedules': ['early_drop', 'late_drop']}]):
        raise ValueError('Task U comparison is not independently fixed')
    runner = decision['final_runner']
    if (runner['extension_approved'] is not True
            or runner['task_p_slots'] != {'rl': {'main': 9, 'ablation': 3, 'control': 3}, 'untrained': {'main': 3}}
            or runner['task_u_slots'] != {'rl': {'control': 3}}
            or runner['acceptance_status'] != 'pending_T3_extension_and_validation_smoke'
            or spec['schedules'] != TEST_SCHEDULES or runner['schedules'] != TEST_SCHEDULES
            or decision['formal_training_jobs'] != {'main': 9, 'ablation': 3, 'control': 3}
            or decision['formal_jobs_launched_by_this_decision'] != 0
            or decision['final_split_opened_by_this_decision'] is not False
            or decision['final_evaluation_authorized'] is not False):
        raise ValueError('Wrong formal/final scope')
    # Preserve all original primary/secondary contrasts, Holm family and sampling rules.
    original = json.loads(blob(TASK_P, 'artifacts/t3_v3/analysis_spec.json'))
    allowed = {'status', 'validation_selected_baseline', 'task_u_equivalence',
               'task_u_validation_selected_baseline', 'task_u_baseline_rule'}
    if {k: v for k, v in spec.items() if k not in allowed} != {k: v for k, v in original.items() if k not in allowed}:
        raise ValueError('Predeclared analysis changed beyond the approved baseline choices')


def replay(work):
    """Create a NEW path-rebased diagnosis; original Git/ZIP bytes remain immutable."""
    work.mkdir(parents=True)
    inventory = json.loads(blob(PILOT, ART + 'inventory.json'))
    for path, expected in inventory.items():
        if sha(blob(PILOT, ART + path)) != expected:
            raise ValueError('Outer artifact hash mismatch: ' + path)
    raw = blob(PILOT, ART + 'raw_runs.zip')
    if sha(raw) != ARCHIVE_SHA:
        raise ValueError('Pilot archive differs from reviewed evidence')
    raw_inventory = json.loads(blob(PILOT, ART + 'raw_inventory.json'))
    restored = work / 'restored'
    restored.mkdir()
    unpack(raw, raw_inventory, restored)
    original = load(restored / 'diagnosis/summary.json')
    if (restored / 'diagnosis/summary.json').read_bytes() != blob(PILOT, ART + 'diagnosis.json'):
        raise ValueError('Packaged diagnosis differs from published diagnosis')
    if original['source'] != source_identity():
        raise ValueError('Current training source differs; do not rebind stale pilots')
    gate_path = restored / 'gate.json'
    gate_path.write_bytes(blob(PILOT, ART + 'gate.json'))
    gate = load(gate_path)
    if (not gate['pass'] or not gate['target_precision_numerics_pass'] or gate['episode_precision'] != 'bf16'
            or sha(gate_path.read_bytes()) != original['backend']['gate_sha256']):
        raise ValueError('Pilot BF16 gate mismatch')
    runs = [verify_run(restored / c['run_id'], require_current=True) for c in original['checkpoints']]
    rows = load(restored / 'diagnosis/episodes.json')
    if sha((restored / 'diagnosis/episodes.json').read_bytes()) != original['episodes_sha256']:
        raise ValueError('Diagnostic prediction hash mismatch')
    calculated = summarize_rows(rows, runs, original['backend'])
    for key, value in calculated.items():
        close(value, original[key], key)
    derived = {**original, **calculated, 'checkpoints': [
        {**c, 'path': str((restored / c['run_id'] / 'best.pt').resolve())} for c in original['checkpoints']]}
    write(restored / 'diagnosis/summary.json', derived)
    configs = ROOT / 'configs/t2/v3_bf16'
    native_path = work / 'training_freeze.json'
    frozen = canonical_freeze(configs, restored, restored / 'diagnosis/summary.json', native_path)
    # Exercise the SAME verification function used by the formal trainer, for all 15 jobs.
    for stage in ['main', 'ablation', 'control']:
        for config in matrix(stage):
            verify_training_freeze(native_path, config, gate_path)
    return frozen, derived, {'outer_artifact_hashes_verified': len(inventory),
        'raw_file_hashes_verified': len(raw_inventory), 'canonical_run_audits': len(runs),
        'diagnostic_predictions_replayed': len(rows), 'formal_configs_verified': len(frozen['jobs']),
        'original_diagnosis_sha256': sha(blob(PILOT, ART + 'diagnosis.json')),
        'pilot_archive_sha256': ARCHIVE_SHA, 'current_source_matches_pilots': True,
        'assessments': [m['assessment']['decision'] for m in calculated['pilot_metrics']]}


def normalized_freeze(frozen):
    """Relocation changes local evidence paths and its derived diagnosis hash only."""
    frozen = json.loads(json.dumps(frozen))
    frozen.pop('diagnosis_sha256')
    for checkpoint in frozen['pilot_index']['checkpoints']:
        for key in ['checkpoint_path', 'initial_checkpoint_path', 'final_checkpoint_path']:
            checkpoint[key] = checkpoint['run_id'] + '/' + Path(checkpoint[key]).name
    return frozen


def normalized_diagnosis(diagnosis):
    diagnosis = json.loads(json.dumps(diagnosis))
    for checkpoint in diagnosis['checkpoints']:
        checkpoint['path'] = checkpoint['run_id'] + '/best.pt'
    return diagnosis


def build(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Do not overwrite an existing training freeze package')
    p, u = baseline_evidence(TASK_P, 'p'), baseline_evidence(TASK_U, 'u')
    check_decisions(load(DECISION), load(SPEC), p, u)
    with tempfile.TemporaryDirectory(prefix='t2-v31-replay-') as tmp:
        frozen, derived, checks = replay(Path(tmp) / 'evidence')
    output.mkdir(parents=True)
    write(output / 'training_freeze.json', frozen)
    write(output / 'diagnosis_replay.json', derived)
    receipt = {'schema': 't2-v31-freeze-verification-v1', 'decision_id': load(DECISION)['decision_id'],
        'scope': 'training freeze only; final runner acceptance and final-evaluation freeze are separate',
        'pilot_commit': PILOT, 'checks': checks, 'baseline_selection': {'TaskP': p, 'TaskU': u},
        'current_source': source_identity(),
        'verification_runtime': {'python': sys.version, 'torch': str(torch.__version__),
            'system': platform.system(), 'machine': platform.machine(),
            'cpu_capability': torch.backends.cpu.get_cpu_capability(),
            'runtime_label': os.environ.get('R1_FREEZE_RUNTIME_LABEL', 'native Python process')},
        'bound_files': {path.relative_to(ROOT).as_posix(): sha(path.read_bytes()) for path in [DECISION, SPEC, Path(__file__)]},
        'package_files': {name: sha((output / name).read_bytes()) for name in ['training_freeze.json', 'diagnosis_replay.json']},
        'final_runner_acceptance': 'pending_T3_extension_and_validation_smoke',
        'formal_jobs_launched': 0, 'final_split_opened': False}
    write(output / 'verification.json', receipt)
    return receipt


def verify(package):
    package = Path(package)
    receipt = load(package / 'verification.json')
    expected_bound = {p.relative_to(ROOT).as_posix() for p in [DECISION, SPEC, Path(__file__)]}
    if set(receipt['bound_files']) != expected_bound or set(receipt['package_files']) != {'training_freeze.json', 'diagnosis_replay.json'}:
        raise ValueError('Incomplete package hash inventory')
    for name, expected in receipt['bound_files'].items():
        if sha((ROOT / name).read_bytes()) != expected:
            raise ValueError('Decision/spec/verifier changed: ' + name)
    for name, expected in receipt['package_files'].items():
        if sha((package / name).read_bytes()) != expected:
            raise ValueError('Frozen package hash mismatch: ' + name)
    frozen = load(package / 'training_freeze.json')
    if frozen['diagnosis_sha256'] != sha((package / 'diagnosis_replay.json').read_bytes()):
        raise ValueError('Freeze does not bind the preserved derived diagnosis')
    p, u = baseline_evidence(TASK_P, 'p'), baseline_evidence(TASK_U, 'u')
    check_decisions(load(DECISION), load(SPEC), p, u)
    with tempfile.TemporaryDirectory(prefix='t2-v31-verify-') as tmp:
        replayed, diagnosis, checks = replay(Path(tmp) / 'evidence')
    close(normalized_freeze(frozen), normalized_freeze(replayed))
    close(normalized_diagnosis(load(package / 'diagnosis_replay.json')), normalized_diagnosis(diagnosis))
    close(receipt['checks'], checks)
    close(receipt['baseline_selection'], {'TaskP': p, 'TaskU': u})
    if (receipt['current_source'] != source_identity() or receipt['pilot_commit'] != PILOT
            or receipt['formal_jobs_launched'] != 0 or receipt['final_split_opened'] is not False
            or receipt['final_runner_acceptance'] != 'pending_T3_extension_and_validation_smoke'):
        raise ValueError('False execution/final/source claim in receipt')
    return {'pass': True, **checks, 'final_evaluation_authorized': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['build', 'verify'])
    parser.add_argument('--package', type=Path, default=ROOT / 'artifacts/t2_v31_freeze_20261206')
    args = parser.parse_args()
    result = build(args.package) if args.command == 'build' else verify(args.package)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
