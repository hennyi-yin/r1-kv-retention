"""Prevent a prepared queue or stale approval from launching training."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('queue_tool', ROOT / 'tools/t1_supp_queue.py')
Q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Q)


@pytest.mark.parametrize('fault', ['missing_approval', 'different_matrix', 'different_gate', 'different_acceptance'])
def test_approval_failure_does_not_create_outputs_or_spawn_training(tmp_path, monkeypatch, fault):
    receipt = {'pass': True, 'scope': 'T1 supplementary launch after merged dependency acceptance',
               'matrix_sha256': 'matrix', 'gate_sha256': 'gate', 'acceptance_sha256': 'acceptance'}
    if fault == 'missing_approval':
        receipt['pass'] = False
    else:
        receipt[{'different_matrix': 'matrix_sha256', 'different_gate': 'gate_sha256',
                 'different_acceptance': 'acceptance_sha256'}[fault]] = 'other'
    path = tmp_path / 'approval.json'
    path.write_text(json.dumps(receipt))
    def forbidden(*args, **kwargs):
        pytest.fail('Training subprocess must not start')
    monkeypatch.setattr(Q.subprocess, 'run', forbidden)
    monkeypatch.setattr(Q.subprocess, 'Popen', forbidden)
    args = SimpleNamespace(launch_receipt=path, output=tmp_path / 'runs')
    plan = {'matrix_sha256': 'matrix', 'gate_sha256': 'gate', 'acceptance_sha256': 'acceptance'}
    with pytest.raises(ValueError, match='merged-main'):
        Q.run(args, plan)
    assert not args.output.exists()


def test_unmerged_dependency_is_refused_before_job_or_model_access(tmp_path, monkeypatch):
    receipt = {'pass': True, 'scope': 'T1 supplementary launch after merged dependency acceptance',
               'matrix_sha256': 'matrix', 'gate_sha256': 'gate', 'acceptance_sha256': 'acceptance',
               'dependency_heads': {'21': 'unmerged', '22': 'other'}, 'accepted_main': 'main'}
    path = tmp_path / 'approval.json';path.write_text(json.dumps(receipt))
    def unmerged(*args, **kwargs):
        raise Q.subprocess.CalledProcessError(1, args[0])
    monkeypatch.setattr(Q.subprocess, 'run', unmerged)
    monkeypatch.setattr(Q.subprocess, 'check_output', lambda *args, **kwargs: 'main\n')
    monkeypatch.setattr(Q.T, 'checked_job', lambda *args: pytest.fail('No training/job access before merge acceptance'))
    args = SimpleNamespace(launch_receipt=path, output=tmp_path / 'runs')
    plan = {'matrix_sha256': 'matrix', 'gate_sha256': 'gate', 'acceptance_sha256': 'acceptance'}
    with pytest.raises(Q.subprocess.CalledProcessError):
        Q.run(args, plan)
    assert not args.output.exists()


def test_empty_dependency_set_cannot_bypass_merge_acceptance(tmp_path):
    receipt = {'pass': True, 'scope': 'T1 supplementary launch after merged dependency acceptance',
               'matrix_sha256': 'matrix', 'gate_sha256': 'gate', 'acceptance_sha256': 'acceptance',
               'dependency_heads': {}, 'accepted_main': 'main'}
    path = tmp_path / 'approval.json';path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='Both accepted'):
        Q.run(SimpleNamespace(launch_receipt=path, output=tmp_path / 'runs'),
              {'matrix_sha256': 'matrix', 'gate_sha256': 'gate', 'acceptance_sha256': 'acceptance'})
    assert not (tmp_path / 'runs').exists()
