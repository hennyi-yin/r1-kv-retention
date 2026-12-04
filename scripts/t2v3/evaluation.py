"""Hash-bound paired validation. Saved predictions, not editable summaries, determine gates."""
import json
from pathlib import Path

import torch
from t2.protocol import digest
from t2v2.training import file_hash
from t1.queue import write_atomic as write
from .acceptance import assess_pilot
from .audit import verify_run
from .contract import VERSION, source_identity
from .rollout import validate_row
from .storage import TRAINER_VERSION
from .task_adapter import proxy_reward, strict_em
from .training import load_policy

BASELINES = ['sink_recent', 'k_norm', 'random']
DIAGNOSIS_VERSION = 't2v3-paired-validation-v2'


def correlation(rows):
    x = torch.tensor([r['proxy_reward'] for r in rows], dtype=torch.float64)
    y = torch.tensor([r['em'] for r in rows], dtype=torch.float64)
    x, y = x - x.mean(), y - y.mean()
    denominator = (x.square().sum() * y.square().sum()).sqrt()
    return float((x * y).sum() / denominator) if denominator > 0 else None


def _load_runs(checkpoints, backend_identity, device='cpu'):
    runs, identities = [], set()
    for path in map(Path, checkpoints):
        if path.name != 'best.pt':
            raise ValueError('Diagnosis must use the validation-selected best.pt')
        run = verify_run(path.parent, require_current=True)
        manifest = run['manifest']
        if manifest['backend'] != backend_identity:
            raise ValueError('Checkpoint/backend mismatch')
        config = manifest['config']
        if config['stage'] not in ['pilot', 'cpu']:
            raise ValueError('Development diagnosis accepts pilot or CPU fixture only')
        policy, _ = load_policy(path, device, backend_identity)
        initial, _ = load_policy(path.parent / 'initial.pt', device, backend_identity)
        shared = {k: v for k, v in config.items() if k not in ['run_id', 'regime', 'policy_seed', 'action_seed']}
        identities.add(digest({'backend': backend_identity, 'source': manifest['source'], 'config': shared,
            'bank': manifest['case_bank_sha256'], 'projection': manifest['projection_sha256']}))
        runs.append({**run, 'path': path, 'policy': policy, 'initial_policy': initial})
    if not runs or len(identities) != 1:
        raise ValueError('A shared validation bank, budgets, source, backend and projection are required')
    if len({r['manifest']['config']['run_id'] for r in runs}) != len(runs):
        raise ValueError('Duplicate policy run')
    return runs


def _key(row):
    return row['case_id'], row['method_id'], row['schedule_id'], row['training_run_id']


def summarize_rows(rows, runs, backend_identity):
    """Recompute every score and proxy from saved predictions and prefix positions."""
    reference = runs[0]
    cases = {c['case_id']: (c, l) for c, l in reference['bank']['validation']}
    schedules = reference['manifest']['config']['validation_schedules']
    expected = {(cid, method, schedule, None) for cid in cases for method in BASELINES for schedule in schedules}
    expected |= {(cid, 'full_cache', None, None) for cid in cases}
    expected |= {(cid, method, schedule, run['manifest']['config']['run_id'])
                 for run in runs for cid in cases for method in ['rl', 'untrained'] for schedule in schedules}
    if len(rows) != len(expected) or {_key(r) for r in rows} != expected:
        raise ValueError('Missing, duplicate, extra or final validation rows')
    for row in rows:
        case, label = cases[row['case_id']]
        if case['split'] != 'validation':
            raise ValueError('Diagnosis is validation-only')
        validate_row({**row, 'schedule_id': row['schedule_id'] or 'fixed_448'}, case,
                     row['schedule_id'] or 'fixed_448', row['method_id'])
        if row['em'] != strict_em(row['prediction_raw'], label) or row['proxy_reward'] != proxy_reward(label, row['prefix_kept_positions']):
            raise ValueError('Saved EM/proxy does not replay from prediction and positions')
        if row.get('reward_is_EM') is not True or row.get('metric_scope') != 'development_validation':
            raise ValueError('Diagnostic metric scope mismatch')
    mean = lambda selected: sum(r['em'] for r in selected) / len(selected)
    summaries = []
    for method in BASELINES + ['full_cache']:
        for schedule in ([None] if method == 'full_cache' else schedules):
            selected = [r for r in rows if r['method_id'] == method and r['schedule_id'] == schedule]
            summaries.append({'method': method, 'training_run_id': None, 'schedule': schedule,
                              'episodes': len(selected), 'em': mean(selected), 'proxy_em_correlation': correlation(selected)})
    metrics, paired = [], []
    baseline_values = {m: mean([r for r in rows if r['method_id'] == m]) for m in BASELINES}
    best_baseline = max(BASELINES, key=lambda m: baseline_values[m])
    for run in runs:
        config, integrity = run['manifest']['config'], run['integrity']
        run_id = config['run_id']
        selected = [r for r in rows if r['training_run_id'] == run_id and r['method_id'] == 'rl']
        untrained = [r for r in rows if r['training_run_id'] == run_id and r['method_id'] == 'untrained']
        calibration = selected + untrained + [r for r in rows if r['method_id'] in BASELINES]
        for method in ['rl', 'untrained']:
            for schedule in schedules:
                rs = [r for r in rows if r['method_id'] == method and r['training_run_id'] == run_id and r['schedule_id'] == schedule]
                summaries.append({'method': method, 'training_run_id': run_id, 'schedule': schedule,
                                  'episodes': len(rs), 'em': mean(rs), 'proxy_em_correlation': correlation(rs)})
        for cid in cases:
            paired.append({'run_id': run_id, 'case_id': cid,
                'learned_minus_initial': mean([r for r in selected if r['case_id'] == cid]) - mean([r for r in untrained if r['case_id'] == cid]),
                'learned_minus_baseline': mean([r for r in selected if r['case_id'] == cid]) - mean([r for r in rows if r['case_id'] == cid and r['method_id'] == best_baseline])})
        m = {'run_id': run_id, 'scope': 'CPU_fixture' if backend_identity.get('mock_NOT_LLM') else 'real_gpu_validation',
            'gpu_gate_pass': bool(backend_identity.get('gate_sha256')) and not backend_identity.get('mock_NOT_LLM', False),
            'full_cache_em': mean([r for r in rows if r['method_id'] == 'full_cache']),
            'groups_with_reward_variation': integrity['group_signal_fraction'],
            'finite_gradients': integrity['finite_gradients'],
            'frozen_llm': integrity['backend_weights_unchanged'] and integrity['backend_frozen_no_grads'],
            'query_policy_calls': integrity['query_policy_calls'], 'query_evictions': integrity['query_evictions'],
            'training_generated_tokens': integrity['training_generated_tokens'],
            'validation_gain_vs_initial': mean(selected) - mean(untrained),
            'validation_gain_vs_baseline': mean(selected) - baseline_values[best_baseline],
            'proxy_validation_correlation_checked': True, 'proxy_em_correlation': correlation(calibration),
            'policy_only_proxy_em_correlation': correlation(selected), 'paired_validation_cases': len(cases),
            'case_coverage_verified': True, 'strongest_validation_baseline': best_baseline,
            'validation_schedules': schedules, 'trainer_version': TRAINER_VERSION}
        metrics.append({**m, 'assessment': assess_pilot(m)})
    return {'rows': summaries, 'pilot_metrics': metrics, 'paired_case_gains': paired}


def diagnose(checkpoints, backend, output):
    runs = _load_runs(checkpoints, backend.identity, next(backend.model.parameters()).device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    reference = runs[0]
    def episodes(method, policy=None, run_id=None):
        schedules = [None] if method == 'full_cache' else reference['manifest']['config']['validation_schedules']
        for schedule in schedules:
            for case, label in reference['bank']['validation']:
                with torch.no_grad():
                    row, _, _ = backend.run(case, schedule or 'fixed_448', method, policy, generate=True)
                validate_row(row, case, schedule or 'fixed_448', method)
                rows.append({**row, 'schedule_id': schedule, 'training_run_id': run_id,
                    'em': strict_em(row['prediction_raw'], label), 'proxy_reward': proxy_reward(label, row['prefix_kept_positions']),
                    'reward_is_EM': True, 'metric_scope': 'development_validation'})
    for method in BASELINES + ['full_cache']:
        episodes(method)
    for run in runs:
        run_id = run['manifest']['config']['run_id']
        episodes('untrained', run['initial_policy'], run_id)
        episodes('rl', run['policy'], run_id)
    calculated = summarize_rows(rows, runs, backend.identity)
    write(output / 'episodes.json', rows)
    result = {'schema_version': VERSION, 'trainer_version': TRAINER_VERSION, 'diagnosis_version': DIAGNOSIS_VERSION,
        'scope': 'development_validation_only', 'final_split_open': False,
        'independent_validation_cases': len(reference['bank']['validation']), 'episodes': len(rows),
        'episodes_sha256': file_hash(output / 'episodes.json'), 'baseline_rows_shared': True,
        'backend': backend.identity, 'source': source_identity(), 'case_bank_sha256': reference['manifest']['case_bank_sha256'],
        'checkpoints': [{'path': str(r['path'].resolve()), 'sha256': file_hash(r['path']),
                         'initial_sha256': file_hash(r['path'].parent / 'initial.pt'), 'run_id': r['manifest']['config']['run_id']} for r in runs],
        **calculated, 'proxy_calibration_note': 'Descriptive pooled and per-method correlations; repeated cases are not IID. Gains are paired by case.'}
    write(output / 'summary.json', result)
    return result


def verify_diagnosis(path):
    path = Path(path)
    summary = json.loads(path.read_text(encoding='utf-8'))
    if summary.get('diagnosis_version') != DIAGNOSIS_VERSION or summary.get('final_split_open') is not False:
        raise ValueError('Current validation-only diagnosis required')
    if file_hash(path.parent / 'episodes.json') != summary.get('episodes_sha256'):
        raise ValueError('Diagnostic episode hash mismatch')
    runs = _load_runs([c['path'] for c in summary['checkpoints']], summary['backend'])
    for recorded, run in zip(summary['checkpoints'], runs):
        if (recorded['sha256'] != file_hash(run['path']) or recorded['initial_sha256'] != file_hash(run['path'].parent / 'initial.pt')
                or recorded['run_id'] != run['manifest']['config']['run_id']):
            raise ValueError('Diagnosis checkpoint identity mismatch')
    rows = json.loads((path.parent / 'episodes.json').read_text(encoding='utf-8'))
    calculated = summarize_rows(rows, runs, summary['backend'])
    if any(summary.get(key) != value for key, value in calculated.items()):
        raise ValueError('Diagnostic summary differs from recomputed paired scores')
    if (summary.get('source') != source_identity() or summary.get('case_bank_sha256') != runs[0]['manifest']['case_bank_sha256']
            or summary.get('independent_validation_cases') != len(runs[0]['bank']['validation'])
            or summary.get('episodes') != len(rows)):
        raise ValueError('Diagnostic bank, source or coverage mismatch')
    return summary
