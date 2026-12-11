"""T1 serial execution of T2's frozen twenty-job supplementary matrix.

prepare validates the target machine and writes a reviewable queue without
training. run additionally requires a merged-main acceptance receipt. Every
job uses the unchanged T2 wrapper and strict journal auditor; final evaluation
is deliberately outside this queue.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'scripts')]
import t2_supp_train as T
from t1.queue import write_atomic
from t1_native import assets
from t2v3.execution import execution_settings


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def prepared(gate, model, acceptance):
    import torch
    import transformers
    m = T.verify_matrix()
    g, proof = read(gate), read(acceptance)
    if not (g.get('pass') and g.get('target_precision_numerics_pass') and proof.get('pass')):
        raise ValueError('Passing BF16 gate and development acceptance are required')
    if proof.get('scope') != 'development-only execution acceptance, not supplementary final results':
        raise ValueError('Not a development-only acceptance receipt')
    if (proof.get('gate_sha256') != T.sha(gate) or proof.get('jobs') != 219
            or not proof.get('original_rows_byte_preserved') or not proof.get('coverage', {}).get('pass')
            or any(proof.get('coverage', {}).get('failures', {}).values())
            or proof.get('supplementary_final_opened') is not False):
        raise ValueError('Acceptance does not bind this gate and resume smoke')
    if not torch.cuda.is_available():
        raise ValueError('The original CUDA execution machine is required')
    provenance = g['provenance']
    expected = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    transformers=transformers.__version__, cuda=torch.version.cuda,
                    source_hashes=m['sources'], model_assets=assets(model), precision='bf16',
                    execution=execution_settings('cuda'))
    if any(provenance.get(k) != v for k, v in expected.items()):
        raise ValueError('Gate/source/assets/current execution environment mismatch')
    jobs = sorted((j for j in m['jobs'] if j['origin'] == 'new_training'),
                  key=lambda j: (m['new_seeds'].index(j['seed']), m['groups'].index(j['group'])))
    return {'schema': 't1-supp-queue-v1', 'scope': 'twenty new trainings only; no supplementary final',
            'gate_sha256': T.sha(gate), 'matrix_sha256': T.sha(T.MATRIX),
            'acceptance_sha256': T.sha(acceptance), 'wrapper_bindings': T.binding(),
            'queue_driver_sha256': T.sha(Path(__file__)), 'jobs': [
                {'run_id': j['run_id'], 'seed': j['seed'], 'group': j['group'],
                 'config_path': j['config_path'], 'config_sha256': j['config_sha256'],
                 'updates': 48, 'rollouts': 1536} for j in jobs]}


def run(args, plan):
    approval = read(args.launch_receipt)
    if (approval.get('scope') != 'T1 supplementary launch after merged dependency acceptance'
            or not approval.get('pass') or approval.get('matrix_sha256') != plan['matrix_sha256']
            or approval.get('gate_sha256') != plan['gate_sha256']
            or approval.get('acceptance_sha256') != plan['acceptance_sha256']):
        raise ValueError('A matching merged-main launch acceptance receipt is required')
    dependencies = approval.get('dependency_heads', {})
    if set(dependencies) != {'21', '22'} or not all(dependencies.values()):
        raise ValueError('Both accepted dependency heads are required')
    main = subprocess.check_output(['git', 'rev-parse', 'origin/main'], cwd=ROOT, text=True).strip()
    if approval.get('accepted_main') != main:
        raise ValueError('Launch receipt must name the fetched origin/main')
    subprocess.run(['git', 'merge-base', '--is-ancestor', main, 'HEAD'], cwd=ROOT, check=True)
    for commit in dependencies.values():
        subprocess.run(['git', 'merge-base', '--is-ancestor', commit, approval['accepted_main']], cwd=ROOT, check=True)
    for job in plan['jobs']:
        T.checked_job(args.freeze, args.gate, ROOT / job['config_path'])
    if plan['wrapper_bindings'] != T.binding():
        raise ValueError('Wrapper bindings changed during preparation')
    identity = {k: v for k, v in plan.items() if k != 'jobs'} | {
        'freeze_sha256': T.sha(args.freeze), 'launch_receipt_sha256': T.sha(args.launch_receipt),
        'model_directory': str(args.model_dir.resolve())}
    args.output.mkdir(parents=True, exist_ok=True)
    state_path, lock = args.output / 'execution.json', args.output / 'queue.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, 'w') as f:
        f.write(str(os.getpid()))
    state = None
    sleep_guard = None
    try:
        if sys.platform == 'win32':
            import ctypes
            sleep_guard = ctypes.windll.kernel32
            if not sleep_guard.SetThreadExecutionState(0x80000001):
                raise OSError('Could not prevent idle system sleep during the queue')
        if state_path.exists():
            if not args.resume:
                raise ValueError('Existing queue requires --resume')
            state = read(state_path)
            if state['identity'] != identity:
                raise ValueError('Queue identity changed; refuse mixing experiments')
        else:
            if args.resume:
                raise ValueError('No existing queue to resume')
            state = {'identity': identity, 'jobs': [{**j, 'status': 'pending'} for j in plan['jobs']],
                     'events': [], 'started_unix': time.time(), 'status': 'running',
                     'supplementary_final_executed': False}
        def save():
            write_atomic(state_path, state)
        env = dict(os.environ, PYTHONUTF8='1', PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1',
                   R1_MODEL_DIR=str(args.model_dir), R1_TOKENIZER_DIR=str(args.model_dir),
                   R1_DEVICE='cuda', R1_PRECISION='bf16')
        def child(name, command):
            if T.binding() != plan['wrapper_bindings'] or T.sha(args.freeze) != identity['freeze_sha256']:
                raise ValueError('Frozen dependencies changed')
            event = {'name': name, 'started_unix': time.time(), 'status': 'running'}
            log = args.output / f"{name}-attempt{sum(e['name'] == name for e in state['events']):02d}.log"
            event['log'] = log.name
            state['events'].append(event); save()
            with log.open('w', encoding='utf-8') as f:
                proc = subprocess.Popen([sys.executable, *command], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
                event['pid'] = proc.pid; save()
                code = proc.wait()
            event.update(exit_code=code, finished_unix=time.time(), status='success' if code == 0 else 'failed'); save()
            if code:
                raise RuntimeError(f'{name}: exit {code}; see {log}')
        state['status'] = 'running'
        save()
        for job in state['jobs']:
            if job['status'] == 'complete':
                continue
            folder = args.output / 'runs' / job['run_id']
            command = ['tools/t2_supp_train.py', 'train', '--freeze', str(args.freeze), '--gate', str(args.gate),
                       '--config', str(ROOT / job['config_path']), '--model-dir', str(args.model_dir), '--output', str(folder)]
            if folder.exists():
                command.append('--resume')
            job.update(status='running', started_unix=time.time()); save()
            child(job['run_id'], command)
            child(job['run_id'] + '-audit', ['scripts/t2v3_run.py', 'verify-run', '--run', str(folder)])
            integrity = read(folder / 'integrity.json')
            if not (integrity['pass'] and integrity['real_model'] and integrity['optimizer_steps'] == 48
                    and integrity['train_episodes'] == 1536):
                raise ValueError('Run did not meet the declared budget/integrity')
            job.update(status='complete', finished_unix=time.time(), best_checkpoint_sha256=T.sha(folder / 'best.pt')); save()
        index_dir = args.output / 'indexes'
        if index_dir.exists():
            index_dir = args.output / f'indexes-recheck-{time.time_ns()}'
        child('supplementary-index', ['tools/t2_supp_index.py', '--runs', str(args.output / 'runs'),
              '--freeze', str(args.freeze), '--gate', str(args.gate), '--output', str(index_dir)])
        if not read(index_dir / 'audit.json')['pass']:
            raise ValueError('Supplementary cohort audit failed')
        state.update(status='complete', finished_unix=time.time(), indexes=str(index_dir)); save()
    except BaseException as error:
        if state is not None:
            state.update(status='failed', failure=str(error), failed_unix=time.time())
            write_atomic(state_path, state)
        raise
    finally:
        if sleep_guard is not None:
            sleep_guard.SetThreadExecutionState(0x80000000)
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'run'])
    for name in ['gate', 'model-dir', 'acceptance', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--freeze', type=Path)
    parser.add_argument('--launch-receipt', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    plan = prepared(args.gate, args.model_dir, args.acceptance)
    if args.command == 'prepare':
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({'jobs': len(plan['jobs']), 'updates': 960, 'rollouts': 30720, 'training_started': False}))
    else:
        if args.freeze is None or args.launch_receipt is None:
            parser.error('run requires --freeze and --launch-receipt')
        run(args, plan)
