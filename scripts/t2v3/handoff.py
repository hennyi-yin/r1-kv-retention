"""Audit complete v3.1 matrices, retaining initial/final as well as selected checkpoints."""
import json
import pickle
from pathlib import Path

from t2.protocol import MODEL_REVISION, digest
from t2v2.training import file_hash
from .audit import verify_run
from .contract import VERSION, matrix, validate
from .storage import TRAINER_VERSION


def audit(config_dir, runs_dir, stage='main'):
    configs = [validate(json.loads(p.read_text(encoding='utf-8')))
               for p in sorted(Path(config_dir).glob(f'v3-{stage}-*.json'))]
    expected = matrix(stage)
    if (any(c['stage'] != stage for c in configs) or len(configs) != len(expected)
            or {(c['regime'], c['policy_seed']) for c in configs} != {(c['regime'], c['policy_seed']) for c in expected}):
        raise ValueError('Missing/duplicate configuration setting-seed coverage or config stage mismatch')
    shared = [{k: v for k, v in c.items() if k not in ['run_id', 'regime', 'policy_seed', 'action_seed']} for c in configs]
    if any(c != shared[0] for c in shared):
        raise ValueError('Training budgets or feature protocols differ')
    rows, identities = [], set()
    for config in configs:
        folder = Path(runs_dir) / config['run_id']
        row = {'run_id': config['run_id'], 'checkpoint_id': config['run_id'] + '-best',
               'training_setting': config['regime'], 'policy_seed': config['policy_seed'], 'status': 'missing', 'issues': []}
        if folder.exists():
            try:
                verified = verify_run(folder, config)
                manifest, integrity = verified['manifest'], verified['integrity']
                backend = manifest['backend']
                if (not integrity['real_model'] or backend.get('mock_NOT_LLM') or backend.get('backend') != 'qwen_cuda'
                        or backend.get('model_revision') != MODEL_REVISION):
                    raise ValueError('CPU/mock or unpinned outputs are not real main experiments')
                identities.add(digest({'backend': backend, 'source': manifest['source'],
                    'data': manifest['data_artifacts'], 'bank': manifest['case_bank_sha256'],
                    'projection': verified['best']['projection_sha256']}))
                row.update(status='complete', checkpoint_path=str((folder / 'best.pt').resolve()),
                    checkpoint_sha256=file_hash(folder / 'best.pt'), config_sha256=digest(config),
                    selection_update=verified['best']['completed_updates'], selection_metric='strict_generated_code_EM', backend=backend,
                    initial_checkpoint_path=str((folder / 'initial.pt').resolve()), initial_checkpoint_sha256=file_hash(folder / 'initial.pt'),
                    final_checkpoint_path=str((folder / 'final.pt').resolve()), final_checkpoint_sha256=file_hash(folder / 'final.pt'))
            except (ValueError, KeyError, OSError, RuntimeError, EOFError, TypeError, pickle.UnpicklingError) as error:
                row.update(status='incomplete_or_invalid', issues=[str(error)])
        rows.append(row)
    return {'schema_version': VERSION, 'trainer_version': TRAINER_VERSION, 'stage': stage,
            'expected': len(expected), 'checkpoints': rows,
            'complete_real_runs': sum(r['status'] == 'complete' for r in rows),
            'consistent_environment_source_bank_projection': len(identities) <= 1,
            'pass': all(r['status'] == 'complete' for r in rows) and len(identities) <= 1}
