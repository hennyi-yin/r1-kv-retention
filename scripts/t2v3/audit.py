"""Offline semantic verification shared by CPU evidence, diagnosis and T1/T3 handoff."""
import json
import math
from pathlib import Path

import torch
from t2.protocol import digest
from .contract import group_stream, source_identity, validate
from .data import data_provenance
from .objective import group_advantages
from .rollout import validate_row
from .storage import verify_artifacts, verify_journal
from .task_adapter import proxy_reward, validate_reward_pair


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def verify_run(folder, config=None, require_current=False):
    from .training import load_policy
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    actual = validate(manifest['config'])
    if config is not None and config != actual:
        raise ValueError('Run differs from declared configuration')
    config = actual
    if digest(config) != manifest['config_sha256']:
        raise ValueError('Manifest config hash mismatch')
    integrity = verify_artifacts(folder, manifest)
    identity = {k: v for k, v in manifest.items() if k not in ['status', 'completed_updates', 'artifact_sha256']}
    journal = verify_journal(folder, identity)
    if len(journal['updates']) != config['updates']:
        raise ValueError('Incomplete committed journal')
    if require_current and (manifest['source'] != source_identity() or manifest['data_artifacts'] != data_provenance(config)):
        raise ValueError('Run source or data differs from current diagnosis')
    bank = json.loads((folder / 'case_bank.json').read_text(encoding='utf-8'))
    if bank['sha256'] != manifest['case_bank_sha256'] or bank['sha256'] != digest({'train': bank['train'], 'validation': bank['validation']}):
        raise ValueError('Case bank hash mismatch')
    if len(bank['train']) != config['train_pool_size'] or len(bank['validation']) != config['validation_cases']:
        raise ValueError('Wrong train/validation bank size')
    fixture = config['stage'] == 'cpu' and manifest['backend'].get('mock_NOT_LLM') is True
    seen = set()
    for split in ['train', 'validation']:
        for case, label in bank[split]:
            validate_reward_pair(case, label, allow_fixture=fixture)
            if case['split'] != split or label['context_hash'] in seen:
                raise ValueError('Duplicate context or contaminated split')
            seen.add(label['context_hash'])
    loaded = {}
    for name in ['initial', 'best', 'final']:
        _, state = load_policy(folder / (name + '.pt'), expected_backend=manifest['backend'])
        for field in identity:
            if state.get(field) != identity[field]:
                raise ValueError('Checkpoint provenance mismatch: ' + field)
        loaded[name] = state
    if loaded['initial']['completed_updates'] != 0 or loaded['final']['completed_updates'] != config['updates']:
        raise ValueError('Initial/final update mismatch')
    episodes, groups, learning, validations = [_rows(folder / (n + '.jsonl')) for n in ['episodes', 'groups', 'learning', 'validation']]
    expected_groups = config['updates'] * config['cases_per_update']
    if len(groups) != expected_groups or len(episodes) != expected_groups * config['group_size'] or len(learning) != config['updates']:
        raise ValueError('Wrong episode/group/update coverage')
    order = group_stream(config)
    for index, group in enumerate(groups):
        pool_index, schedule = order[index]
        case, label = bank['train'][pool_index]
        if group['group_index'] != index or group['case_id'] != case['case_id'] or group['schedule_id'] != schedule:
            raise ValueError('Group case/schedule order mismatch')
        rows = episodes[index * config['group_size']:(index + 1) * config['group_size']]
        for rollout, row in enumerate(rows):
            validate_row(row, case, schedule, training=True)
            if (row['episode_index'] != index * config['group_size'] + rollout or row['group_index'] != index
                    or row['rollout_index'] != rollout or row['pool_index'] != pool_index
                    or row['reward_is_EM'] is not False or row['reward_metric'] != config['proxy_reward_version']
                    or row['policy_seed'] != config['policy_seed'] or row['training_setting'] != config['regime']):
                raise ValueError('Training row grouping or reward protocol mismatch')
            if row['reward'] != proxy_reward(label, row['prefix_kept_positions']):
                raise ValueError('Training proxy reward does not replay')
        rewards = [r['reward'] for r in rows]
        if group['rewards'] != rewards or group['nonconstant'] != (max(rewards) > min(rewards)):
            raise ValueError('Group returns or signal flag mismatch')
        if not torch.allclose(torch.tensor(group['advantages']), group_advantages(rewards), atol=1e-7, rtol=0):
            raise ValueError('Group baseline is not leave-one-out')
    committed_validations = [{'update': 0, 'score': loaded['initial']['initial_validation'], 'selected': False}]
    committed_policy = {}
    for update, row in enumerate(learning, 1):
        if (row['update'] != update or row['optimizer_steps_this_update'] != 1
                or row['max_live_rollout_graphs'] != config['group_size']
                or not math.isfinite(row['grad_norm_preclip'])
                or not 0 <= row['grad_norm_postclip'] <= config['grad_clip'] + 1e-5):
            raise ValueError('Optimizer count, memory protocol or clipped gradients invalid')
        state = torch.load(folder / 'updates' / f'u{update:06d}.pt', map_location='cpu', weights_only=True)
        a, b = (update - 1) * config['cases_per_update'], update * config['cases_per_update']
        if (state['groups'] != groups[a:b] or state['episodes'] != episodes[a * config['group_size']:b * config['group_size']]
                or state['learning'] != row):
            raise ValueError('Derived logs differ from committed update')
        if state['validation'] is not None:
            committed_validations.append(state['validation'])
        if update in [loaded['best']['completed_updates'], config['updates']]:
            committed_policy[update] = state['policy']
    if validations != committed_validations:
        raise ValueError('Validation scores differ from committed journal')
    expected_val = [0] + [i for i in range(1, config['updates'] + 1)
                         if i % config['validation_every_updates'] == 0 or i == config['updates']]
    if [r['update'] for r in validations] != expected_val or any(not math.isfinite(r['score']) or not 0 <= r['score'] <= 1 for r in validations):
        raise ValueError('Wrong validation coverage or scores')
    chosen = max(validations[1:], key=lambda r: r['score'])
    if (loaded['best']['completed_updates'] != chosen['update'] or loaded['best']['best_validation'] != chosen['score']
            or loaded['final']['best_update'] != chosen['update'] or integrity['best_update'] != chosen['update']):
        raise ValueError('Best checkpoint is not the earliest validation maximum')
    for role, update in [('best', chosen['update']), ('final', config['updates'])]:
        if any(not torch.equal(value, committed_policy[update][key]) for key, value in loaded[role]['policy'].items()):
            raise ValueError('Published policy differs from its committed update')
    if (integrity['training_generated_tokens'] != 0 or integrity['query_policy_calls'] != 0 or integrity['query_evictions'] != 0
            or integrity['case_groups'] != expected_groups or integrity['train_episodes'] != len(episodes)
            or integrity['optimizer_steps'] != config['updates'] or not integrity['projection_unchanged']):
        raise ValueError('Integrity contradicts training logs')
    return {'manifest': manifest, 'integrity': integrity, 'bank': bank, **loaded}
