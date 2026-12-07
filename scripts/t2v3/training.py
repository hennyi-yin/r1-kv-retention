"""Canonical T2 grouped REINFORCE: group-wise backward, one optimizer step per update.

The proxy, initialization, 8-case/G=4 budgets and validation-only selection are
unchanged. A hashed atomic journal defines which update is actually committed.
"""
import copy
import hashlib
import json
import math
from pathlib import Path

import torch
from t2.backends import parameter_hash
from t2.protocol import digest
from t2v2.training import file_hash
from t1.queue import write_atomic as write
from .contract import VERSION, group_stream, source_identity, validate
from .data import make_bank, data_provenance
from .execution import execution_settings
from .features import FEATURES, fixed_projection
from .objective import group_advantages, group_objective
from .policy import RetainerV3
from .rollout import validate_row
from .storage import (TRAINER_VERSION, artifact_hashes, commit_update, initialize,
                      quarantine_uncommitted, run_lock, save_checkpoint as save,
                      verify_artifacts, verify_journal)
from .task_adapter import proxy_reward, strict_em, validate_reward_pair


def projection_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def new_policy(config, device):
    return RetainerV3(config['value_dim'], config['projection_seed'], config['content_layer'],
                      config['content_features'], config['history_features']).to(device=device, dtype=torch.float32)


def load_policy(path, device='cpu', expected_backend=None):
    """Inference still accepts earlier v3 weights. Resume/audits require the new journal."""
    data = torch.load(path, map_location='cpu', weights_only=True)
    if data.get('schema_version') != VERSION or data.get('features') != FEATURES:
        raise ValueError('Expected v3 checkpoint; v2 cannot be relabelled as content-aware')
    config = validate(data['config'])
    if data['config_sha256'] != digest(config):
        raise ValueError('Config hash mismatch')
    if expected_backend is not None and data['backend'] != expected_backend:
        raise ValueError('Backend mismatch')
    if type(data.get('completed_updates')) is not int or not 0 <= data['completed_updates'] <= config['updates']:
        raise ValueError('Invalid update count')
    # Loading a checkpoint must not consume the caller's global RNG stream.
    target = torch.device(device)
    with torch.random.fork_rng(devices=[target] if target.type == 'cuda' else []):
        policy = new_policy(config, target)
    if any(v.dtype != torch.float32 for v in data['policy'].values()):
        raise ValueError('Controller parameters and projection must be FP32')
    policy.load_state_dict(data['policy'], strict=True)
    expected = fixed_projection(config['value_dim'], config['projection_seed'])
    if not torch.equal(policy.content_projection.cpu(), expected) or projection_hash(expected) != data['projection_sha256']:
        raise ValueError('Fixed projection mismatch')
    if any(not torch.isfinite(p).all() for p in policy.state_dict().values()) or not -4 <= float(policy.log_tau) <= 2:
        raise ValueError('Invalid weights or temperature')
    return policy.eval(), data


def evaluate(backend, policy, config, validation):
    if not validation:
        raise ValueError('Nonempty validation bank required')
    outcomes = []
    with torch.no_grad():
        for schedule in config['validation_schedules']:
            for case, label in validation:
                validate_reward_pair(case, label, allow_fixture=config['stage'] == 'cpu')
                if case['split'] != 'validation':
                    raise ValueError('Checkpoint selection is validation-only')
                row, _, _ = backend.run(case, schedule, 'rl', policy, generate=True,
                                         history_features=config['history_features'])
                validate_row(row, case, schedule)
                outcomes.append(strict_em(row['prediction_raw'], label))
    return sum(outcomes) / len(outcomes)


def _provenance(state, base):
    for key in ['trainer_version', 'config_sha256', 'source', 'backend', 'case_bank_sha256', 'llm_sha256', 'data_artifacts', 'execution']:
        if state.get(key) != base[key]:
            raise ValueError('Resume provenance mismatch: ' + key)


def _write_rows(path, rows):
    import os
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def train(config, backend, output, resume=False, max_updates=None):
    validate(config)
    if max_updates is not None and (type(max_updates) is not int or max_updates < 1):
        raise ValueError('Positive max_updates required')
    identity = copy.deepcopy(backend.identity)
    if identity['precision'] != config['precision']:
        raise ValueError('Precision differs from backend')
    fixture = identity.get('mock_NOT_LLM') is True
    if config['stage'] == 'cpu' and not fixture:
        raise ValueError('CPU smoke configurations require an explicit non-LLM fixture')
    if config['stage'] != 'cpu' and fixture:
        raise ValueError('Fixture outputs cannot populate real experiment jobs')
    if any(p.requires_grad or p.grad is not None for p in backend.model.parameters()):
        raise ValueError('Freeze LLM and clear its gradients before training')
    if any(module.training for module in backend.model.modules()):
        raise ValueError('Frozen LLM must be in evaluation mode')
    device = next(backend.model.parameters()).device
    expected_dtype = {'fp32': torch.float32, 'fp16': torch.float16, 'bf16': torch.bfloat16}[config['precision']]
    if next(backend.model.parameters()).dtype != expected_dtype:
        raise ValueError('Actual frozen-model dtype differs from declared precision')
    if config['stage'] != 'cpu' and (device.type != 'cuda' or identity.get('backend') != 'qwen_cuda'):
        raise ValueError('Real stages require the verified CUDA backend')
    # One writer per run, including resume and final artifact publication.
    with run_lock(output, resume) as output:
        return _train_locked(config, backend, output, identity, device, max_updates)


def _train_locked(config, backend, output, identity, device, max_updates):
    source, artifacts = source_identity(), data_provenance(config)
    bank, validation, bank_hash = make_bank(backend.tokenizer, config)
    for case, label in bank + validation:
        validate_reward_pair(case, label, allow_fixture=config['stage'] == 'cpu')
    if source_identity() != source or data_provenance(config) != artifacts:
        raise RuntimeError('Source or data changed during bank preparation')
    llm_hash = parameter_hash(backend.model)
    updates_dir = output / 'updates'
    updates_dir.mkdir(exist_ok=True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config['policy_seed'])
        policy = new_policy(config, device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config['learning_rate'])
    generator = torch.Generator(device=device).manual_seed(config['action_seed'])
    initial_score, best, best_update, completed = None, -math.inf, None, 0
    base = {'schema_version': VERSION, 'trainer_version': TRAINER_VERSION, 'features': FEATURES,
            'config': config, 'config_sha256': digest(config), 'backend': identity,
            'source': source, 'data_artifacts': artifacts, 'execution': execution_settings(device), 'case_bank_sha256': bank_hash,
            'llm_sha256': llm_hash, 'projection_sha256': projection_hash(policy.content_projection),
            'validation_selection_metric': 'strict_generated_code_EM'}

    def checkpoint(update, **extra):
        return {**base, 'policy': policy.state_dict(), 'optimizer': optimizer.state_dict(),
                'action_rng_state': generator.get_state(), 'torch_rng_state': torch.get_rng_state(),
                'cuda_rng_state': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                'completed_updates': update, 'best_validation': best, 'best_update': best_update,
                'initial_validation': initial_score, **extra}

    initial_path = output / 'initial.pt'
    if initial_path.exists():
        # Verify every committed byte before deserializing optimizer/reward state.
        journal = verify_journal(output, base)
        _, initial = load_policy(initial_path, expected_backend=identity)
        _provenance(initial, base)
        initial_score = initial['initial_validation']
        manifest_path = output / 'manifest.json'
        if manifest_path.is_file():
            previous = json.loads(manifest_path.read_text(encoding='utf-8'))
            if previous.get('status') == 'complete':
                _provenance(previous, base)
                return verify_artifacts(output, previous)  # immutable, idempotent completed resume
        quarantine_uncommitted(output, journal)
        completed = len(journal['updates'])
        state_path = updates_dir / f'u{completed:06d}.pt' if completed else initial_path
        policy, state = load_policy(state_path, device, identity)
        _provenance(state, base)
        if state['completed_updates'] != completed:
            raise ValueError('Checkpoint update count differs from committed journal')
        best, best_update = state['best_validation'], state['best_update']
        optimizer = torch.optim.Adam(policy.parameters(), lr=config['learning_rate'])
        optimizer.load_state_dict(state['optimizer'])
        for values in optimizer.state.values():
            for key, value in values.items():
                if isinstance(value, torch.Tensor):
                    if not torch.isfinite(value).all():
                        raise ValueError('Nonfinite optimizer state')
                    if key != 'step':
                        values[key] = value.to(device)
        generator.set_state(state['action_rng_state'].cpu())
        torch.set_rng_state(state['torch_rng_state'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng_state'].cpu(), device)
    else:
        if any(p.name not in ['updates', 'training.lock'] for p in output.iterdir()):
            raise ValueError('Incomplete setup; fresh directory required')
        initial_score = evaluate(backend, policy, config, validation)
        save(initial_path, checkpoint(0))
        journal = initialize(output, base)
    write(output / 'config.json', config)
    write(output / 'case_bank.json', {'sha256': bank_hash, 'train': bank, 'validation': validation})
    initial_weights = torch.load(initial_path, map_location='cpu', weights_only=True)['policy']
    write(output / 'manifest.json', {**base, 'status': 'running', 'completed_updates': completed})
    order = group_stream(config)
    stop = min(config['updates'], completed + max_updates) if max_updates is not None else config['updates']
    try:
        for update in range(completed + 1, stop + 1):
            policy.train()
            optimizer.zero_grad(set_to_none=True)
            groups, episode_rows, group_logs = [], [], []
            for group_index in range((update - 1) * config['cases_per_update'], update * config['cases_per_update']):
                pool_index, schedule = order[group_index]
                case, label = bank[pool_index]
                rewards, logps, entropies = [], [], []
                for rollout_index in range(config['group_size']):
                    row, logp, entropy = backend.run(case, schedule, 'rl', policy, train=True,
                        generator=generator, history_features=config['history_features'], generate=False)
                    validate_row(row, case, schedule, training=True)
                    if logp is None or entropy is None:
                        raise RuntimeError('No trainable eviction decisions')
                    reward = proxy_reward(label, row['prefix_kept_positions'])
                    rewards.append(reward)
                    logps.append(logp)
                    entropies.append(entropy)
                    episode_rows.append({**row, 'episode_index': group_index * config['group_size'] + rollout_index,
                        'group_index': group_index, 'rollout_index': rollout_index, 'pool_index': pool_index,
                        'training_setting': config['regime'], 'policy_seed': config['policy_seed'],
                        'reward': reward, 'reward_metric': config['proxy_reward_version'], 'reward_is_EM': False})
                loss, advantages, policy_loss, entropy_loss = group_objective(
                    rewards, logps, entropies, config['entropy_coefficient'])
                # Same mean objective, one group's graphs live at a time. No step until all B groups.
                (loss / config['cases_per_update']).backward()
                group_logs.append((float(policy_loss.detach()), float(entropy_loss.detach()),
                                   float(torch.stack(entropies).mean().detach())))
                groups.append({'group_index': group_index, 'case_id': case['case_id'], 'schedule_id': schedule,
                    'rewards': rewards, 'advantages': advantages.cpu().tolist(), 'nonconstant': max(rewards) > min(rewards)})
                del loss, advantages, policy_loss, entropy_loss, logps, entropies
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in policy.parameters()):
                raise RuntimeError('Nonfinite or missing accumulated gradients')
            norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), config['grad_clip']))
            postclip = float(torch.stack([p.grad.detach().square().sum() for p in policy.parameters()]).sum().sqrt())
            optimizer.step()
            policy.constrain_temperature()
            if not math.isfinite(norm) or any(not torch.isfinite(p).all() for p in policy.parameters()):
                raise RuntimeError('Nonfinite update')
            value, selected = None, False
            if update % config['validation_every_updates'] == 0 or update == config['updates']:
                value = evaluate(backend, policy.eval(), config, validation)
                selected = value > best
                if selected:
                    best, best_update = value, update
            normalized = [e['normalized_entropy'] for r in episode_rows for e in r['action_events']
                          if e.get('normalized_entropy') is not None]
            mean = lambda column: sum(v[column] for v in group_logs) / len(group_logs)
            logs = {'update': update, 'episodes': update * config['cases_per_update'] * config['group_size'],
                'proxy_reward_mean': sum(r['reward'] for r in episode_rows) / len(episode_rows),
                'group_signal_fraction': sum(g['nonconstant'] for g in groups) / len(groups),
                'zero_advantage_groups': sum(not g['nonconstant'] for g in groups),
                'temperature': float(policy.temperature.detach()), 'loss': mean(0) + mean(1),
                'policy_loss': mean(0), 'entropy_loss': mean(1), 'entropy': mean(2),
                'grad_norm_preclip': norm, 'grad_norm_postclip': postclip,
                'normalized_entropy': sum(normalized) / len(normalized) if normalized else None,
                'optimizer_steps_this_update': 1, 'max_live_rollout_graphs': config['group_size']}
            if source_identity() != source or data_provenance(config) != artifacts:
                raise RuntimeError('Source or data changed before update commit')
            commit_update(output, journal, update, checkpoint(update, episodes=episode_rows, groups=groups,
                learning=logs, validation={'update': update, 'score': value, 'selected': selected} if value is not None else None))
            completed = update
            print(json.dumps(logs), flush=True)
        if completed != config['updates']:
            write(output / 'manifest.json', {**base, 'status': 'paused_at_update_boundary', 'completed_updates': completed})
            return {'complete': False, 'completed_updates': completed, 'real_model': not identity.get('mock_NOT_LLM', False)}
        episodes, groups, learning = [], [], []
        validations = [{'update': 0, 'score': initial_score, 'selected': False}]
        for update in range(1, completed + 1):
            state = torch.load(updates_dir / f'u{update:06d}.pt', map_location='cpu', weights_only=True)
            episodes.extend(state['episodes'])
            groups.extend(state['groups'])
            learning.append(state['learning'])
            if state['validation'] is not None:
                validations.append(state['validation'])
        for name, rows in [('episodes', episodes), ('groups', groups), ('learning', learning), ('validation', validations)]:
            _write_rows(output / (name + '.jsonl'), rows)
        save(output / 'final.pt', checkpoint(completed))
        best_state = torch.load(updates_dir / f'u{best_update:06d}.pt', map_location='cpu', weights_only=True)
        for key in ['episodes', 'groups', 'learning', 'validation']:
            best_state.pop(key, None)
        save(output / 'best.pt', best_state)
        loaded, _ = load_policy(output / 'final.pt', device, identity)
        probe = torch.linspace(-1, 1, 175, device=device).reshape(7, 25)
        delta = sum(float((v.detach().cpu() - initial_weights[k]).square().sum())
                    for k, v in policy.state_dict().items() if k != 'content_projection') ** .5
        integrity = {'trainer_version': TRAINER_VERSION, 'finite_gradients': all(math.isfinite(r['grad_norm_preclip']) for r in learning),
            'controller_delta_l2': delta, 'checkpoint_logits_identical': torch.equal(loaded(probe), policy(probe)),
            'projection_unchanged': torch.equal(policy.content_projection.detach().cpu(), initial_weights['content_projection']),
            'backend_weights_unchanged': parameter_hash(backend.model) == llm_hash,
            'backend_frozen_no_grads': all(not p.requires_grad and p.grad is None for p in backend.model.parameters()),
            'train_episodes': len(episodes), 'case_groups': len(groups), 'unique_train_cases': len({r['case_id'] for r in episodes}),
            'training_generated_tokens': sum(r['generated_tokens'] for r in episodes),
            'query_policy_calls': sum(r['query_policy_calls'] for r in episodes), 'query_evictions': sum(r['query_evictions'] for r in episodes),
            'group_signal_fraction': sum(g['nonconstant'] for g in groups) / len(groups),
            'nominal_token_weighted_capacity': sum(r['schedule_stats']['weighted_budget'] for r in episodes) / (1024 * len(episodes)),
            'realized_token_weighted_occupancy': sum(t['chunk_tokens'] * t['resident_tokens_after_append'] for r in episodes for t in r['prefix_trace']) / (1024 * len(episodes)),
            'initial_validation': initial_score, 'best_validation': best, 'best_update': best_update,
            'optimizer_steps': len(learning), 'journal_updates_verified': len(journal['updates']),
            'real_model': not identity.get('mock_NOT_LLM', False)}
        integrity['pass'] = bool(delta > 0 and all(integrity[k] for k in [
            'finite_gradients', 'checkpoint_logits_identical', 'projection_unchanged', 'backend_weights_unchanged', 'backend_frozen_no_grads'])
            and integrity['training_generated_tokens'] == integrity['query_policy_calls'] == integrity['query_evictions'] == 0)
        if source_identity() != source or data_provenance(config) != artifacts:
            raise RuntimeError('Source or data changed during run')
        write(output / 'integrity.json', integrity)
        write(output / 'manifest.json', {**base, 'status': 'complete' if integrity['pass'] else 'failed_integrity',
            'completed_updates': completed, 'artifact_sha256': artifact_hashes(output, journal)})
        if not integrity['pass']:
            raise RuntimeError('Training integrity failure')
        return integrity
    except Exception as error:
        write(output / 'failure.json', {'type': type(error).__name__, 'reason': str(error),
                                      'committed_updates': len(journal['updates'])})
        raise
