"""Vectorized block pooling and one physical gather per enforcement.

Actions remain sequential: each log probability conditions on surviving blocks
and current occupancy. No model forward occurs between these actions.
"""
import math
import time
import torch
from torch.distributions import Categorical
from .block_ops import block_layout, block_rms, legacy_features


def compact(cache, indices):
    for layer in cache.layers:
        layer.keys = layer.keys.index_select(2, indices).contiguous()
        layer.values = layer.values.index_select(2, indices).contiguous()


def evict(cache, pos, capacity, method, policy, train, rng, delta, action_generator=None, history_features=True,
          diagnostics=None, synchronize=None, capture_candidates=False):
    if len(pos) <= capacity:
        return pos, [], [], []
    if capacity < 1:
        raise ValueError('Positive capacity required')
    if synchronize is not None:
        synchronize()
    started = time.perf_counter()
    layout = block_layout(pos)
    alive = layout.eligible.tolist()
    if not alive:
        raise RuntimeError('Capacity smaller than protected footprint')
    raw = None
    if method == 'policy':
        raw = (policy.raw_block_features(cache, pos, capacity, delta, layout) if hasattr(policy, 'raw_block_features')
               else legacy_features(cache, pos, capacity, delta, layout))
        key_scores = raw[:, 1] * 10
    elif method in ['norm', 'norm_max']:
        key_scores = block_rms(cache.layers[-1].keys, layout)
    else:
        key_scores = None  # recent/random/position rules never inspect K/V to select a block
    resident = len(pos)
    logs, entropies, events, chosen_rows = [], [], [], []
    if synchronize is not None:
        synchronize()
    preparation_ms = (time.perf_counter() - started) * 1000
    while resident > capacity:
        if not alive:
            raise RuntimeError('Capacity smaller than protected footprint')
        if synchronize is not None:
            synchronize()
        decision_start = time.perf_counter()
        features = None
        if method == 'policy':
            features = raw[alive].clone()
            features[:, 3] = resident / 1024
            if not history_features:
                features[:, 5] = 0
            if hasattr(policy, 'normalize_candidates'):
                features = policy.normalize_candidates(features)
            with torch.set_grad_enabled(train):
                logits = policy(features)
                dist = Categorical(logits=logits)
            if train and action_generator is not None:
                a = torch.multinomial(dist.probs.to(action_generator.device), 1, generator=action_generator).squeeze(0).to(logits.device)
            else:
                a = dist.sample() if train else logits.argmax()
            rank = int(a)
            if train:
                logs.append(dist.log_prob(a))
                entropies.append(dist.entropy())
            if isinstance(getattr(policy, 'action_diagnostics', None), list):
                policy.action_diagnostics.append({'candidates': len(alive), 'rank': rank,
                    'relative_position': float(raw[alive[rank], 0]), 'entropy': float(dist.entropy().detach()),
                    'feature_abs_max': float(features.abs().max())})
        elif method == 'random':
            rank = rng.randrange(len(alive))
        elif method == 'norm':
            rank = int(key_scores[alive].argmin())
        elif method == 'norm_max':
            rank = int(key_scores[alive].argmax())
        elif method == 'scores':
            # Fixed keep scores indexed by original 16-token block id (T3 oracle / position-prior baselines):
            # evict the eligible block with the lowest score; ties go to the oldest block. Never reads K/V.
            keep = [float(policy[int(layout.ids[i])]) for i in alive]
            rank = min(range(len(keep)), key=keep.__getitem__)
        elif method == 'oldest':
            rank = len(alive) - 1  # historical ID: newest eligible
        elif method == 'reservoir':
            if not hasattr(rng, 'block_priorities'):
                rng.block_priorities = {}
            ids = [int(layout.ids[i]) for i in alive]
            for block in ids:
                if block not in rng.block_priorities:
                    rng.block_priorities[block] = rng.random()
            rank = max(range(len(ids)), key=lambda i: rng.block_priorities[ids[i]])
        else:
            rank = 0  # recent/sink_recent/position_only, stable original-position order
        row = alive[rank]
        if synchronize is not None:
            synchronize()
        if diagnostics is not None:
            scores = key_scores[alive] if key_scores is not None else None
            n = len(alive)
            event = {'candidate_count': n, 'candidate_rank': rank, 'chosen_block': int(layout.ids[row]),
                'deleted_positions': pos[layout.inverse == row].tolist(),
                'chosen_relative_position': float(layout.mean_positions[row] / max(layout.newest, 1)),
                'key_rms_min': float(scores.min()) if scores is not None else None,
                'key_rms_max': float(scores.max()) if scores is not None else None,
                'key_rms_std': float(scores.std(unbiased=False)) if scores is not None else None,
                'key_rms_chosen': float(key_scores[row]) if scores is not None else None,
                'features_skipped': raw is None and key_scores is None,
                'policy_ms': (time.perf_counter() - decision_start) * 1000 + (preparation_ms if not events else 0),
                'compaction_ms': 0., 'timing_synchronized': synchronize is not None}
            if method == 'policy':
                h = float(dist.entropy().detach())
                ordered = logits.detach().sort(descending=True).values
                event.update(entropy=h, normalized_entropy=h / math.log(n) if n > 1 else None,
                    uniform_kl=max(0., math.log(n) - h),
                    top_two_margin=float(ordered[0] - ordered[1]) if n > 1 else None)
            if capture_candidates:
                event['candidate_blocks'] = [int(layout.ids[i]) for i in alive]
                if scores is not None:
                    event['candidate_k_scores'] = scores.detach().cpu().tolist()
                if features is not None:
                    event['features'] = features.detach().cpu().tolist()
            events.append(event)
        chosen_rows.append(row)
        resident -= int(layout.counts[row])
        alive.pop(rank)
    drop = torch.isin(layout.inverse, torch.tensor(chosen_rows, device=pos.device))
    dropped = pos[drop].tolist()
    keep = (~drop).nonzero().flatten()
    if synchronize is not None:
        synchronize()
    compact_start = time.perf_counter()
    compact(cache, keep)
    pos = pos[keep]
    if synchronize is not None:
        synchronize()
    if events:
        events[-1]['compaction_ms'] = (time.perf_counter() - compact_start) * 1000
        diagnostics.extend(events)
    return pos, logs, entropies, dropped
