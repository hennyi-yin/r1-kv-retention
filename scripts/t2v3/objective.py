"""Detached leave-one-out REINFORCE, with no self-standardization or PPO clipping."""
import math
import torch


def group_advantages(rewards):
    rewards = torch.as_tensor(rewards, dtype=torch.float32).detach()
    if rewards.ndim != 1 or rewards.numel() < 2 or not torch.isfinite(rewards).all():
        raise ValueError('Finite group of at least two returns required')
    return rewards - (rewards.sum() - rewards) / (rewards.numel() - 1)


def group_objective(rewards, log_probabilities, entropies, coefficient):
    """One same-case/schedule group. Each rollout contributes its trajectory sum log pi."""
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError('Invalid entropy coefficient')
    lp, entropy = torch.stack(log_probabilities), torch.stack(entropies)
    if lp.ndim != 1 or entropy.shape != lp.shape or len(rewards) != len(lp):
        raise ValueError('One scalar log probability and entropy per rollout required')
    if not torch.isfinite(lp).all() or not torch.isfinite(entropy).all():
        raise ValueError('Nonfinite rollout score or entropy')
    advantages = group_advantages(rewards).to(lp.device)
    policy_loss = -(advantages * lp).mean()
    entropy_loss = -coefficient * entropy.mean()
    return policy_loss + entropy_loss, advantages, policy_loss, entropy_loss
