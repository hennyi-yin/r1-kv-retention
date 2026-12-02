import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from t2.protocol import (FEATURES, chunk_plan, digest, matrix, schedule_stats,
                         task_spec, training_schedules, validate_config)
from t2.policy import Retainer
from t2.eviction import evict
from t2.backends import TensorDiagnostic
from t2.trainer import train, load_checkpoint


@pytest.mark.parametrize("length", [17, 127, 128, 639, 695, 704, 769, 1024])
@pytest.mark.parametrize("severity", ["train", "ood"])
def test_token_weighted_pair_including_partial_chunks(length, severity):
    early, late = [chunk_plan(length, timing + "_" + severity) for timing in ["early", "late"]]
    assert schedule_stats(early) == schedule_stats(late)
    assert [(r["start"], r["end"]) for r in early] == [(r["start"], r["end"]) for r in late]
    assert sum(r["end"] - r["start"] for r in early) == length
    assert max(r["end"] - r["start"] for r in early) <= 64
    low = min(r["capacity"] for r in early)
    assert sum(r["end"] - r["start"] for r in early if r["capacity"] == low) == length // 2


def test_nine_jobs_and_independent_seed_namespaces():
    jobs = matrix("main")
    assert len({j["run_id"] for j in jobs}) == 9
    assert len({j["policy_seed"] for j in jobs}) == 3
    assert all(validate_config(j) is j for j in jobs)
    comparable = [{k: v for k, v in j.items() if k not in ["run_id", "regime", "policy_seed", "action_seed"]} for j in jobs]
    assert all(c == comparable[0] for c in comparable)
    choices = training_schedules("episode_random", 96, 93001)
    assert choices.count("fixed_256") == choices.count("fixed_512") == 48
    assert choices == training_schedules("episode_random", 96, 93001)
    splits = [{task_spec(s, i)["task_seed"] for i in range(1024)} for s in ["train", "validation", "test"]]
    assert not splits[0] & splits[1] and not splits[1] & splits[2]
    assert {task_spec("validation", i)["target_index"] for i in range(32)} == set(range(32))
    assert not any(k in FEATURES for k in ["gold", "target_index", "future_query", "future_capacity"])
    assert all(validate_config(job)["precision"] == "fp16" for job in matrix("main", "fp16"))


def test_nonfinite_optimizer_configuration_is_rejected():
    config = {**matrix("m2")[0], "learning_rate": float("nan")}
    with pytest.raises(ValueError, match="Nonfinite"):
        validate_config(config)


def test_physical_compaction_protection_and_no_recovery():
    import random
    keys = torch.arange(256).float().reshape(1, 1, 256, 1)
    cache = SimpleNamespace(layers=[SimpleNamespace(keys=keys.clone(), values=keys.clone())])
    pos, _, _, dropped = evict(cache, torch.arange(256), 128, "recent", None, False, random.Random(1), -128)
    assert len(pos) <= 128
    assert set(range(8)).issubset(pos.tolist())
    assert set(range(208, 256)).issubset(pos.tolist())
    assert cache.layers[0].keys.untyped_storage().nbytes() < keys.untyped_storage().nbytes()
    assert cache.layers[0].keys.flatten().tolist() == pos.float().tolist()
    recovered, _, _, _ = evict(cache, pos, 512, "recent", None, False, random.Random(1), 384)
    assert torch.equal(recovered, pos)
    assert not set(dropped).intersection(recovered.tolist())


def test_action_rng_isolated_and_target_not_in_features():
    torch.manual_seed(7)
    policy = Retainer()
    backend = TensorDiagnostic()
    task = task_spec("train", 0)
    gen = torch.Generator().manual_seed(11)
    reward1, record1, logp1, _ = backend.run(task, "shock_train", policy, True, gen, True)
    torch.rand(500)  # Global draws must not perturb action sampling or task tensors.
    task2 = {**task, "target_index": 31}
    gen = torch.Generator().manual_seed(11)
    reward2, record2, logp2, _ = backend.run(task2, "shock_train", policy, True, gen, True)
    assert torch.equal(logp1, logp2)  # Changing a hidden target cannot affect the trajectory.
    assert record1["trace"] == record2["trace"]
    assert logp1.requires_grad
    assert all(not p.requires_grad for p in backend.model.parameters())


def test_checkpoint_and_backend_identity_are_enforced(tmp_path):
    torch.set_num_threads(1)
    config = {**matrix("m2")[0], "episodes": 8, "validation_cases": 2,
              "validation_every_updates": 1}
    output = tmp_path / "run"
    integrity = train(config, TensorDiagnostic(), output)
    assert integrity["pass"] and integrity["finite_gradients"]
    assert sum(json.loads(line)["decision_count"] for line in (output / "episodes.jsonl").read_text().splitlines()) > 0
    with pytest.raises(ValueError, match="diagnostic"):
        load_checkpoint(output / "best.pt", expected_backend="qwen_cuda")
    policy, data = load_checkpoint(output / "best.pt", expected_backend="tensor_diagnostic_NOT_LLM")
    data["config"]["learning_rate"] = 123
    torch.save(data, tmp_path / "tampered.pt")
    with pytest.raises(ValueError, match="hash"):
        load_checkpoint(tmp_path / "tampered.pt")
    with pytest.raises(FileExistsError):
        train(config, TensorDiagnostic(), output)


def test_permutation_equivariance():
    torch.manual_seed(42)
    policy = Retainer()
    x = torch.randn(8, 9)
    permutation = torch.tensor([7, 2, 3, 4, 0, 1, 6, 5])
    assert torch.allclose(policy(x[permutation]), policy(x)[permutation], atol=1e-7)


def test_history_ablation_only_zeros_change_feature():
    import random
    torch.manual_seed(17)
    policy = Retainer()
    def rollout(delta, enabled):
        cache = SimpleNamespace(layers=[SimpleNamespace(
            keys=torch.ones(1, 1, 256, 2), values=torch.ones(1, 1, 256, 2))])
        return evict(cache, torch.arange(256), 128, "policy", policy, True,
                     random.Random(1), delta, torch.Generator().manual_seed(7), enabled)
    first, lp1, _, _ = rollout(-128, False)
    second, lp2, _, _ = rollout(256, False)
    assert torch.equal(first, second) and torch.equal(torch.stack(lp1), torch.stack(lp2))
    _, lp3, _, _ = rollout(-128, True)
    assert not torch.equal(torch.stack(lp1), torch.stack(lp3))


def test_audit_cannot_mark_missing_real_runs_complete(tmp_path):
    from t2.audit import audit_matrix
    configs = tmp_path / "configs"; configs.mkdir()
    for job in matrix("main"):
        (configs / (job["run_id"] + ".json")).write_text(json.dumps(job))
    result = audit_matrix(configs, tmp_path / "missing")
    assert result["complete_real_runs"] == 0 and not result["pass"]
    assert len(result["runs"]) == 9


def test_reinforce_has_correct_gradient_direction():
    # Exact expectation of the same score-function estimator used in training.
    logits = torch.tensor([0.2, -0.3], requires_grad=True)
    probs = logits.softmax(0)
    reward = torch.tensor([1., 0.])
    loss = -(probs.detach() * (reward - 0.5) * probs.log()).sum()
    loss.backward()
    assert logits.grad[0] < 0 < logits.grad[1]
    expected = -(reward * logits.softmax(0)).sum()
    expected_grad = torch.autograd.grad(expected, logits)[0]
    assert torch.allclose(logits.grad, expected_grad, atol=1e-7)
