"""Guard the reporting boundaries: earliest trained selection, seed units and missing-seed refusal."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
s = importlib.util.spec_from_file_location("t2_training_analysis", ROOT / "tools/t2_training_analysis.py")
A = importlib.util.module_from_spec(s)
s.loader.exec_module(A)


def test_seed_uncertainty_is_sample_sd_not_standard_error():
    # Three policy seeds are the reporting units, irrespective of case/rollout counts.
    result = A.stats([0.2, 0.5, 0.8])
    assert result["n_seeds"] == 3 and result["mean"] == pytest.approx(0.5)
    assert result["seed_sd"] == pytest.approx(0.3)


def test_final_mean_pairs_schedules_within_seed_before_reporting_sd():
    table = {f"synthetic_priority|rl:main:shock|{sc}": {"cases": 96, "per_seed": vals}
             for sc, vals in [("early_drop", {"7917": 1, "15511": 0, "29009": 0.5}),
                              ("late_drop", {"7917": 0, "15511": 1, "29009": 0.5}),
                              ("fixed_448", {"7917": 0, "15511": 0, "29009": 0})]}
    data = A.final_seed_rows({"main_table": table})
    assert [r["early_late_mean"] for r in data] == [0.5] * 3
    assert A.stats(r["early_late_mean"] for r in data)["seed_sd"] == 0
    del table["synthetic_priority|rl:main:shock|early_drop"]["per_seed"]["7917"]
    with pytest.raises(ValueError, match="Missing final training seed"):
        A.final_seed_rows({"main_table": table})


def test_checkpoint_selection_excludes_initial_and_breaks_ties_earliest(tmp_path):
    cfg = {"run_id": "synthetic-fixture", "stage": "main", "regime": "fixed", "task_id": "synthetic_priority",
           "policy_seed": 7917, "updates": 48, "cases_per_update": 8, "group_size": 4,
           "precision": "bf16", "validation_schedules": ["fixed_448", "id_shock"]}
    integrity = {k: True for k in ["pass", "finite_gradients", "checkpoint_logits_identical", "projection_unchanged",
                                  "backend_weights_unchanged", "backend_frozen_no_grads", "real_model"]}
    integrity.update(best_update=8, best_validation=0.75, train_episodes=1536, case_groups=384,
                     optimizer_steps=48, journal_updates_verified=48, training_generated_tokens=0,
                     query_policy_calls=0, query_evictions=0, unique_train_cases=256, controller_delta_l2=1,
                     nominal_token_weighted_capacity=448, realized_token_weighted_occupancy=364)
    learning = [dict(update=i, episodes=i * 32, optimizer_steps_this_update=1, proxy_reward_mean=0.5,
                     group_signal_fraction=1, normalized_entropy=0.8, policy_loss=0.1, entropy_loss=-0.01,
                     grad_norm_preclip=1, grad_norm_postclip=1) for i in range(1, 49)]
    validation = [dict(update=i, score=1 if i == 0 else 0.75) for i in range(0, 49, 8)]
    for name, value in [("config", cfg), ("integrity", integrity),
                        ("manifest", {"config": cfg, "status": "complete", "backend": {"precision": "bf16"}})]:
        (tmp_path / (name + ".json")).write_text(json.dumps(value))
    for name, value in [("learning", learning), ("validation", validation)]:
        (tmp_path / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in value))
    summary, _, _ = A.load_run(tmp_path, cfg)
    assert summary["best_update"] == 8 and summary["validation_gain"] == -0.25
    integrity["best_update"] = 48
    (tmp_path / "integrity.json").write_text(json.dumps(integrity))
    with pytest.raises(ValueError, match="Wrong selected checkpoint"):
        A.load_run(tmp_path, cfg)
