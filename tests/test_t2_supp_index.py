"""Index contract/failure-path fixtures; these are not real training evidence."""
import copy
import json
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import t2_supp_index as I


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    matrix = I.T.verify_matrix()
    reference = I.T.load_json(ROOT / matrix["parent_training_freeze"])["pilot_index"]["checkpoints"][0]["backend"]
    gate = ROOT / "artifacts/t1_delivery_20261209/evidence/gate.json"
    freeze = tmp_path / "freeze.json"
    freeze.write_text("unit-test-only-not-a-training-freeze")
    checked, changes = [], {}
    monkeypatch.setattr(I.T, "verify_matrix", lambda: copy.deepcopy(matrix))
    monkeypatch.setattr(I.T, "checked_job", lambda *args: checked.append(str(args[2])))
    jobs = [j for j in matrix["jobs"] if j["origin"] == "new_training"]
    for j in jobs:
        folder = tmp_path / "runs" / j["run_id"]
        folder.mkdir(parents=True)
        for name in ("initial", "best", "final"):
            (folder / (name + ".pt")).write_bytes((j["run_id"] + name).encode())
    def verifier(folder, config, require_current=False):
        assert require_current
        assert config == next(j["config"] for j in jobs if j["run_id"] == folder.name)
        v = {"manifest": {"status": "complete", "backend": copy.deepcopy(reference),
                          "source": matrix["sources"], "data_artifacts": jobs[0]["data_artifacts"],
                          "case_bank_sha256": "fixture-bank"},
             "integrity": {"pass": True, "real_model": True},
             "initial": {"policy": {"weight": torch.tensor([float(config["policy_seed"])])}},
             "best": {"projection_sha256": "fixture-projection", "completed_updates": 8}}
        if "error" in changes:
            raise ValueError(changes["error"])
        if "backend" in changes:
            v["manifest"]["backend"].update(changes["backend"])
        if config["stage"] == "ablation":
            if changes.get("unpaired"):
                v["initial"]["policy"]["weight"] += 100
            if changes.get("different_bank"):
                v["manifest"]["case_bank_sha256"] = "another-bank"
        return v
    monkeypatch.setattr(I, "verify_run", verifier)
    return tmp_path / "runs", freeze, gate, checked, changes


def evaluate(cohort):
    runs, freeze, gate, _, _ = cohort
    return I.audit(runs, freeze=freeze, gate=gate)


def test_full_new_cartesian_matrix_and_original_t3_format(cohort, tmp_path):
    indexes, receipt = evaluate(cohort)
    assert receipt["pass"] and receipt["expected_runs"] == 20
    assert len(cohort[3]) == 20
    assert indexes["main"]["expected"] == 15 and indexes["ablation"]["expected"] == 5
    for stage, index in indexes.items():
        assert index["pass"] and index["complete_real_runs"] == index["expected"]
        assert index["schema_version"] == I.VERSION and index["trainer_version"] == I.TRAINER_VERSION
        assert all(r["status"] == "complete" and r["selection_update"] == 8 and
                   r["selection_metric"] == "strict_generated_code_EM" and
                   I.file_hash(r["checkpoint_path"]) == r["checkpoint_sha256"] for r in index["checkpoints"])
        assert {r["policy_seed"] for r in index["checkpoints"]} == set(I.T.NEW_SEEDS)
        assert all(Path(r["checkpoint_path"]).is_absolute() for r in index["checkpoints"])
    out = tmp_path / "indexes"
    I.write_indexes(out, indexes, receipt)
    assert json.loads((out / "audit.json").read_text())["pass"]
    with pytest.raises(FileExistsError):
        I.write_indexes(out, indexes, receipt)


def test_requires_bound_new_scope_before_checkpoint_reading(cohort, monkeypatch):
    with pytest.raises(ValueError, match="freeze and gate"):
        I.audit(cohort[0])
    def stale(*args):
        raise ValueError("Stale supplementary freeze")
    monkeypatch.setattr(I.T, "checked_job", stale)
    with pytest.raises(ValueError, match="Stale"):
        evaluate(cohort)


def test_missing_run_fails_both_stage_indexes(cohort):
    folder = next(cohort[0].glob("v3-ablation-*"))
    for p in folder.iterdir(): p.unlink()
    folder.rmdir()
    indexes, receipt = evaluate(cohort)
    assert not receipt["pass"]
    assert indexes["main"]["complete_real_runs"] == 15
    assert indexes["ablation"]["complete_real_runs"] == 4
    assert not any(i["pass"] for i in indexes.values())


@pytest.mark.parametrize("change", [
    {"mock_NOT_LLM": True}, {"backend": "cpu"}, {"precision": "fp16"},
    {"gpu": "different GPU"}, {"torch": "different version"},
    {"verified_model_assets": {}}, {"gate_sha256": "other-gate"}])
def test_nonmatching_real_backend_never_becomes_a_passing_index(cohort, change):
    cohort[4]["backend"] = change
    indexes, receipt = evaluate(cohort)
    assert not receipt["pass"] and all(not i["pass"] for i in indexes.values())
    assert all(r["status"] == "incomplete_or_invalid" for i in indexes.values() for r in i["checkpoints"])


@pytest.mark.parametrize("change", ["unpaired", "different_bank"])
def test_cross_stage_cohort_failure_propagates_to_both_indexes(cohort, change):
    cohort[4][change] = True
    indexes, receipt = evaluate(cohort)
    assert not receipt["pass"] and receipt["issues"]
    assert all(i["complete_real_runs"] == i["expected"] and not i["pass"] for i in indexes.values())


def test_strict_journal_verification_errors_are_retained(cohort):
    cohort[4]["error"] = "Best checkpoint is not the earliest validation maximum"
    indexes, receipt = evaluate(cohort)
    assert not receipt["pass"]
    assert all(cohort[4]["error"] in r["issues"][0] for i in indexes.values() for r in i["checkpoints"])
