"""Review regressions: provenance and Unicode QA; fixtures are NOT LLM runs."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from t2.policy import Retainer
from t2.protocol import digest
from t2v2.contract import matrix, VERSION
from t2v2.tasks import context_hash, QA_SCORER
from t2_t3_export import export


@pytest.fixture
def development_checkpoint(tmp_path):
    config = matrix("pilot")[0]
    backend = {"backend": "fixture_NOT_LLM", "precision": "fp16"}
    path = tmp_path/"best.pt"
    torch.save({"schema_version": VERSION, "config": config, "config_sha256": digest(config),
                "backend": backend, "completed_updates": 2, "policy": Retainer().state_dict(),
                "source": {"fixture": "0"*64}, "case_bank_sha256": "fixture-bank"}, path)
    return path, backend


def natural_record():
    return {"schema_version": VERSION, "task_id": "squad_qa", "split": "validation",
            "case_id": "fixture-qa", "method_id": "sink_recent", "schedule_id": "early_drop",
            "context_hash": "fixture-context", "prompt_version": "qa-fixture-v1",
            "scorer_version": QA_SCORER, "reward": 0., "prediction_raw": "苏州"}


def export_fixture(tmp_path, checkpoint, record, label=None):
    episodes = tmp_path/"episodes.jsonl"
    episodes.write_text(json.dumps(record, ensure_ascii=False)+"\n", encoding="utf-8")
    labels = None
    if label is not None:
        labels = tmp_path/"labels.jsonl"
        labels.write_text(json.dumps(label, ensure_ascii=False)+"\n", encoding="utf-8")
    return export(episodes, checkpoint, tmp_path/"export.jsonl", "fixture", "a"*40, labels)


@pytest.mark.parametrize("version", [None, "unknown-or-different-scorer"])
def test_natural_export_cannot_relabel_unknown_scores(tmp_path, development_checkpoint, version):
    row = natural_record()
    if version is None: row.pop("scorer_version")
    else: row["scorer_version"] = version
    with pytest.raises(ValueError, match="scorer_version"):
        export_fixture(tmp_path, development_checkpoint[0], row)
    assert not (tmp_path/"export.jsonl").exists()


def test_export_rejects_conflicting_prompt_versions(tmp_path, development_checkpoint):
    row = natural_record()
    label = {k: row[k] for k in ["task_id", "split", "case_id", "context_hash"]}
    label["prompt_version"] = "qa-different-v2"
    with pytest.raises(ValueError, match="prompt_version conflict"):
        export_fixture(tmp_path, development_checkpoint[0], row, label)
    assert not (tmp_path/"export.jsonl").exists()


def test_utf8_export_preserves_score_and_versions(tmp_path, development_checkpoint):
    row = natural_record()
    result = export_fixture(tmp_path, development_checkpoint[0], row)
    saved = json.loads((tmp_path/"export.jsonl").read_text(encoding="utf-8"))
    assert saved["prediction_raw"] == "苏州" and saved["reward"] == 0.
    assert saved["scorer_version"] == QA_SCORER and saved["prompt_version"] == row["prompt_version"]
    assert not result["rescored"]


def test_synthetic_export_rejects_wrong_scorer(tmp_path, development_checkpoint):
    row = {**natural_record(), "task_id": "synthetic_code", "prompt_version": matrix("pilot")[0]["prompt_version"]}
    with pytest.raises(ValueError, match="scorer_version"):
        export_fixture(tmp_path, development_checkpoint[0], row)


def test_external_unicode_QA_records_actual_task_provenance(tmp_path, monkeypatch, development_checkpoint):
    import t2v2.backend as backend_module
    import t2v2_run
    model = torch.nn.Linear(1, 1).requires_grad_(False)
    def run(case, schedule, method, policy, **kwargs):
        assert "gold_aliases" not in case
        return {**natural_record(), "case_id": case["case_id"], "method_id": method,
                "schedule_id": schedule, "prediction_raw": "苏州", "context_hash": context_hash(case["prefix_ids"])}, None, None
    backend = SimpleNamespace(model=model, identity=development_checkpoint[1], run=run)
    monkeypatch.setattr(backend_module, "Backend", lambda gate: backend)
    case = {"case_id": "fixture-苏州", "task_id": "squad_qa", "split": "validation",
            "prefix_ids": [3]*1024, "query_ids": [4], "prompt_version": "qa-中文-v1",
            "decode": {"strategy": "greedy", "max_new_tokens": 32, "stop_token_ids": [9]}}
    label = {"case_id": case["case_id"], "task_id": "squad_qa", "split": "validation",
             "gold_aliases": ["苏州"], "context_hash": context_hash(case["prefix_ids"]),
             "evidence_token_span": [10, 11], "prompt_version": case["prompt_version"]}
    inputs, labels = tmp_path/"inputs.jsonl", tmp_path/"labels.jsonl"
    inputs.write_text(json.dumps(case, ensure_ascii=False)+"\n", encoding="utf-8")
    labels.write_text(json.dumps(label, ensure_ascii=False)+"\n", encoding="utf-8")
    t2v2_run.evaluate_cases(development_checkpoint[0], "fixture", inputs, labels, tmp_path/"evaluation", ["rl"], ["early_drop"])
    saved = json.loads((tmp_path/"evaluation/episodes.jsonl").read_text(encoding="utf-8"))
    assert saved["reward"] == 1. and saved["scorer_version"] == QA_SCORER
    assert saved["prompt_version"] == case["prompt_version"]
    label["prompt_version"] = "qa-conflict-v2"
    labels.write_text(json.dumps(label, ensure_ascii=False)+"\n", encoding="utf-8")
    with pytest.raises(ValueError, match="prompt_version conflict"):
        t2v2_run.evaluate_cases(development_checkpoint[0], "fixture", inputs, labels, tmp_path/"conflict", ["rl"], ["early_drop"])
    assert not (tmp_path/"conflict").exists()
