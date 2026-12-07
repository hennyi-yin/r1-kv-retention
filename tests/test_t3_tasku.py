"""v3 Task U hand-off: decisions, question weights, pair checks and the job matrix."""
import copy
import json
import os
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import t3_tasku  # noqa: E402
from t3.schedules import TEST_SCHEDULES  # noqa: E402

DECISIONS = json.loads((ROOT / "artifacts" / "t3_tasku" / "decisions.json").read_text(encoding="utf-8"))
MODEL = os.environ.get("R1_TOKENIZER_DIR") or os.environ.get("R1_MODEL_DIR") or str(ROOT / "models" / "Qwen3-1.7B-70d244c")


@pytest.fixture(scope="module")
def tok():
    if not Path(MODEL).is_dir():
        pytest.skip("pinned Qwen3 tokenizer not available locally")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL, local_files_only=True)


def test_decisions_follow_v3_and_leave_task_p_untouched():
    assert DECISIONS["schedules"] == TEST_SCHEDULES and DECISIONS["precision"] == "bf16"
    assert DECISIONS["prompt_version"] == "qwen3-nonthinking-prefix-v2-code-cue"  # T2's generator, not T3 M2 syn-v1
    assert "oracle" not in DECISIONS["constrained_methods"] and DECISIONS["checkpoint_slots"]["rl"] == {"control": 3}
    assert t3_tasku.ART != ROOT / "artifacts" / "t3_taskp"


def test_question_weights_are_the_generator_distribution():
    w = t3_tasku.question_weights(None)
    assert len(w) == 32 and abs(sum(w) - 1) < 1e-12
    assert w[0] == 1 / 33 and w[11] == 1 / 30 and w[31] == 1 / 33


def test_pairs_replay_through_t2_and_reject_forgeries(tok):
    case, label = t3_tasku.uniform(tok, "validation", 4)
    t3_tasku.check_pair(case, label, tok)
    wrong = next(c for c in ("0000", "1111") if c != label["gold_aliases"][0])
    for edit in (lambda c, l: l.update(gold_aliases=[wrong]),
                 lambda c, l: l.update(evidence_token_span=l["askable_spans"][(l["target_record_index"] + 1) % 32]),
                 lambda c, l: c.update(query_ids=c["query_ids"][:-1]),
                 lambda c, l: c.update(case_id="syn-v1-51004")):
        c, l = copy.deepcopy((case, label))
        edit(c, l)
        with pytest.raises(ValueError):
            t3_tasku.check_pair(c, l, tok)
    with pytest.raises(ValueError, match="closed"):
        t3_tasku.check_pair({**case, "split": "final"}, {**label, "split": "final"}, tok)


def test_published_sets_match_their_manifests():
    from t3.common import read_jsonl
    from t3.data import manifest
    for split, n in [("train", 256), ("validation", 24)]:
        folder = t3_tasku.set_dir(split, DECISIONS["prompt_version"])
        man = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        cases, labels = read_jsonl(folder / "inputs.jsonl.gz"), read_jsonl(folder / "labels.jsonl.gz")
        again = manifest(cases, labels, man["manifest_id"])
        assert man["cases"] == n and again["inputs_hash"] == man["inputs_hash"] and again["labels_hash"] == man["labels_hash"]


def test_job_matrix_layout():
    from t3_taskp import matrix_jobs
    jobs = matrix_jobs(DECISIONS, ["syn-v1-53000", "syn-v1-53001"])
    assert len(jobs) == 2 * (1 + len(TEST_SCHEDULES) * (4 + 3))
    by = Counter(j["method_id"] for j in jobs)
    assert by["rl"] == 2 * 5 * 3 and by["position_prior"] == 2 * 5 and "oracle" not in by
    assert all(j["prompt_version"] == DECISIONS["prompt_version"] for j in jobs)
