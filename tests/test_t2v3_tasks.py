"""Task P generator: layout, labels, isolation and determinism (needs the pinned Qwen3 tokenizer locally)."""
import os
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from t2v3.tasks import (BLOCK, N_ACTIVE, N_NOISE, N_RECORDS, PREFIX, askable_retained, score,  # noqa: E402
                        synthetic_priority, validate_pair)

MODEL = os.environ.get("R1_TOKENIZER_DIR") or os.environ.get("R1_MODEL_DIR") or str(Path(__file__).resolve().parents[1] / "models" / "Qwen3-1.7B-70d244c")


@pytest.fixture(scope="module")
def tok():
    if not Path(MODEL).is_dir():
        pytest.skip("pinned Qwen3 tokenizer not available locally (set R1_MODEL_DIR)")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL, local_files_only=True)


def test_layout_is_one_line_per_16_token_block(tok):
    case, label = synthetic_priority(tok, "validation", 0)
    assert len(case["prefix_ids"]) == PREFIX and len(label["block_kinds"]) == PREFIX // BLOCK
    assert Counter(label["block_kinds"]) == {"header": 3, "active": N_ACTIVE, "archived": N_RECORDS - N_ACTIVE,
                                             "noise": N_NOISE}
    for b, kind in enumerate(label["block_kinds"]):
        text = tok.decode(case["prefix_ids"][b * BLOCK:(b + 1) * BLOCK])
        if kind in ("active", "archived"):
            assert text.startswith("Record ") and text.endswith("\n") and text.count("\n") == 1
            assert ("(ACTIVE)" in text) == (kind == "active")
        elif kind == "noise":
            assert text.startswith("Log: ")


def test_labels_point_at_active_codes(tok):
    case, label = synthetic_priority(tok, "train", 7)
    validate_pair(case, label)
    s, e = label["evidence_token_span"]
    assert tok.decode(case["prefix_ids"][s:e]) == label["gold_aliases"][0]
    assert label["block_kinds"][s // BLOCK] == "active" and label["evidence_block"] == s // BLOCK
    assert len(label["askable_spans"]) == N_ACTIVE
    for s, e in label["askable_spans"]:
        assert label["block_kinds"][s // BLOCK] == "active" and len(tok.decode(case["prefix_ids"][s:e])) == 4
    # the question names the asked record and only appears after the prefix
    assert "Record" in tok.decode(case["query_ids"]) and "Question" not in tok.decode(case["prefix_ids"])


def test_proxy_reward_counts_fully_kept_active_codes(tok):
    _, label = synthetic_priority(tok, "train", 3)
    assert askable_retained(label, range(PREFIX)) == 1.0
    (s, e), keep = label["askable_spans"][0], set(range(PREFIX))
    keep.discard(e - 1)  # one digit of one ACTIVE code lost
    assert askable_retained(label, keep) == (N_ACTIVE - 1) / N_ACTIVE


def test_deterministic_ids_and_split_isolation(tok):
    a, la = synthetic_priority(tok, "validation", 5)
    b, lb = synthetic_priority(tok, "validation", 5)
    assert a == b and la == lb and a["case_id"] == "synp-v3-52005"
    hashes = {synthetic_priority(tok, split, i)[1]["context_hash"]
              for split in ("train", "validation") for i in range(12)}
    assert len(hashes) == 24
    # Test the closed-final guard without materializing any final examples.
    final, lfinal = {**a, "split": "final"}, {**la, "split": "final"}
    with pytest.raises(ValueError, match="closed"):
        validate_pair(final, lfinal)  # closed to training unless allow_final
    with pytest.raises(ValueError, match="seed and split"):
        validate_pair(final, lfinal, allow_final=True)  # a relabeled validation pair is not a final pair
    validate_pair(a, la, allow_final=True, tok=tok)


def test_strata_cycle_and_alt_wording(tok):
    assert [synthetic_priority(tok, "validation", i)[1]["position_stratum"] for i in range(3)] == ["first", "middle", "last"]
    case, label = synthetic_priority(tok, "validation", 0, markers="alt")
    assert "(LIVE)" in tok.decode(case["prefix_ids"]) and "ACTIVE" not in tok.decode(case["prefix_ids"])
    assert label["prompt_version"].endswith("-alt") and case["case_id"] == "synp-v3-52000"


def test_strict_scorer():
    assert score("4821", ["4821"]) == 1.0 and score(" 4821\n", ["4821"]) == 1.0
    assert score("Code 4821", ["4821"]) == 0.0 and score("482", ["4821"]) == 0.0


def test_uniform_control_proxy_spans_cover_all_32_records(tok):
    from t2v3.task_adapter import uniform,validate_reward_pair,proxy_reward
    case,label=uniform(tok,'validation',3)
    validate_reward_pair(case,label)
    assert len(label['askable_spans'])==32
    assert case['decode']['stop_token_ids']==[151643,151645]
    assert label['evidence_token_span'] in label['askable_spans']
    assert proxy_reward(label,range(1024))==1
    assert all(len(tok.decode(case['prefix_ids'][s:e]))==4 for s,e in label['askable_spans'])


def _broken(pair, edit):
    import copy
    case, label = copy.deepcopy(pair)
    edit(case, label)
    with pytest.raises(ValueError):
        validate_pair(case, label)


def test_validator_rejects_wrong_gold_empty_query_and_non_greedy_decoding(tok):
    pair = synthetic_priority(tok, "train", 11)
    validate_pair(*pair, tok=tok)
    case, label = pair
    other = next(sp for sp in label["askable_spans"] if sp != label["evidence_token_span"])
    wrong_gold = next(c for c in ("0000", "1111") if c != label["gold_aliases"][0])
    _broken(pair, lambda c, l: l.update(gold_aliases=[wrong_gold]))
    _broken(pair, lambda c, l: l.update(gold_aliases=[]))
    _broken(pair, lambda c, l: l.update(evidence_token_span=other))  # gold no longer at the evidence span
    _broken(pair, lambda c, l: l.update(evidence_token_span=other, evidence_block=other[0] // BLOCK,
                                        gold_aliases=[tok.decode(c["prefix_ids"][other[0]:other[1]])]))  # query asks another record
    _broken(pair, lambda c, l: l.update(asked_record="999" if l["asked_record"] != "999" else "998"))
    _broken(pair, lambda c, l: c.update(query_ids=[]))
    _broken(pair, lambda c, l: c["decode"].update(strategy="sample"))
    _broken(pair, lambda c, l: c["decode"].update(max_new_tokens=64))
    _broken(pair, lambda c, l: c["decode"].update(stop_token_ids=[]))
    _broken(pair, lambda c, l: c.update(gold_aliases=l["gold_aliases"]))  # label leaked into runner input
    _broken(pair, lambda c, l: l["askable_spans"].pop())
    _broken(pair, lambda c, l: l.update(block_kinds=l["block_kinds"][::-1]))
    _broken(pair, lambda c, l: c.update(case_id="synp-v3-52000"))  # train seed range, validation id


def test_stratum_weights_are_the_question_distribution(tok):
    for i in range(6):
        _, label = synthetic_priority(tok, "train", i)
        assert abs(sum(label["askable_weights"]) - 1) < 1e-12
        kept = range(*label["evidence_token_span"])
        weight = label["askable_weights"][label["askable_spans"].index(label["evidence_token_span"])]
        assert askable_retained(label, kept, weighted=True) == weight
        assert askable_retained(label, kept) == 1 / N_ACTIVE
