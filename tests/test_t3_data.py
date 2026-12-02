"""Tokenizer-level checks of the T3 case builders (no GPU required)."""

import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from t3 import data  # noqa: E402
from t3.common import context_hash, load_tokenizer  # noqa: E402

SYN = "syn-v1-qwen3-nonthinking-codecue"
QA = "qa-v1-qwen3-nonthinking-answercue"


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer()


def test_synthetic_prompt_replay_and_span(tok):
    for split in ("train", "validation", "final"):
        case, label = data.synthetic_case(tok, split, 4, SYN)
        assert len(case["prefix_ids"]) == 1024
        full = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        assert "<think>\n\n</think>" in full
        text = tok.decode(case["prefix_ids"] + case["query_ids"])
        assert tok.encode(text, add_special_tokens=False) == case["prefix_ids"] + case["query_ids"]
        assert text.endswith("<think>\n\n</think>\n\nCode:")
        a, b = label["evidence_token_span"]
        assert tok.decode(case["prefix_ids"][a:b]).strip() == label["gold_aliases"][0]
        data.validate_pair(case, label)
        assert "gold_aliases" not in case


def test_synthetic_strata_balanced_and_deterministic(tok):
    cases, labels = data.synthetic_split(tok, "validation", 12, SYN)
    assert Counter(l["position_stratum"] for l in labels) == {"first": 4, "middle": 4, "last": 4}
    again, labels2 = data.synthetic_split(tok, "validation", 12, SYN)
    assert [c["prefix_ids"] for c in cases] == [c["prefix_ids"] for c in again]
    assert len({l["context_hash"] for l in labels}) == 12
    for l in labels:
        third = {"first": range(0, 16), "middle": range(16, 31), "last": range(31, 47)}[l["position_stratum"]]
        assert l["target_record_index"] in third


def test_prompt_variants_share_prefix(tok):
    a, la = data.synthetic_case(tok, "validation", 0, SYN)
    b, lb = data.synthetic_case(tok, "validation", 0, "syn-v1-qwen3-nonthinking-plain")
    assert a["prefix_ids"] == b["prefix_ids"] and a["query_ids"] != b["query_ids"]


def test_splits_disjoint(tok):
    hashes = {}
    for split in ("train", "validation", "final"):
        hashes[split] = {data.synthetic_case(tok, split, i, SYN)[1]["context_hash"] for i in range(6)}
    assert not (hashes["train"] & hashes["validation"]) and not (hashes["validation"] & hashes["final"])


@pytest.mark.skipif(not (ROOT / "data/raw/squad-dev-v1.1.json").exists(), reason="SQuAD dev file not downloaded")
def test_squad_article_disjoint_and_alias_isolation(tok):
    articles = data.load_squad(ROOT / "data/raw/squad-dev-v1.1.json")
    split = data.article_split(articles)
    assert len(split["validation"]) == len(split["final"]) == 24
    assert not set(split["validation"]) & set(split["final"])
    cases, labels, report = data.squad_split(tok, articles, "validation", 1, QA)
    assert report["cases"] == 24 and not report["shortfalls"]
    by_title = {a["title"]: a for a in articles}
    for case, label in zip(cases, labels):
        data.validate_pair(case, label)
        assert label["article_id"] in split["validation"]
        for title, _ in label["distractor_sources"]:
            assert title in split["validation"] and title != label["article_id"]
        for title, p in label["distractor_sources"]:
            norm = data.normalize_answer(by_title[title]["paragraphs"][p]["context"])
            assert not any(data._contains(norm, data.normalize_answer(a)) for a in label["gold_aliases"])
        a, b = label["evidence_token_span"]
        decoded = tok.decode(case["prefix_ids"][a:b]).strip()
        assert decoded.startswith(label["gold_aliases"][0][:3])
        cb = data.closed_book_case(tok, label, QA)
        assert label["question_text"] in tok.decode(cb["query_ids"])
        assert context_hash(cb["prefix_ids"]) != label["context_hash"]
