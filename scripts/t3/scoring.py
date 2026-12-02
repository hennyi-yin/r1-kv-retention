"""T3 scoring rules (protocol section "Scoring and decoding").

Only the generated continuation is scored. Any prompt-side cue such as ``Code:``
belongs to the query, not to the prediction.
"""

import re
import string
from collections import Counter

from .common import QA_SCORER, SYN_SCORER

_CODE = re.compile(r"[0-9]{4}")
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)


def strict_code(prediction, gold_aliases):
    """Trim surrounding whitespace; exactly four ASCII digits equal to the gold code."""
    text = prediction.strip()
    return int(_CODE.fullmatch(text) is not None and text in gold_aliases)


def pilot_code(prediction, gold_aliases):
    """Historical pilot rule, kept only for the M2 comparison: first standalone 4-digit number."""
    found = re.findall(r"\b\d{4}\b", prediction)
    return int(bool(found) and found[0] in gold_aliases)


def code_format_ok(prediction):
    return _CODE.fullmatch(prediction.strip()) is not None


def normalize_answer(text):
    """Lowercase, strip ASCII punctuation, drop English articles, collapse whitespace."""
    text = text.lower().translate(_PUNCT)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def qa_exact(prediction, gold_aliases):
    pred = normalize_answer(prediction)
    return int(bool(pred) and any(pred == normalize_answer(a) for a in gold_aliases if normalize_answer(a)))


def qa_f1(prediction, gold_aliases):
    pred = normalize_answer(prediction).split()
    best = 0.0
    for alias in gold_aliases:
        gold = normalize_answer(alias).split()
        if not pred or not gold:
            continue
        common = sum((Counter(pred) & Counter(gold)).values())
        if common:
            precision, recall = common / len(pred), common / len(gold)
            best = max(best, 2 * precision * recall / (precision + recall))
    return best


def score(task_id, prediction, gold_aliases):
    """Primary binary score plus secondary diagnostics for one prediction."""
    if not gold_aliases or not all(isinstance(a, str) and a for a in gold_aliases):
        raise ValueError("Nonempty string gold aliases required")
    if task_id in ["synthetic_code", "synthetic_priority"]:
        return {"scorer_version": SYN_SCORER, "exact_match": strict_code(prediction, gold_aliases),
                "pilot_rule_match": pilot_code(prediction, gold_aliases),
                "format_ok": code_format_ok(prediction)}
    if task_id == "squad_qa":
        return {"scorer_version": QA_SCORER, "exact_match": qa_exact(prediction, gold_aliases),
                "token_f1": qa_f1(prediction, gold_aliases),
                "format_ok": bool(normalize_answer(prediction))}
    raise ValueError(f"Unknown task {task_id}")
