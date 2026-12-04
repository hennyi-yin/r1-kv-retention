"""Keep scores for the two Task P reference baselines run by ``t3.runtime`` (method ids in ``SCORED``).

- ``position_prior``: the best fixed position rule learned from the *train* labels. Each block's score is the
  expected probability that the asked code lies in it (mean of ``askable_weights`` mass per block over the train
  set). It is the same vector for every case and uses no K/V, content or label of the evaluated case, so it
  measures how far position alone (including the stratified question layout) can go. It is not T2's
  ``position_only``, which is an alias of the recency rule.
- ``oracle``: privileged reference. It reads the evaluated case's ``block_kinds`` and keeps ACTIVE blocks first;
  it is excluded from the constrained-baseline ranking and is not a mathematical upper bound on EM.

Ties are broken towards evicting the oldest block (``t2.eviction`` mode ``scores``).
"""
from .common import BLOCK_TOKENS, PREFIX_TOKENS, obj_hash

BLOCKS = PREFIX_TOKENS // BLOCK_TOKENS
PRIOR_VERSION = "t3-taskp-position-prior-v1"


def fit_position_prior(train_labels):
    if not train_labels or any(l["split"] != "train" for l in train_labels):
        raise ValueError("The position prior is fitted on train labels only")
    mass = [0.0] * BLOCKS
    for label in train_labels:
        for (start, _), weight in zip(label["askable_spans"], label["askable_weights"]):
            mass[start // BLOCK_TOKENS] += weight
    scores = [m / len(train_labels) for m in mass]
    return {"version": PRIOR_VERSION, "train_cases": len(train_labels), "scores": scores,
            "scores_hash": obj_hash(scores)}


def oracle_scores(label):
    kinds = label["block_kinds"]
    if len(kinds) != BLOCKS:
        raise ValueError("Oracle needs one block kind per 16-token block")
    return [1.0 if kind == "active" else 0.0 for kind in kinds]


def block_scores(method, label, prior):
    """Scores for one episode; ``prior`` is the fitted position-prior record."""
    if method == "position_prior":
        if prior.get("version") != PRIOR_VERSION or obj_hash(prior["scores"]) != prior["scores_hash"]:
            raise ValueError("Invalid position prior")
        return prior["scores"]
    if method == "oracle":
        return oracle_scores(label)
    return None
