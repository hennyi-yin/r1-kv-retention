"""Prefix capacity schedules (protocol: "Proposed test schedule matrix").

A schedule assigns one capacity to each 64-token prefix chunk of a 1,024-token
prefix. Early and late drops hold 256 tokens for four consecutive chunks
(zero-based chunks 6-9 and 10-13) and 512 elsewhere; both have the same nominal
budget as ``fixed_448``.
"""

from .common import CHUNK_TOKENS, PREFIX_TOKENS

TEST_SCHEDULES = ["fixed_256", "fixed_448", "fixed_512", "early_drop", "late_drop"]
DROP_START = {"early_drop": 6, "late_drop": 10}
DROP_CHUNKS = 4
LOW, HIGH = 256, 512


def capacities(schedule_id, prefix_tokens=PREFIX_TOKENS, chunk_tokens=CHUNK_TOKENS):
    if prefix_tokens != PREFIX_TOKENS or chunk_tokens != CHUNK_TOKENS:
        raise ValueError("T3 schedules are declared for a 1,024-token prefix in 64-token chunks")
    chunks = prefix_tokens // chunk_tokens
    if schedule_id.startswith("fixed_"):
        cap = int(schedule_id.removeprefix("fixed_"))
        if cap not in (256, 448, 512):
            raise ValueError(f"Undeclared fixed capacity {cap}")
        return [cap] * chunks
    if schedule_id in DROP_START:
        start = DROP_START[schedule_id]
        return [LOW if start <= i < start + DROP_CHUNKS else HIGH for i in range(chunks)]
    raise ValueError(f"Unknown schedule {schedule_id}")


def nominal_budget(schedule_id):
    return sum(CHUNK_TOKENS * c for c in capacities(schedule_id))


def check_matched_pair():
    """The timing pair must match fixed_448 on nominal budget and min/max capacity."""
    early, late = capacities("early_drop"), capacities("late_drop")
    report = {
        "nominal_budget": {s: nominal_budget(s) for s in TEST_SCHEDULES},
        "low_chunks": {"early_drop": [i for i, c in enumerate(early) if c == LOW],
                       "late_drop": [i for i, c in enumerate(late) if c == LOW]},
    }
    report["pass"] = (report["nominal_budget"]["early_drop"] == report["nominal_budget"]["late_drop"]
                      == report["nominal_budget"]["fixed_448"] == 458752
                      and sorted(early) == sorted(late)
                      and len(report["low_chunks"]["early_drop"]) == len(report["low_chunks"]["late_drop"]) == DROP_CHUNKS)
    return report
