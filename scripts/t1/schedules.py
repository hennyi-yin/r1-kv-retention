"""Capacity schedules with common boundaries and audited nominal budgets."""
import hashlib
import json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_plan(rows, length, max_chunk=64):
    if type(length) is not int or length < 128 or not rows:
        raise ValueError("Prefix must contain at least 128 tokens")
    cursor = 0
    clean = []
    for row in rows:
        if set(row) != {"start", "end", "capacity"} or any(type(row[k]) is not int for k in row):
            raise ValueError("Plan rows require integer start/end/capacity")
        if row["start"] != cursor or not cursor < row["end"] <= length or row["end"]-cursor > max_chunk:
            raise ValueError("Plan must cover prefix contiguously in chunks <=64")
        if row["capacity"] < 96:
            raise ValueError("Capacity cannot accommodate protected blocks")
        clean.append(dict(row))
        cursor = row["end"]
    if cursor != length:
        raise ValueError("Plan does not cover full prefix")
    return clean


def make_plan(length, specification, shared_boundaries=()):
    """Events take effect before processing the token at their start offset."""
    if set(specification) != {"id", "initial_capacity", "events"}:
        raise ValueError("Schedule spec requires id, initial_capacity, events")
    if not isinstance(specification["id"], str) or not specification["id"]:
        raise ValueError("Schedule ID required")
    capacity = specification["initial_capacity"]
    if type(capacity) is not int or capacity < 96:
        raise ValueError("Invalid initial capacity")
    events = specification["events"]
    offsets = [e.get("at_token") for e in events]
    if any(type(o) is not int or not 0 <= o < length for o in offsets) or offsets != sorted(set(offsets)):
        raise ValueError("Schedule event offsets must be unique and ordered")
    for event in events:
        if set(event) != {"at_token", "capacity"} or type(event["capacity"]) is not int or event["capacity"] < 96:
            raise ValueError("Invalid event capacity")
    changes = {e["at_token"]: e["capacity"] for e in events}
    bounds = sorted({0, length, *range(64, length, 64), *offsets, *shared_boundaries})
    if any(type(b) is not int or not 0 <= b <= length for b in bounds):
        raise ValueError("Invalid shared boundary")
    result = []
    for start, end in zip(bounds, bounds[1:]):
        capacity = changes.get(start, capacity)
        result.append({"start": start, "end": end, "capacity": capacity})
    return validate_plan(result, length)


def standard_specs(length):
    if length < 128:
        raise ValueError("Prefix too short")
    width = length//4
    specs = {f"fixed_{cap}": {"id": f"fixed_{cap}", "initial_capacity": cap, "events": []}
             for cap in [256, 384, 448, 512]}
    for name, start in [("early_drop", 3*length//8), ("id_shock", length//2), ("late_drop", 5*length//8)]:
        specs[name] = {"id": name, "initial_capacity": 512,
                       "events": [{"at_token": start, "capacity": 256},
                                  {"at_token": start+width, "capacity": 512}]}
    specs["repeated_drop"] = {"id": "repeated_drop", "initial_capacity": 512,
        "events": [{"at_token": length//4, "capacity": 256},
                   {"at_token": 3*length//8, "capacity": 512},
                   {"at_token": 3*length//4, "capacity": 256},
                   {"at_token": 7*length//8, "capacity": 512}]}
    return specs


def standard_plans(length):
    specs = standard_specs(length)
    # Match T3/T2v2 chunk boundaries exactly, including nonaligned endpoints.
    shared = [e["at_token"] for key in ["early_drop", "id_shock", "late_drop"] for e in specs[key]["events"]]
    result = {key: make_plan(length, spec, shared) for key, spec in specs.items() if key != "repeated_drop"}
    result["repeated_drop"] = make_plan(length, specs["repeated_drop"])
    return result


def budget_stats(rows):
    return {"tokens": rows[-1]["end"], "weighted_budget": sum((r["end"]-r["start"])*r["capacity"] for r in rows),
            "minimum": min(r["capacity"] for r in rows), "maximum": max(r["capacity"] for r in rows)}


def check_pair(early, late):
    if [(r["start"], r["end"]) for r in early] != [(r["start"], r["end"]) for r in late]:
        raise ValueError("Paired schedules have different append boundaries")
    if budget_stats(early) != budget_stats(late):
        raise ValueError("Unmatched token-weighted budgets or extrema")
    low = budget_stats(early)["minimum"]
    if sum(r["end"]-r["start"] for r in early if r["capacity"] == low) != sum(r["end"]-r["start"] for r in late if r["capacity"] == low):
        raise ValueError("Unmatched low-capacity duration")
    return {"pass": True, **budget_stats(early), "early_sha256": digest(early), "late_sha256": digest(late)}
