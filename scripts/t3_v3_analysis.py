"""T3 v3 analysis: precision audit, main tables, budget-matched contrasts, Holm family and Task U equivalence.

Input is scored rows (``scripts/t3_run.py score`` output, or the same fields) plus the run configurations they
point to. The rules come from ``artifacts/t3_v3/analysis_spec.json``, which must be frozen before final:

- Every row must come from a run configuration whose ``precision`` is ``bf16``, and every policy checkpoint must
  have been trained in BF16. Anything else rejects the whole batch (no FP16/T4 rows enter the tables).
- Policies are labelled ``<method>:<stage>:<regime>`` (e.g. ``rl:main:shock``, ``untrained:main:shock``).
  Within a case and schedule, the policy seeds are averaged first; per-seed effects are reported separately.
- References (full cache, closed book, privileged oracle) are listed apart and never enter a contrast family.
- Paired 95% bootstrap: synthetic tasks resample cases within position strata, SQuAD resamples article clusters;
  10,000 resamples, RNG seed 20261124 (the same algorithm as ``t3.analysis.paired_bootstrap``). The two-sided
  bootstrap p value is ``2 * min(P(d* <= 0), P(d* >= 0))``.
- The mechanistic family is Holm-corrected at the declared alpha; secondary contrasts are descriptive.
- Task U "similar" is claimed only if the paired 95% interval lies entirely within +-margin.
- Early/late drops are compared budget-matched with each other and with fixed_448; nominal budget and actual
  residency are reported separately.

    python scripts/t3_v3_analysis.py --scored scored.jsonl.gz --run-configs <dir> [--spec ...] --output summary.json

This file sits outside the source sets that T1/T2 hash (scripts/t3/, t3_run.py, t3_taskp.py), so changing the
analysis never invalidates their gates.
"""
import argparse
import json
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t3.analysis import percentile  # noqa: E402
from t3.common import ROOT, dump_json, load_json, obj_hash, read_jsonl  # noqa: E402

SPEC = ROOT / "artifacts" / "t3_v3" / "analysis_spec.json"
POLICY_METHODS = ["rl", "untrained"]
CHECKPOINT_ID = re.compile(r"^v3-(main|ablation|control|pilot)-([a-z_]+)-s(\d+)")


# ---------------------------------------------------------------- loading and audit

def policy_identity(row):
    """(label, seed) for policy rows; (method, None) for everything else."""
    m = row["method_id"]
    if m not in POLICY_METHODS:
        return m, None
    hit = CHECKPOINT_ID.match(row.get("checkpoint_id") or "")
    stage, regime, seed = (hit.group(1), hit.group(2), int(hit.group(3))) if hit else \
        (row.get("training_stage") or "main", row.get("training_setting"), row.get("policy_seed"))
    if regime is None or seed is None:
        raise ValueError(f"Policy row without setting/seed: {row.get('case_id')} {row.get('checkpoint_id')}")
    return f"{m}:{stage}:{regime}", int(seed)


def audit_rows(rows, configs, spec):
    """Reject the batch unless every row is complete, unique, scored and BF16 end to end."""
    problems = defaultdict(int)
    seen = set()
    for r in rows:
        if r.get("status") != "ok" or "exact_match" not in r:
            problems["not_ok_or_unscored"] += 1
            continue
        config = configs.get(r.get("run_config_id"))
        if config is None:
            problems["missing_run_config"] += 1
        elif config.get("precision") != spec["precision"]:
            problems["run_not_bf16"] += 1
        if r["method_id"] in POLICY_METHODS:
            slot = (config or {}).get("checkpoint_slots", {}).get(r.get("checkpoint_slot") or "", {})
            trained = r.get("training_precision") or slot.get("precision")
            if trained != spec["precision"]:
                problems["checkpoint_not_bf16"] += 1
        label, seed = policy_identity(r)
        key = (r["task_id"], r["case_id"], r["prompt_version"], label, seed, r.get("schedule_id"))
        if key in seen:
            problems["duplicate"] += 1
        seen.add(key)
        if r["schedule_id"] is not None and r["schedule_id"] not in spec["schedules"]:
            problems["undeclared_schedule"] += 1
    if problems:
        raise SystemExit(f"Batch rejected: {dict(problems)}")
    return {"rows": len(rows), "precision": spec["precision"], "checks": "complete, unique, scored, BF16 runs and checkpoints"}


# ---------------------------------------------------------------- statistics

def bootstrap(diffs, groups, n_boot, seed, cluster):
    """Same resampling as t3.analysis.paired_bootstrap, plus the bootstrap distribution's two-sided p value."""
    rng = random.Random(seed)
    by = defaultdict(list)
    for d, g in zip(diffs, groups):
        by[g].append(d)
    keys = sorted(by)
    stats = []
    for _ in range(n_boot):
        sample = []
        if cluster:
            for _ in keys:
                sample.extend(by[keys[rng.randrange(len(keys))]])
        else:
            for k in keys:
                items = by[k]
                sample.extend(items[rng.randrange(len(items))] for _ in items)
        stats.append(sum(sample) / len(sample))
    stats.sort()
    below = sum(s <= 0 for s in stats) / n_boot
    above = sum(s >= 0 for s in stats) / n_boot
    return {"estimate": sum(diffs) / len(diffs), "ci95": [percentile(stats, .025), percentile(stats, .975)],
            "p_two_sided": min(1.0, 2 * min(below, above)), "n_cases": len(diffs), "n_groups": len(keys),
            "resamples": n_boot, "resampling": "article clusters" if cluster else "cases within position strata"}


def holm(results, alpha):
    """Holm step-down on the family's p values; adds p_holm and reject to each result (in place)."""
    order = sorted(range(len(results)), key=lambda i: results[i]["p_two_sided"])
    m, running, stop = len(results), 0.0, False
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * results[i]["p_two_sided"]))
        results[i]["p_holm"] = running
        stop = stop or running > alpha
        results[i]["reject_at_alpha"] = not stop
    return results


def equivalence(result, margin):
    lo, hi = result["ci95"]
    if -margin < lo and hi < margin:
        verdict = "equivalent"
    elif lo > 0 or hi < 0:
        verdict = "different"
    else:
        verdict = "inconclusive"
    return {**result, "margin": margin, "verdict": verdict}


# ---------------------------------------------------------------- tables

class Table:
    """Seed-averaged exact match per (task, case, label, schedule), with per-seed values kept."""

    def __init__(self, rows):
        self.cell = defaultdict(dict)  # (task, label, schedule) -> case -> {seed: em}
        self.meta = {}
        for r in rows:
            label, seed = policy_identity(r)
            case = (r["case_id"], r["prompt_version"])
            self.cell[(r["task_id"], label, r["schedule_id"])].setdefault(case, {})[seed] = float(r["exact_match"])
            self.meta[case] = {"stratum": r.get("position_stratum"), "article": r.get("article_id")}

    def values(self, task, label, schedule):
        return {case: statistics.mean(seeds.values()) for case, seeds in self.cell.get((task, label, schedule), {}).items()}

    def labels(self, task):
        return sorted({lab for (t, lab, _) in self.cell if t == task})

    def per_seed(self, task, label, schedule):
        by = defaultdict(list)
        for seeds in self.cell.get((task, label, schedule), {}).values():
            for seed, em in seeds.items():
                by[seed].append(em)
        return {str(s): statistics.mean(v) for s, v in sorted(by.items())}

    def contrast(self, task, a, b, schedules, spec):
        """Per case: mean over ``schedules`` of seed-averaged a minus seed-averaged b, then paired bootstrap."""
        diffs, groups = [], []
        cases = None
        for s in schedules:
            sa, sb = self.values(task, a, s), self.values(task, b, s)
            if set(sa) != set(sb) or not sa:
                raise SystemExit(f"Unpaired or empty contrast {task} {a} vs {b} on {s}")
            cases = set(sa) if cases is None else cases
            if set(sa) != cases:
                raise SystemExit(f"Contrast {a} vs {b} covers different cases across schedules")
        for case in sorted(cases):
            diffs.append(statistics.mean(self.values(task, a, s)[case] - self.values(task, b, s)[case] for s in schedules))
            cluster = task == "squad_qa"
            groups.append(self.meta[case]["article" if cluster else "stratum"])
        if a.split(":")[0] in POLICY_METHODS and b.split(":")[0] in POLICY_METHODS:
            seeds_a = {s for x in schedules for v in self.cell[(task, a, x)].values() for s in v}
            seeds_b = {s for x in schedules for v in self.cell[(task, b, x)].values() for s in v}
            if seeds_a != seeds_b:
                raise SystemExit(f"Policy contrast {a} vs {b} needs the same seeds")
        res = bootstrap(diffs, groups, spec["bootstrap_resamples"], spec["rng_seed"], task == "squad_qa")
        return {"task": task, "a": a, "b": b, "schedules": schedules, **res}


def residency(rows):
    cells = defaultdict(list)
    for r in rows:
        if r["schedule_id"] is None:
            continue
        label, _ = policy_identity(r)
        cells[(r["task_id"], label, r["schedule_id"])].append(r)
    out = {}

    def avg(values):
        values = [x for x in values if x is not None]
        return statistics.mean(values) if values else None

    for (task, label, s), v in sorted(cells.items()):
        occupancy = [r.get("token_weighted_prefix_occupancy") for r in v]
        out[f"{task}|{label}|{s}"] = {
            "nominal_prefix_budget": sorted({r.get("nominal_prefix_budget") for r in v}, key=str),
            "mean_resident_prefix_tokens": avg([o / 1024 if o is not None else None for o in occupancy]),
            "mean_resident_tokens_at_query": avg([r.get("resident_tokens_at_query") for r in v]),
            "mean_resident_kv_bytes_at_query": avg([r.get("resident_kv_bytes_at_query") for r in v])}
    return out


def resolve(name, spec):
    return spec["validation_selected_baseline"] if name == "<validation_selected_baseline>" else name


def analyze(rows, configs, spec):
    audit = audit_rows(rows, configs, spec)
    t = Table(rows)
    refs = set(spec["references"])
    tasks = sorted({r["task_id"] for r in rows})
    main, references = {}, {}
    for task in tasks:
        for label in t.labels(task):
            target = references if label in refs else main
            for s in ([None] if label in ("full_cache", "closed_book") else spec["schedules"]):
                vals = t.values(task, label, s)
                if not vals:
                    continue
                entry = {"em": statistics.mean(vals.values()), "cases": len(vals)}
                if label.split(":")[0] in POLICY_METHODS:
                    seeds = t.per_seed(task, label, s)
                    entry |= {"per_seed": seeds, "seed_sd": statistics.stdev(seeds.values()) if len(seeds) > 1 else None}
                target[f"{task}|{label}|{s}"] = entry
    budget = []
    for task in tasks:
        for label in t.labels(task):
            if label in ("full_cache", "closed_book"):
                continue
            for a, b in spec["budget_matched_pairs"]:
                if t.values(task, label, a) and t.values(task, label, b):
                    budget.append(_schedule_contrast(t, task, label, a, b, spec))
    def run(declared):
        done, absent = [], []
        for c in declared:
            if c["task"] not in tasks:
                continue
            a, b = resolve(c["a"], spec), resolve(c["b"], spec)
            if a is None or b is None:
                absent.append({"name": c["name"], "status": "validation_selected_baseline not declared"})
            elif a not in t.labels(c["task"]) or b not in t.labels(c["task"]):
                absent.append({"name": c["name"], "status": "no rows", "a": a, "b": b})
            else:
                done.append(t.contrast(c["task"], a, b, c["schedules"], spec) | {"name": c["name"]})
        return done, absent

    family, family_absent = run(spec["holm_family"])
    if any("not declared" in c["status"] for c in family_absent):
        family = []  # the family is corrected only as a whole, after the baseline is fixed on validation
    elif family_absent and family:
        raise SystemExit(f"Holm family incomplete: {family_absent}")  # never correct over a partial family
    family = holm(family, spec["alpha"]) if family else []
    secondary, secondary_absent = run(spec.get("secondary", []))
    equiv, equiv_absent = run(spec["task_u_equivalence"])
    equiv = [equivalence(c, spec["task_u_equivalence_margin"]) for c in equiv]
    family_note = None if family else ("not run: " + json.dumps(family_absent))
    return {"schema": "t3-v3-analysis-v1", "spec_hash": obj_hash(spec), "audit": audit,
            "main_table": main, "references_not_ranked": references, "residency": residency(rows),
            "budget_matched": budget, "holm_family": family, "holm_note": family_note,
            "secondary": secondary, "task_u_equivalence": equiv,
            "not_run": secondary_absent + equiv_absent + (family_absent if not family else []),
            "note": ("Seeds are averaged within each case before resampling; intervals are conditional on these seeds. "
                     "Secondary contrasts are descriptive and not multiplicity-corrected.")}


def _schedule_contrast(t, task, label, a, b, spec):
    sa, sb = t.values(task, label, a), t.values(task, label, b)
    cases = sorted(set(sa) & set(sb))
    if set(sa) != set(sb):
        raise SystemExit(f"{task} {label}: {a} and {b} cover different cases")
    diffs = [sa[c] - sb[c] for c in cases]
    cluster = task == "squad_qa"
    groups = [t.meta[c]["article" if cluster else "stratum"] for c in cases]
    return {"task": task, "method": label, "comparison": f"{a} - {b}",
            **bootstrap(diffs, groups, spec["bootstrap_resamples"], spec["rng_seed"], cluster)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scored", nargs="+", required=True)
    ap.add_argument("--run-configs", nargs="+", required=True, help="run_config_*.json files or folders holding them")
    ap.add_argument("--spec", default=str(SPEC))
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    spec = load_json(args.spec)
    rows = [r for p in args.scored for r in read_jsonl(p)]
    configs = {}
    for p in map(Path, args.run_configs):
        for f in (sorted(p.glob("run_config_*.json")) if p.is_dir() else [p]):
            configs[f.name] = load_json(f)
    result = analyze(rows, configs, spec)
    dump_json(args.output, result)
    print(json.dumps({"audit": result["audit"], "holm_note": result["holm_note"],
                      "budget_matched": len(result["budget_matched"]), "holm_family": len(result["holm_family"])}, indent=1))


if __name__ == "__main__":
    main()
