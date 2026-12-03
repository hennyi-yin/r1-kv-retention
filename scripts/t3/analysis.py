"""Audits, tables, paired bootstrap and diagnostics for T3 evaluation outputs."""

import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from .common import CHUNK_TOKENS, PREFIX_TOKENS, RECENT_WINDOW, SINK_TOKENS, context_hash, dump_json, read_jsonl
from .runtime import CONSTRAINED, REFERENCE, case_random_seed
from .schedules import capacities, nominal_budget

# ---------------------------------------------------------------- audit


def audit(rows, expect_methods, expect_schedules, inputs=None, jobs=None, slots=None):
    """Completeness and invariant audit.

    With ``jobs`` (an exported job matrix) and ``slots`` (RL slot -> checkpoint-index entry), the expected keys
    are exactly the matrix jobs, so a checkpoint that never ran is reported missing, and every RL row must carry
    its index entry's training setting, policy seed and checkpoint hash. Without them, RL checkpoints are taken
    from the rows themselves (validation use only).
    """
    ok = [r for r in rows if r["status"] == "ok"]
    errors = [r for r in rows if r["status"] != "ok"]
    expected, observed, missing, unexpected, duplicates = completeness(rows, expect_methods, expect_schedules,
                                                                       inputs, jobs, slots)
    failures = Counter()
    input_hash = {(c["case_id"], c["prompt_version"]): context_hash(c["prefix_ids"]) for c in inputs} if inputs else {}
    prefix_len = {(c["case_id"], c["prompt_version"]): len(c["prefix_ids"]) for c in inputs} if inputs else {}
    seeds = defaultdict(set)
    return _audit_rows(rows, ok, errors, expected, missing, unexpected, duplicates, failures, input_hash, prefix_len,
                       seeds, expect_schedules, slots)


def completeness(rows, expect_methods, expect_schedules, inputs=None, jobs=None, slots=None):
    """Expected vs observed result keys: (expected, observed, missing, unexpected, duplicates)."""
    ok = [r for r in rows if r["status"] == "ok"]
    keyf = lambda r: (r["case_id"], r["prompt_version"], r["method_id"], r.get("schedule_id"), r.get("checkpoint_id"))
    counts = Counter(keyf(r) for r in ok)
    duplicates = [list(k) for k, v in counts.items() if v > 1]
    cases = sorted({(r["case_id"], r["prompt_version"]) for r in rows})
    if inputs is not None:
        cases = sorted({(c["case_id"], c["prompt_version"]) for c in inputs})
    checkpoints = sorted({r.get("checkpoint_id") for r in ok if r["method_id"] == "rl"}) or [None]
    expected = set()
    for cid, pv in cases:
        for m in expect_methods:
            if (m == "closed_book") != ("closedbook" in pv):
                continue  # closed book runs only on its own no-context prompt, everything else only with context
            if m in CONSTRAINED:
                for s in expect_schedules:
                    for ck in (checkpoints if m == "rl" else [None]):
                        expected.add((cid, pv, m, s, ck))
            else:
                expected.add((cid, pv, m, None, None))
    if jobs is not None:
        if any(j["method_id"] == "rl" for j in jobs) and not slots:
            raise ValueError("A matrix with RL jobs needs the checkpoint slots")
        expected = {(j["case_id"], j["prompt_version"], j["method_id"], j["schedule_id"],
                     slots[j["checkpoint"]]["checkpoint_id"] if j["method_id"] == "rl" else None) for j in jobs}
    observed = set(counts)
    missing = sorted(map(list, expected - observed), key=str)
    unexpected = sorted(map(list, observed - expected), key=str)
    return expected, observed, missing, unexpected, duplicates


def _audit_rows(rows, ok, errors, expected, missing, unexpected, duplicates, failures, input_hash, prefix_len,
                seeds, expect_schedules, slots):
    by_checkpoint = {c["checkpoint_id"]: c for c in (slots or {}).values()}
    protected = set(range(SINK_TOKENS)) | set(range(PREFIX_TOKENS - RECENT_WINDOW, PREFIX_TOKENS))
    query_occupancy = defaultdict(list)
    for r in ok:
        trace = r["prefix_trace"]
        if r["method_id"] == "closed_book":
            # closed book streams only the short no-context prefix, in the same 64-token chunks
            plen = prefix_len.get((r["case_id"], r["prompt_version"]), sum(t["chunk_tokens"] for t in trace))
            if sum(t["chunk_tokens"] for t in trace) != plen or any(t["chunk_tokens"] > CHUNK_TOKENS for t in trace):
                failures["prefix_chunking"] += 1
            if r["resident_tokens_at_query"] != plen:
                failures["closed_book_eviction"] += 1
        elif len(trace) != PREFIX_TOKENS // CHUNK_TOKENS or sum(t["chunk_tokens"] for t in trace) != PREFIX_TOKENS:
            failures["prefix_chunking"] += 1
        if r["policy_calls_after_prefix"] or r["evictions_after_prefix"]:
            failures["post_prefix_policy_or_eviction"] += 1
        if r["resident_tokens_at_query"] != trace[-1]["resident_tokens_after_append"]:
            failures["query_occupancy_mismatch"] += 1
        if r["generated_tokens"] > (12 if r["task_id"] in ["synthetic_code", "synthetic_priority"] else 32):
            failures["decode_limit"] += 1
        if r["generated_tokens_written_to_kv"] > r["generated_tokens"]:
            failures["written_tokens"] += 1
        if input_hash and input_hash.get((r["case_id"], r["prompt_version"])) != r["context_hash"]:
            failures["context_hash"] += 1
        if r["peak_resident_tokens"] < r["resident_tokens_at_query"]:
            failures["peak_below_query"] += 1
        if r["method_id"] in CONSTRAINED:
            caps = capacities(r["schedule_id"])
            if [t["capacity"] for t in trace] != caps:
                failures["schedule_trace"] += 1
            if r["nominal_prefix_budget"] != nominal_budget(r["schedule_id"]):
                failures["nominal_budget"] += 1
            if any(t["resident_tokens_after_append"] > t["capacity"] or t["resident_tokens_before_append"] > t["capacity"]
                   for t in trace):
                failures["capacity_violation"] += 1
            if not protected.issubset(r["prefix_kept_positions"]):
                failures["protected_tokens_evicted"] += 1
            if r["method_id"] == "rl" and slots is not None:
                entry = by_checkpoint.get(r.get("checkpoint_id"))
                if entry is None or any(r.get(k) != entry[k] for k in ("training_setting", "policy_seed", "checkpoint_sha256")):
                    failures["rl_checkpoint_provenance"] += 1
            if r["method_id"] == "random":
                seeds[r["case_id"]].add(r["random_case_seed"])
                if r["random_case_seed"] != case_random_seed(r["case_id"]):
                    failures["random_seed_convention"] += 1
            query_occupancy[(r["method_id"], r["schedule_id"])].append(r["resident_tokens_at_query"])
            if r["method_id"] != "rl" and r["policy_calls"]:
                failures["baseline_policy_calls"] += 1
        else:
            if r["resident_tokens_at_query"] != PREFIX_TOKENS and r["method_id"] == "full_cache":
                failures["full_cache_eviction"] += 1
            if r["eviction_events"]:
                failures["reference_eviction"] += 1
    if any(len(v) != 1 for v in seeds.values()):
        failures["random_seed_not_shared_across_schedules"] += 1
    budgets = {s: nominal_budget(s) for s in expect_schedules}
    report = {"rows": len(rows), "ok": len(ok), "errors": len(errors), "expected": len(expected),
              "missing": len(missing), "unexpected": len(unexpected), "duplicates": len(duplicates),
              "failures": dict(failures), "nominal_budgets": budgets,
              "matched_timing_budget": budgets.get("early_drop") == budgets.get("late_drop") == budgets.get("fixed_448", budgets.get("early_drop")),
              "resident_tokens_at_query": {f"{m}/{s}": {"min": min(v), "max": max(v), "mean": statistics.mean(v)}
                                           for (m, s), v in sorted(query_occupancy.items())},
              "missing_keys": missing[:50], "unexpected_keys": unexpected[:50], "duplicate_keys": duplicates[:50],
              "error_rows": [{k: r.get(k) for k in ("case_id", "method_id", "schedule_id", "error")} for r in errors[:50]]}
    report["pass"] = not (missing or unexpected or duplicates or failures) and report["matched_timing_budget"]
    return report


# ---------------------------------------------------------------- statistics


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def percentile(sorted_xs, q):
    if not sorted_xs:
        return None
    k = (len(sorted_xs) - 1) * q
    f = int(k)
    c = min(f + 1, len(sorted_xs) - 1)
    return sorted_xs[f] + (sorted_xs[c] - sorted_xs[f]) * (k - f)


def paired_bootstrap(diffs, groups, n_boot, seed, cluster=False):
    """Percentile 95% CI of the mean paired difference.

    ``groups`` maps each item to a stratum (synthetic position) or cluster
    (natural-text article). Strata: resample cases within each stratum. Clusters:
    resample clusters with replacement, carrying all of their paired cases.
    """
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
        stats.append(mean(sample))
    stats.sort()
    return {"estimate": mean(diffs), "ci95": [percentile(stats, .025), percentile(stats, .975)],
            "n_cases": len(diffs), "n_groups": len(keys), "resamples": n_boot,
            "resampling": "article clusters" if cluster else "cases within position strata"}


# ---------------------------------------------------------------- analysis


def is_constrained(m):
    return m in CONSTRAINED or m.startswith("rl:")


def rl_label(r):
    return f"rl:{r['training_setting']}"


def seed_average(rl_rows):
    """One unit per (case, prompt, training setting, schedule): quality fields averaged over policy seeds.

    Case-level statistics (tables, paired bootstrap) then treat each training setting as one method, and
    variation across policy seeds is reported separately from variation across cases.
    """
    groups = defaultdict(list)
    for r in rl_rows:
        groups[(r["case_id"], r["prompt_version"], r["training_setting"], r["schedule_id"])].append(r)
    units = []
    for v in groups.values():
        u = dict(v[0])
        u["method_id"] = rl_label(v[0])
        u["seeds_averaged"] = len(v)
        u["checkpoint_id"] = None
        for k in ("exact_match", "token_f1", "pilot_rule_match", "resident_tokens_at_query"):
            if all(k in r for r in v):
                u[k] = mean([r[k] for r in v])
        u["format_ok"] = mean([float(bool(r["format_ok"])) for r in v])
        u["_stop_rate"] = mean([float(r["stop_reason"] == "stop_token") for r in v])
        ev = [r["evidence_retained"] for r in v if r.get("evidence_retained") is not None]
        u["evidence_retained"] = mean([float(x) for x in ev]) if ev else None
        units.append(u)
    return units


def seed_variation(rl_rows):
    """Per training setting: each checkpoint's EM by schedule and its late-minus-early estimate."""
    em = defaultdict(lambda: defaultdict(dict))
    for r in rl_rows:
        em[(r["task_id"], r["training_setting"], r["schedule_id"])][r["checkpoint_id"]][r["case_id"]] = r["exact_match"]
    by_schedule = {}
    for (t, st, sch), cks in sorted(em.items(), key=str):
        vals = {ck: mean(list(v.values())) for ck, v in sorted(cks.items())}
        xs = list(vals.values())
        by_schedule[f"{t}|rl:{st}|{sch}"] = {"checkpoints": vals, "n_cases_per_checkpoint": sorted({len(v) for v in cks.values()}),
                                             "mean": mean(xs), "sd": statistics.stdev(xs) if len(xs) > 1 else None,
                                             "min": min(xs), "max": max(xs)}
    timing = {}
    for t, st in sorted({(t, st) for t, st, _ in em}):
        early, late = em.get((t, st, "early_drop"), {}), em.get((t, st, "late_drop"), {})
        per = {}
        for ck in sorted(set(early) & set(late)):
            ids = sorted(set(early[ck]) & set(late[ck]))
            per[ck] = mean([late[ck][i] - early[ck][i] for i in ids])
        if per:
            xs = list(per.values())
            timing[f"{t}|rl:{st}"] = {"per_checkpoint": per, "mean": mean(xs),
                                      "sd": statistics.stdev(xs) if len(xs) > 1 else None, "min": min(xs), "max": max(xs)}
    return {"by_schedule": by_schedule, "late_minus_early": timing,
            "note": "Spread across policy seeds within a training setting; case-level uncertainty is the paired bootstrap."}


def analyze(args):
    raw = []
    for path in args.scored:
        raw.extend(r for r in read_jsonl(path) if r["status"] == "ok")
    rl_rows = [r for r in raw if r["method_id"] == "rl"]
    for r in rl_rows:
        if not r.get("training_setting") or not r.get("checkpoint_id"):
            raise SystemExit(f"RL row without training_setting/checkpoint_id: {r['case_id']}")
    rows = [r for r in raw if r["method_id"] != "rl"] + seed_average(rl_rows)
    raw = [r if r["method_id"] != "rl" else {**r, "method_id": rl_label(r)} for r in raw]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"inputs": args.scored, "bootstrap": {"resamples": args.bootstrap, "rng_seed": args.rng_seed}}

    # prompt-variant comparison on full cache (and closed book)
    variants = defaultdict(list)
    for r in rows:
        if r["method_id"] in REFERENCE:
            variants[(r["task_id"], r["prompt_version"], r["method_id"])].append(r)
    summary["reference_by_prompt"] = {
        f"{t}|{pv}|{m}": describe(v) for (t, pv, m), v in sorted(variants.items())}

    main_prompts = getattr(args, "prompts", None) or sorted({r["prompt_version"] for r in rows if is_constrained(r["method_id"])})
    main = [r for r in rows if r["prompt_version"] in main_prompts]
    table = defaultdict(list)
    for r in main:
        if is_constrained(r["method_id"]):
            table[(r["task_id"], r["method_id"], r["schedule_id"])].append(r)
    summary["accuracy_table"] = {f"{t}|{m}|{s}": describe(v) for (t, m, s), v in sorted(table.items())}

    full = {(r["case_id"]): r for r in main if r["method_id"] == "full_cache"}
    closed = {}
    for r in rows:
        if r["method_id"] == "closed_book":
            closed.setdefault(r["prompt_version"], {})[r["case_id"]] = r
    summary["full_cache_correct_subset"] = {}
    for (t, m, s), v in sorted(table.items()):
        sub = [r for r in v if full.get(r["case_id"]) and full[r["case_id"]]["exact_match"]]
        summary["full_cache_correct_subset"][f"{t}|{m}|{s}"] = {
            "denominator": len(sub), "exact_match": mean([r["exact_match"] for r in sub]),
            "fraction_lost": mean([1 - r["exact_match"] for r in sub])}

    # late-minus-early per method with paired bootstrap
    timing = {}
    for task in sorted({r["task_id"] for r in main}):
        for m in sorted({r["method_id"] for r in main if is_constrained(r["method_id"])}):
            early = {r["case_id"]: r for r in table.get((task, m, "early_drop"), [])}
            late = {r["case_id"]: r for r in table.get((task, m, "late_drop"), [])}
            ids = sorted(set(early) & set(late))
            if not ids:
                continue
            diffs = [late[i]["exact_match"] - early[i]["exact_match"] for i in ids]
            cluster = task == "squad_qa"
            groups = [late[i]["article_id"] if cluster else late[i]["position_stratum"] for i in ids]
            res = paired_bootstrap(diffs, groups, args.bootstrap, args.rng_seed, cluster)
            res["discordant"] = {"late_only": sum(d > 0 for d in diffs), "early_only": sum(d < 0 for d in diffs)}
            res["unit"] = "proportion (x100 = percentage points)"
            timing[f"{task}|{m}"] = res
    summary["late_minus_early"] = timing

    # K-norm direction check (validation only): per-case EM averaged over schedules, min-diag minus declared
    direction = {}
    for task in sorted({r["task_id"] for r in main}):
        per = defaultdict(lambda: defaultdict(list))
        groups = {}
        for (t, m, sch), v in table.items():
            if t == task and m in ("k_norm", "k_norm_min_diag"):
                for r in v:
                    per[m][r["case_id"]].append(r["exact_match"])
                    groups[r["case_id"]] = r["article_id"] if task == "squad_qa" else r["position_stratum"]
        ids = sorted(set(per["k_norm"]) & set(per["k_norm_min_diag"]))
        if ids:
            diffs = [mean(per["k_norm_min_diag"][i]) - mean(per["k_norm"][i]) for i in ids]
            res = paired_bootstrap(diffs, [groups[i] for i in ids], args.bootstrap, args.rng_seed, task == "squad_qa")
            res["contrast"] = "k_norm_min_diag - k_norm, case EM averaged over the five schedules"
            direction[task] = res
    summary["k_norm_direction"] = direction

    # strata
    strata = defaultdict(list)
    for r in main:
        if is_constrained(r["method_id"]) or r["method_id"] == "full_cache":
            key = r["position_stratum"] if r["task_id"] in ["synthetic_code", "synthetic_priority"] else r.get("passage_placement")
            strata[(r["task_id"], r["method_id"], r.get("schedule_id"), key)].append(r["exact_match"])
    summary["by_position"] = {f"{t}|{m}|{s}|{k}": {"n": len(v), "exact_match": mean(v)}
                              for (t, m, s, k), v in sorted(strata.items(), key=str)}

    # natural QA by closed-book correctness
    qa_cb = {}
    for pv, cb in closed.items():
        for (t, m, s), v in sorted(table.items()):
            if t != "squad_qa":
                continue
            for flag in (0, 1):
                sub = [r["exact_match"] for r in v if r["case_id"] in cb and cb[r["case_id"]]["exact_match"] == flag]
                qa_cb[f"{pv}|{m}|{s}|closed_book_correct={flag}"] = {"n": len(sub), "exact_match": mean(sub)}
        fsub = defaultdict(list)
        for cid, r in full.items():
            if cid in cb:
                fsub[cb[cid]["exact_match"]].append(r["exact_match"])
        for flag, v in fsub.items():
            qa_cb[f"{pv}|full_cache|-|closed_book_correct={flag}"] = {"n": len(v), "exact_match": mean(v)}
    summary["qa_by_closed_book"] = qa_cb

    # scorer comparison (synthetic strict vs pilot rule)
    syn = [r for r in raw if r["task_id"] in ["synthetic_code", "synthetic_priority"]]
    comp = defaultdict(Counter)
    for r in syn:
        comp[r["prompt_version"]][(r["exact_match"], r["pilot_rule_match"])] += 1
    summary["scorer_comparison"] = {pv: {f"strict={a},pilot={b}": n for (a, b), n in sorted(c.items())}
                                    for pv, c in comp.items()}
    summary["format_failure_examples"] = [
        {k: r[k] for k in ("case_id", "prompt_version", "method_id", "schedule_id", "prediction_raw", "stop_reason")}
        for r in raw if not r["format_ok"]][:40]

    # K-norm diagnostic: spread of eligible block scores within eviction steps
    spread = defaultdict(list)
    for r in main:
        if r["method_id"] in ("k_norm", "k_norm_min_diag", "random", "sink_recent"):
            for e in r["eviction_events"]:
                for s in e["steps"]:
                    if s["candidate_count"] > 1 and all(s.get(k) is not None for k in ["k_score_range", "k_score_std", "k_score"]):
                        spread[(r["task_id"], r["method_id"])].append((s["k_score_range"], s["k_score_std"], s["k_score"]))
    summary["k_norm_spread"] = {
        f"{t}|{m}": {"steps": len(v), "median_range": statistics.median(x[0] for x in v),
                     "median_std": statistics.median(x[1] for x in v),
                     "median_score": statistics.median(x[2] for x in v),
                     "median_relative_range": statistics.median(x[0] / x[2] for x in v if x[2])}
        for (t, m), v in sorted(spread.items()) if v}

    # runtime
    rt = defaultdict(list)
    for r in raw:
        rt[(r["task_id"], r["method_id"])].append(r["timings_ms"])
    summary["runtime_ms"] = {f"{t}|{m}": {"episodes": len(v), "mean_total": mean([x["total"] for x in v]),
                                          "mean_policy": mean([x["policy"] for x in v]),
                                          "mean_compaction": mean([x["compaction"] for x in v]),
                                          "p95_total": percentile(sorted(x["total"] for x in v), .95)}
                             for (t, m), v in sorted(rt.items())}
    peak = defaultdict(list)
    for r in (x for x in raw if x["prompt_version"] in main_prompts):
        peak[(r["task_id"], r["method_id"], r.get("schedule_id"))].append(r)
    summary["memory"] = {f"{t}|{m}|{s}": {"resident_tokens_at_query": mean([r["resident_tokens_at_query"] for r in v]),
                                          "resident_kv_bytes_at_query": mean([r["resident_kv_bytes_at_query"] for r in v]),
                                          "peak_resident_tokens": max(r["peak_resident_tokens"] for r in v),
                                          "peak_resident_kv_bytes": max(r["peak_resident_kv_bytes"] for r in v),
                                          "peak_gpu_allocated_bytes": max(r["peak_gpu_allocated_bytes"] or 0 for r in v),
                                          "token_weighted_prefix_occupancy": mean([r["token_weighted_prefix_occupancy"] for r in v])}
                         for (t, m, s), v in sorted(peak.items(), key=str)}

    if rl_rows:
        summary["rl_seed_variation"] = seed_variation([r for r in rl_rows if r["prompt_version"] in main_prompts])
    dump_json(out / "summary.json", summary)
    plots(summary, spread, main, out)
    (out / "tables.md").write_text(markdown_tables(summary), encoding="utf-8")
    print(f"wrote {out / 'summary.json'}, {out / 'tables.md'} and plots")


def describe(v):
    d = {"n": len(v), "exact_match": mean([r["exact_match"] for r in v]),
         "format_ok": mean([float(r["format_ok"]) for r in v]),
         "stop_token_rate": mean([r.get("_stop_rate", float(r["stop_reason"] == "stop_token")) for r in v])}
    if v and v[0]["task_id"] in ["synthetic_code", "synthetic_priority"]:
        d["pilot_rule_match"] = mean([r["pilot_rule_match"] for r in v])
    else:
        d["token_f1"] = mean([r.get("token_f1", 0) for r in v])
    ev = [r["evidence_retained"] for r in v if r.get("evidence_retained") is not None]
    if ev:
        d["evidence_retained"] = mean([float(x) for x in ev])
    d["resident_tokens_at_query"] = mean([r["resident_tokens_at_query"] for r in v])
    return d


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}"


def markdown_tables(s):
    lines = ["# T3 M2 validation tables", "", "## Reference runs by prompt", "",
             "| Task | Prompt | Method | n | EM % | Format OK % | Stop % | Pilot-rule % / F1 |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for k, d in s["reference_by_prompt"].items():
        t, pv, m = k.split("|")
        extra = pct(d.get("pilot_rule_match")) if "pilot_rule_match" in d else f"{d.get('token_f1', 0):.3f}"
        lines.append(f"| {t} | `{pv}` | {m} | {d['n']} | {pct(d['exact_match'])} | {pct(d['format_ok'])} | {pct(d['stop_token_rate'])} | {extra} |")
    lines += ["", "## Constrained methods (validation)", "",
              "| Task | Method | Schedule | n | EM % | Evidence kept % | Format OK % | Resident at query |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for k, d in s["accuracy_table"].items():
        t, m, sch = k.split("|")
        lines.append(f"| {t} | {m} | {sch} | {d['n']} | {pct(d['exact_match'])} | {pct(d.get('evidence_retained'))} | {pct(d['format_ok'])} | {d['resident_tokens_at_query']:.0f} |")
    lines += ["", "## Late minus early (percentage points, paired bootstrap 95% CI)", "",
              "| Task | Method | n cases | groups | Late − early | 95% CI | late-only / early-only |", "|---|---|---:|---:|---:|---|---|"]
    for k, d in s["late_minus_early"].items():
        t, m = k.split("|")
        lo, hi = d["ci95"]
        lines.append(f"| {t} | {m} | {d['n_cases']} | {d['n_groups']} | {100 * d['estimate']:+.1f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] | {d['discordant']['late_only']} / {d['discordant']['early_only']} |")
    lines += ["", "## K-norm direction (min-diag − declared max-evict; schedule-averaged EM, pp)", "",
              "| Task | n cases | groups | Difference | 95% CI |", "|---|---:|---:|---:|---|"]
    for t, d in s.get("k_norm_direction", {}).items():
        lo, hi = d["ci95"]
        lines.append(f"| {t} | {d['n_cases']} | {d['n_groups']} | {100 * d['estimate']:+.1f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] |")
    lines += ["", "## Full-cache-correct subset", "", "| Task | Method | Schedule | Denominator | EM % | Lost % |", "|---|---|---|---:|---:|---:|"]
    for k, d in s["full_cache_correct_subset"].items():
        t, m, sch = k.split("|")
        lines.append(f"| {t} | {m} | {sch} | {d['denominator']} | {pct(d['exact_match'])} | {pct(d['fraction_lost'])} |")
    lines += ["", "## Natural QA by closed-book correctness", "", "| Prompt | Method | Schedule | Closed-book correct | n | EM % |", "|---|---|---|---|---:|---:|"]
    for k, d in s["qa_by_closed_book"].items():
        pv, m, sch, flag = k.split("|")
        lines.append(f"| `{pv}` | {m} | {sch} | {flag.split('=')[1]} | {d['n']} | {pct(d['exact_match'])} |")
    lines += ["", "## Strict vs pilot synthetic scorer", "", "| Prompt | Cell | Rows |", "|---|---|---:|"]
    for pv, c in s["scorer_comparison"].items():
        for cell, n in c.items():
            lines.append(f"| `{pv}` | {cell} | {n} |")
    lines += ["", "## K-norm score spread within eviction steps (last-layer key RMS)", "",
              "| Task | Method | Steps | Median range | Median std | Median score | Median range / score |", "|---|---|---:|---:|---:|---:|---:|"]
    for k, d in s["k_norm_spread"].items():
        t, m = k.split("|")
        lines.append(f"| {t} | {m} | {d['steps']} | {d['median_range']:.4f} | {d['median_std']:.4f} | {d['median_score']:.4f} | {d['median_relative_range']:.4f} |")
    rv = s.get("rl_seed_variation")
    if rv:
        lines += ["", "## RL variation across policy seeds (per training setting)", "",
                  "Case-level intervals above use EM averaged over the seeds of a setting. This table shows the spread between seeds.", "",
                  "| Task | Setting | Schedule | Seeds | Mean EM % | SD (pp) | Min-max % |", "|---|---|---|---:|---:|---:|---|"]
        for k, d in rv["by_schedule"].items():
            t, m, sch = k.split("|")
            sd = "-" if d["sd"] is None else f"{100 * d['sd']:.1f}"
            lines.append(f"| {t} | {m} | {sch} | {len(d['checkpoints'])} | {pct(d['mean'])} | {sd} | {pct(d['min'])}-{pct(d['max'])} |")
        lines += ["", "| Task | Setting | Late - early per seed (pp) | Mean | SD |", "|---|---|---|---:|---:|"]
        for k, d in rv["late_minus_early"].items():
            t, m = k.split("|")
            per = ", ".join(f"{ck} {100 * x:+.1f}" for ck, x in d["per_checkpoint"].items())
            sd = "-" if d["sd"] is None else f"{100 * d['sd']:.1f}"
            lines.append(f"| {t} | {m} | {per} | {100 * d['mean']:+.1f} | {sd} |")
    lines += ["", "## Runtime per episode (ms)", "", "| Task | Method | Episodes | Mean total | p95 total | Mean selection | Mean compaction |", "|---|---|---:|---:|---:|---:|---:|"]
    for k, d in s["runtime_ms"].items():
        t, m = k.split("|")
        lines.append(f"| {t} | {m} | {d['episodes']} | {d['mean_total']:.0f} | {d['p95_total']:.0f} | {d['mean_policy']:.1f} | {d['mean_compaction']:.1f} |")
    return "\n".join(lines) + "\n"


def plots(summary, spread, rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    timing = summary["late_minus_early"]
    if timing:
        keys = list(timing)
        fig, ax = plt.subplots(figsize=(7, 0.45 * len(keys) + 1.2))
        for i, k in enumerate(keys):
            d = timing[k]
            lo, hi = d["ci95"]
            ax.errorbar(100 * d["estimate"], i, xerr=[[100 * (d["estimate"] - lo)], [100 * (hi - d["estimate"])]],
                        fmt="o", color="#2a6f97", ecolor="#8fb8d6", capsize=3)
        ax.axvline(0, color="#999", lw=1)
        ax.set_yticks(range(len(keys)), [k.replace("|", " · ") for k in keys])
        ax.set_xlabel("Late − early exact match (pp), paired 95% bootstrap CI")
        ax.set_title("Validation timing contrast (matched nominal budget)")
        fig.tight_layout()
        fig.savefig(out / "timing_late_minus_early.png", dpi=150)
        plt.close(fig)

    tasks = sorted({t for t, _ in spread})
    if tasks:
        fig, axes = plt.subplots(1, len(tasks), figsize=(5.8 * len(tasks), 4.0), squeeze=False)
        for ax, task in zip(axes[0], tasks):
            methods = [m for t, m in sorted(spread) if t == task]
            data = [[x[0] / x[2] for x in spread[(task, m)] if x[2]] for m in methods]
            ax.boxplot(data, showfliers=False)
            ax.set_xticks(range(1, len(methods) + 1), methods, rotation=20)
            ax.set_ylabel("(max − min) / chosen score\nacross eligible blocks per step")
            ax.set_title(f"{task}: block K-RMS spread")
            em = summary["accuracy_table"]
            ann = ", ".join(f"{m} {pct(mean([em[k]['exact_match'] for k in em if k.startswith(task + '|' + m + '|')]))}%"
                            for m in methods)
            ax.set_xlabel("Mean EM over schedules:\n" + ann, fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "k_norm_spread.png", dpi=150)
        plt.close(fig)
