"""T3 data and capacity trajectories for the supplementary Task P experiment (artifacts/t3_supp/spec.json).

  trajectories       Print the six trajectories with their nominal budget and resident tokens.
  build-dev          Write the 96 development cases (artifacts/t3_supp/data).
  freeze-final       Once, after spec data.final.cases is fixed: generate the final cases into data/t3_supp_final
                     (ignored by Git) and record their hashes in artifacts/t3_supp/freeze.json.
  materialize-final  Rebuild the final cases and verify them against the freeze, hash for hash.

Runner use: pass ``capacity_plan(trajectory_id)`` to ``t3.runtime.run_episode(..., capacity_plan=...)``. No
training-bound source changes: the runtime already accepts explicit capacity plans.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t1.schedules import standard_plans, validate_plan  # noqa: E402
from t2v3 import tasks  # noqa: E402
from t2v3.contract import matrix as training_matrix  # noqa: E402
from t3.common import (BLOCK_TOKENS, ROOT, dump_json, git_state, load_json, load_tokenizer, obj_hash,  # noqa: E402
                       read_jsonl, sha256_file, tokenizer_identity, write_jsonl)
from t3.data import manifest  # noqa: E402
from t3.schedules import TEST_SCHEDULES, capacities  # noqa: E402

ART = ROOT / "artifacts" / "t3_supp"
SPEC = ART / "spec.json"
FREEZE = ART / "freeze.json"
FINAL_DIR = ROOT / "data" / "t3_supp_final"


def trajectory_ids(spec):
    r = spec["trajectory_rule"]
    return [f"{shape}_s{start}" for shape in r["shapes"] for start in r["start_chunks"]]


def trajectory(spec, trajectory_id):
    """One capacity per 64-token chunk."""
    if trajectory_id not in trajectory_ids(spec):
        raise ValueError(f"Undeclared trajectory {trajectory_id}")
    r = spec["trajectory_rule"]
    shape, start = trajectory_id.rsplit("_s", 1)
    caps = [r["high"]] * (r["prefix_tokens"] // r["chunk_tokens"])
    caps[int(start):int(start) + len(r["shapes"][shape])] = r["shapes"][shape]
    return caps


def capacity_plan(trajectory_id, spec=None):
    spec = spec or load_json(SPEC)
    n = spec["trajectory_rule"]["chunk_tokens"]
    rows = [{"start": i * n, "end": (i + 1) * n, "capacity": c} for i, c in enumerate(trajectory(spec, trajectory_id))]
    return validate_plan(rows, spec["trajectory_rule"]["prefix_tokens"], n)


def residency(caps, chunk=64):
    """Resident tokens after each chunk. Policy-independent: whole 16-token blocks are evicted until the cap holds."""
    if chunk % BLOCK_TOKENS or any(c % BLOCK_TOKENS for c in caps):
        raise ValueError("Chunks and capacities must be whole blocks")
    out, resident = [], 0
    for c in caps:
        resident = min(min(resident, c) + chunk, c)
        out.append(resident)
    return out


def seen_trajectories():
    """Every trajectory used in training, checkpoint selection, the original final or T1's engineering probe."""
    seen = {s: capacities(s) for s in TEST_SCHEDULES}
    for name, rows in standard_plans(1024).items():
        seen[f"t1:{name}"] = [r["capacity"] for r in rows for _ in range((r["end"] - r["start"]) // 64)]
    for s in {s for c in training_matrix("main") for s in c["validation_schedules"]}:
        assert s in TEST_SCHEDULES or f"t1:{s}" in seen, s
    return seen


def check_trajectories(spec):
    caps = {t: trajectory(spec, t) for t in trajectory_ids(spec)}
    target = sum(capacities("fixed_448"))
    seen = list(seen_trajectories().values())
    checks = {"six": len(caps) == 6,
              "distinct": len({tuple(c) for c in caps.values()}) == 6,
              "nominal_budget_matches_fixed_448": all(sum(c) == target for c in caps.values()),
              "range_256_512": all((min(c), max(c)) == (256, 512) for c in caps.values()),
              "unseen": all(c not in seen for c in caps.values()),
              "ends_recovered": all(c[-2:] == [512, 512] for c in caps.values()),
              "first_drop_binds": all(residency(c)[:4] == [64, 128, 192, 256] and residency(c) != residency([512] * 16)
                                      for c in caps.values())}
    if not all(checks.values()):
        raise SystemExit(f"Trajectory rule failed: {checks}")
    return caps, checks


def used_context_hashes():
    """Context hashes of every published case set (labels files and manifests) outside this experiment's final."""
    found = set()
    for p in (ROOT / "artifacts").rglob("labels.jsonl.gz"):
        found |= {l["context_hash"] for l in read_jsonl(p)}
    for p in (ROOT / "artifacts").rglob("*manifest*/*.json"):
        found |= set((load_json(p).get("context_hashes") or {}).values())
    for p in (ROOT / "artifacts").rglob("*manifest*.json"):
        record = load_json(p)
        found |= set((record.get("context_hashes") or {}).values()) if isinstance(record, dict) else set()
    return found


def generate(tok, data, part):
    d = data[part]
    cue = data["prompt_version"] == tasks.prompt_version_of(True, data["markers"])
    pairs = [tasks.synthetic_priority(tok, d["split"], d["first_index"] + i, cue=cue, markers=data["markers"])
             for i in range(d["cases"])]
    for case, label in pairs:
        tasks.validate_pair(case, label, allow_final=part == "final", tok=tok)
        if case["prompt_version"] != data["prompt_version"]:
            raise SystemExit("Prompt version differs from the spec")
    hashes = [l["context_hash"] for _, l in pairs]
    if len(set(hashes)) != len(hashes):
        raise SystemExit("Duplicate context")
    return [c for c, _ in pairs], [l for _, l in pairs]


def describe(cases, labels, part, spec, tok):
    strata = {s: sum(l["position_stratum"] == s for l in labels) for s in tasks.STRATA}
    if len(set(strata.values())) != 1:
        raise SystemExit(f"Unbalanced strata {strata}")
    return manifest(cases, labels, f"t3-supp-{part}", {"spec_hash": obj_hash(spec), "strata": strata,
                    "tokenizer": tokenizer_identity(tok),
                    "sources": {f: sha256_file(ROOT / f) for f in ("scripts/t2v3/tasks.py", "scripts/t3_supp.py")}})


def cmd_trajectories(args):
    spec = load_json(args.spec)
    caps, checks = check_trajectories(spec)
    out = {"spec_hash": obj_hash(spec), "checks": checks, "trajectories": {}}
    for t, c in caps.items():
        res = residency(c)
        out["trajectories"][t] = {"capacities": c, "mean_capacity": sum(c) / len(c), "resident_tokens": res,
                                  "mean_resident_tokens": sum(res) / len(res), "resident_at_query": res[-1]}
    if args.output:
        dump_json(args.output, out)
    print(json.dumps(out))


def cmd_build_dev(args):
    spec = load_json(args.spec)
    check_trajectories(spec)
    tok = load_tokenizer()
    folder = ART / "data" / "development"
    used = used_context_hashes() - ({l["context_hash"] for l in read_jsonl(folder / "labels.jsonl.gz")}
                                    if (folder / "labels.jsonl.gz").exists() else set())
    cases, labels = generate(tok, spec["data"], "development")
    if used & {l["context_hash"] for l in labels}:
        raise SystemExit("Development cases overlap a published set")
    man = describe(cases, labels, "development", spec, tok)
    man["compared_with_published_contexts"] = len(used)
    write_jsonl(folder / "inputs.jsonl.gz", cases)
    write_jsonl(folder / "labels.jsonl.gz", labels)
    dump_json(folder / "manifest.json", man)
    print(json.dumps({k: man[k] for k in ("cases", "inputs_hash", "labels_hash", "strata", "compared_with_published_contexts")}))


def final_cases(spec):
    n = spec["data"]["final"]["cases"]
    if n is None:
        raise SystemExit("data.final.cases is not fixed yet; the final split stays closed")
    if n not in spec["data"]["final"]["allowed_cases"]:
        raise SystemExit(f"{n} final cases were not declared")
    return n


def cmd_freeze_final(args):
    spec = load_json(args.spec)
    final_cases(spec)
    if FREEZE.exists():
        raise SystemExit("The supplementary final is already frozen; never regenerate it")
    _, checks = check_trajectories(spec)
    git = git_state()
    if git.get("dirty_tracked_sources"):
        raise SystemExit("Commit the sources before freezing")
    tok = load_tokenizer()
    used = used_context_hashes()
    cases, labels = generate(tok, spec["data"], "final")
    if used & {l["context_hash"] for l in labels}:
        raise SystemExit("Final cases overlap a published set")
    man = describe(cases, labels, "final", spec, tok)
    write_jsonl(FINAL_DIR / "inputs.jsonl.gz", cases)
    write_jsonl(FINAL_DIR / "labels.jsonl.gz", labels)
    dump_json(FREEZE, {"spec": spec, "manifest": man, "trajectory_checks": checks,
                       "trajectories": {t: trajectory(spec, t) for t in trajectory_ids(spec)},
                       "compared_with_published_contexts": len(used), "git": git, "final_results_viewed": False})
    print(json.dumps({k: man[k] for k in ("cases", "inputs_hash", "labels_hash", "strata")}))


def cmd_materialize_final(args):
    fr = load_json(FREEZE)
    tok = load_tokenizer()
    cases, labels = generate(tok, fr["spec"]["data"], "final")
    man = describe(cases, labels, "final", fr["spec"], tok)
    keys = ("inputs_hash", "labels_hash", "case_ids", "context_hashes", "tokenizer")
    if any(man[k] != fr["manifest"][k] for k in keys):
        raise SystemExit("Rebuild does not reproduce the frozen final split")
    write_jsonl(FINAL_DIR / "inputs.jsonl.gz", cases)
    write_jsonl(FINAL_DIR / "labels.jsonl.gz", labels)
    print(json.dumps({"verified": list(keys), "cases": man["cases"]}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in [("trajectories", cmd_trajectories), ("build-dev", cmd_build_dev),
                     ("freeze-final", cmd_freeze_final), ("materialize-final", cmd_materialize_final)]:
        p = sub.add_parser(name)
        p.add_argument("--spec", default=str(SPEC))
        if name == "trajectories":
            p.add_argument("--output")
        p.set_defaults(fn=fn)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
