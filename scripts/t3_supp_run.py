"""T3 evaluation runner for the supplementary Task P experiment (docs/T3_SUPP_PROTOCOL.md).

    plan       Job list from T2's training matrix: four groups x paired seeds x six trajectories, plus four
               heuristics and full cache. --split development uses the 96 committed cases; --split final needs the
               data freeze and is written once.
    preflight  Check inputs, model files and checkpoints without loading the LLM.
    run        Execute on CUDA BF16 (resumable, shardable). Never prints predictions or scores.
    score      Join rows with labels.
    check      Strict coverage: every job exactly once, from the declared checkpoint, on the declared trajectory.

The original runner (``t3_v3_run.py``) is pinned by T1's delivery manifest, so it is imported and never edited.
"""
import argparse
import json
import platform
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t3_supp as S  # noqa: E402
import t3_v3_run as R  # noqa: E402
from t3.common import (MODEL_REVISION, ROOT, append_jsonl, dump_json, git_state, load_json, obj_hash,  # noqa: E402
                       read_jsonl, sha256_file, write_jsonl)
from t3.runtime import case_random_seed  # noqa: E402

SCHEMA = "t3-supp-eval-plan-v1"
T2_ART = ROOT / "artifacts" / "t2_supp_20261210"
ANALYSIS_SPEC, MATRIX = T2_ART / "analysis_spec.json", T2_ART / "training_matrix.json"
STATS = ROOT / "tools" / "t2_supp_stats.py"
PRIOR = ROOT / "artifacts" / "t3_taskp" / "position_prior.json"
HEURISTICS = ["sink_recent", "k_norm", "random", "position_prior"]  # the original Task P heuristics
FINAL_PLAN = S.ART / "final_plan.json"
TASK = "synthetic_priority"
PRECISION = "bf16"
IDENTITY = ["schema", "split", "purpose", "subset", "seeds", "trajectories", "tasks", "slots", "rules_hash",
            "analysis_spec", "training_matrix", "precision", "model_revision", "expected_model_assets", "matrix_hash", "sources"]


def sources():
    files = R.sources()
    for name in ("t3_supp.py", "t3_supp_run.py", "t3_supp_analysis.py"):
        files[f"scripts/{name}"] = sha256_file(ROOT / "scripts" / name)
    files["tools/t2_supp_stats.py"] = sha256_file(STATS)
    return dict(sorted(files.items()))


def plan_identity(plan):
    return obj_hash({k: plan.get(k) for k in IDENTITY})


# ---------------------------------------------------------------- plan

def declared():
    """T2's frozen analysis spec and training matrix, refused unless their recorded hashes hold."""
    aspec, matrix = load_json(ANALYSIS_SPEC), load_json(MATRIX)
    if (aspec["training_matrix_sha256"], aspec["statistics_driver_sha256"]) != (sha256_file(MATRIX), sha256_file(STATS)):
        raise SystemExit("T2's training matrix or statistics differ from the analysis spec")
    return aspec, matrix


def input_set(purpose):
    if purpose == "final":
        if not S.FREEZE.exists():
            raise SystemExit("The supplementary final is not frozen")
        man, folder = load_json(S.FREEZE)["manifest"], S.FINAL_DIR
    else:
        folder = S.ART / "data" / "development"
        man = load_json(folder / "manifest.json")
    return {"inputs": R.rel(folder / "inputs.jsonl.gz"), "labels": R.rel(folder / "labels.jsonl.gz"),
            "inputs_hash": man["inputs_hash"], "labels_hash": man["labels_hash"], "cases": man["cases"]}


def build_plan(purpose, seeds=None, cases=None):
    spec, (aspec, matrix) = S.active_spec(), declared()
    caps, _ = S.check_trajectories(spec)
    if list(caps) != aspec["trajectories"] or matrix["rules_hash"] != S.rules_hash(spec):
        raise SystemExit("T2's spec was written for other trajectories or data rules")
    if purpose == "final" and (seeds or cases):
        raise SystemExit("A final plan covers every declared seed and case")
    seeds = seeds or (aspec["seeds"] if purpose == "final" else matrix["original_seeds"])
    if set(seeds) - set(aspec["seeds"]) or len(set(seeds)) != len(seeds):
        raise SystemExit("Seeds must be distinct and declared in T2's spec")
    pv = spec["data"]["prompt_version"]
    slots = {}
    for j in matrix["jobs"]:
        if j["seed"] in seeds:
            slots[R.slot_id(j["stage"], j["config"]["regime"], j["seed"], "best")] = {
                "method_id": "rl", "group": j["group"], "stage": j["stage"], "regime": j["config"]["regime"],
                "policy_seed": j["seed"], "run_id": j["run_id"], "config_sha256": j["config_sha256"],
                "checkpoint_sha256": j.get("reused_checkpoint", {}).get("checkpoint_sha256")}
    if len(slots) != len(aspec["groups"]) * len(seeds):
        raise SystemExit("The training matrix does not hold every group for every seed")
    entry = input_set(purpose)
    if purpose == "final" and entry["cases"] != aspec["cases"]:
        raise SystemExit("The frozen final does not hold the declared number of cases")
    ids = R.pick([c["case_id"] for c in R.read_set(entry)], cases)
    jobs = []
    for cid in ids:
        def job(method, trajectory=None, slot=None):
            jobs.append({"task_id": TASK, "case_id": cid, "prompt_version": pv, "method_id": method,
                         "schedule_id": trajectory, "slot": slot,
                         "random_case_seed": case_random_seed(cid) if method == "random" else None})
        job("full_cache")
        for t in caps:
            for m in HEURISTICS:
                job(m, t)
            for sid in slots:
                job("rl", t, sid)
    plan = {"schema": SCHEMA, "split": "final" if purpose == "final" else "validation", "purpose": purpose,
            "subset": cases, "seeds": seeds, "trajectories": caps,
            "tasks": {TASK: {"sets": {pv: entry}, "case_ids": ids, "prior": {
                "path": R.rel(PRIOR), "scores_hash": load_json(PRIOR)["scores_hash"]}}}, "slots": slots,
            "rules_hash": S.rules_hash(spec), "analysis_spec": R.binding(ANALYSIS_SPEC),
            "training_matrix": R.binding(MATRIX), "precision": PRECISION,
            "model_revision": MODEL_REVISION, "expected_model_assets": R.expected_model_assets(), "jobs": len(jobs),
            "jobs_by_method": dict(Counter(j["method_id"] for j in jobs)), "matrix_hash": obj_hash(jobs),
            "git": git_state(), "sources": sources()}
    plan["plan_id"] = plan_identity(plan)
    return plan, jobs


def cmd_plan(args):
    plan, jobs = build_plan(args.split, args.seeds, args.cases)
    out = Path(args.output) if args.output else FINAL_PLAN
    if args.split == "final":
        if plan["git"]["dirty_tracked_sources"]:
            raise SystemExit("Commit the sources before writing the final plan")
        if out.exists():
            raise SystemExit(f"{out} exists; a final plan is written once")
    elif not args.output:
        raise SystemExit("--output is required for a development plan")
    dump_json(out, plan)
    write_jsonl(R.jobs_path(out), jobs)
    print(json.dumps({k: plan[k] for k in ("purpose", "seeds", "jobs", "jobs_by_method", "plan_id")}))


def load_plan(path):
    plan = load_json(path)
    if plan.get("schema") != SCHEMA:
        raise SystemExit("Not a supplementary evaluation plan")
    jobs = read_jsonl(R.jobs_path(path))
    if obj_hash(jobs) != plan["matrix_hash"]:
        raise SystemExit("Job list does not match the plan")
    if plan["plan_id"] != plan_identity(plan):
        raise SystemExit("Plan identity does not match its contents")
    spec = S.active_spec()
    stale = []
    if S.rules_hash(spec) != plan["rules_hash"]:
        stale.append("trajectory/data rules")
    for path, name in ((ANALYSIS_SPEC, "analysis_spec"), (MATRIX, "training_matrix")):
        if obj_hash(load_json(path)) != plan[name]["canonical"]:
            stale.append(name)
    declared()
    if input_set(plan["purpose"]) != plan["tasks"][TASK]["sets"][spec["data"]["prompt_version"]]:
        stale.append("input set")
    if R.expected_model_assets()["assets"] != plan["expected_model_assets"]["assets"]:
        stale.append("model assets")
    if stale:
        raise SystemExit("Stale plan: " + ", ".join(stale) + " changed; write a new plan")
    return plan, jobs


# ---------------------------------------------------------------- checkpoints

def read_indexes(items):
    """{(stage, regime, seed): (entry, path)} from several T2 index files per stage (original and new seeds)."""
    from t2v3.contract import VERSION
    from t2v3.storage import TRAINER_VERSION
    found = {}
    for item in items or []:
        stage, _, path = item.partition("=")
        if stage not in ("main", "ablation") or not path:
            raise SystemExit("--index takes main=path or ablation=path; repeat it for the new seeds")
        index = load_json(path)
        identity = (index.get("schema_version"), index.get("trainer_version"), index.get("stage"))
        if identity != (VERSION, TRAINER_VERSION, stage):
            raise SystemExit(f"{path}: not a {VERSION}/{TRAINER_VERSION} {stage} index")
        rows = index["checkpoints"]
        if not index.get("pass") or index.get("expected") != len(rows) or any(r.get("status") != "complete" for r in rows):
            raise SystemExit(f"{path}: the {stage} audit is incomplete")
        for r in rows:
            key = (stage, r["training_setting"], r["policy_seed"])
            if key in found:
                raise SystemExit(f"{key} appears in more than one index entry")
            found[key] = (r, path)
    return found


def checkpoint_problems(slot, entry, sha, payload, plan):
    from t2.protocol import digest
    backend = payload["backend"]
    problems = []
    if payload["config_sha256"] != slot["config_sha256"] or digest(payload["config"]) != slot["config_sha256"]:
        problems.append("training configuration differs from T2's matrix")
    if (entry["run_id"], entry["config_sha256"]) != (slot["run_id"], slot["config_sha256"]) or backend != entry["backend"]:
        problems.append("index entry differs from T2's matrix or the checkpoint")
    if slot["checkpoint_sha256"] not in (None, sha):
        problems.append("not the original checkpoint declared for reuse")
    if (backend.get("mock_NOT_LLM") or backend.get("backend") != "qwen_cuda" or backend.get("precision") != PRECISION
            or backend.get("model_revision") != MODEL_REVISION):
        problems.append("CPU/mock, wrong precision or unpinned backend")
    if backend.get("verified_model_assets") != plan["expected_model_assets"]["assets"]:
        problems.append("trained against different model assets")
    if payload["completed_updates"] != entry["selection_update"]:
        problems.append("not the selected update")
    return problems


def check_pairing(by_seed):
    """Within a seed, all groups must start from the same weights (T2's matrix already fixes the action seed)."""
    import torch
    for seed, runs in by_seed.items():
        first, ref = runs[0]
        for sid, w in runs[1:]:
            if set(w) != set(ref) or any(not torch.equal(w[k], ref[k]) for k in ref):
                raise SystemExit(f"Seed {seed}: {sid} and {first} have different initial weights")


def resolve_slots(plan, needed, index_items, root=None):
    found, resolved, pending, by_seed = read_indexes(index_items), {}, [], defaultdict(list)
    for sid in sorted(needed):
        s = plan["slots"][sid]
        hit = found.get((s["stage"], s["regime"], s["policy_seed"]))
        if hit is None:
            pending.append(sid)
            continue
        entry, ipath = hit
        path, sha = R._locate(entry, "best", root)
        if sha256_file(path) != sha:
            raise SystemExit(f"{sid}: checkpoint hash differs from its index ({path})")
        payload = R._load_payload(path)
        problems = checkpoint_problems(s, entry, sha, payload, plan)
        if problems:
            raise SystemExit(f"{sid} ({entry['run_id']}): " + "; ".join(problems))
        first, first_sha = R._locate(entry, "initial", root)
        if sha256_file(first) != first_sha:
            raise SystemExit(f"{sid}: initial checkpoint hash differs from its index")
        config = payload["config"]
        by_seed[s["policy_seed"]].append((sid, R._initial_weights(first)))
        resolved[sid] = {"path": path, "checkpoint_id": f"{config['run_id']}-{path.stem}", "checkpoint_sha256": sha,
                         "run_id": config["run_id"], "training_stage": config["stage"],
                         "training_setting": config["regime"], "policy_seed": config["policy_seed"],
                         "precision": config["precision"], "group": s["group"],
                         "training_data": [payload["case_bank_sha256"], payload["projection_sha256"]],
                         "training_source": obj_hash(payload["source"]),
                         "index": {"path": R.rel(ipath), "sha256": sha256_file(ipath)}}
    check_pairing(by_seed)
    if len({tuple(v["training_data"]) for v in resolved.values()}) > 1:
        raise SystemExit("Checkpoints were trained on different case banks or projections")
    return resolved, {"resolved": len(resolved), "pending": pending, "paired_seeds": sorted(by_seed),
                      "distinct_training_sources": len({v["training_source"] for v in resolved.values()})}


# ---------------------------------------------------------------- preflight / run

def check_assets(plan):
    assets = R.local_model_assets()
    if assets != plan["expected_model_assets"]["assets"]:
        raise SystemExit("Local model files differ from the audited training files")
    return assets


def cmd_preflight(args):
    plan, jobs = load_plan(args.plan)
    same = sources() == plan["sources"]
    if plan["split"] == "final" and not same:
        raise SystemExit("Sources changed since the final plan was written")
    check_assets(plan)
    cases = R.verify_inputs(plan, jobs)
    R.scored_inputs(plan, jobs)
    _, report = resolve_slots(plan, R.needed_slots(jobs), args.index, args.checkpoint_root)
    out = {"plan_id": plan["plan_id"], "purpose": plan["purpose"], "jobs": len(jobs), "cases": len(cases),
           "sources_match_plan": same, "checkpoints": report,
           "status": "pending_checkpoints" if report["pending"] else "ready"}
    if args.output:
        dump_json(args.output, out)
    print(json.dumps(out, indent=1))


def cmd_run(args):
    import torch
    from t1.runtime import forward
    from t3.common import load_model, load_tokenizer, model_identity, tokenizer_identity
    from t3.policy import load_checkpoint
    from t3.runtime import run_episode

    plan, jobs = load_plan(args.plan)
    git = git_state()
    if plan["split"] == "final" and not args.allow_final:
        raise SystemExit("This is the final plan; pass --allow-final to run it")
    if plan["split"] == "final" and (git["dirty_tracked_sources"] or sources() != plan["sources"]):
        raise SystemExit("Final rows must come from the committed sources bound in the plan")
    jobs = R.select(jobs, args.shard, None)
    cases = R.verify_inputs(plan, jobs)
    scores = R.scored_inputs(plan, jobs)
    slots, report = resolve_slots(plan, R.needed_slots(jobs), args.index, args.checkpoint_root)
    if report["pending"]:
        raise SystemExit(f"No checkpoint for {report['pending']}")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    results = out / "results.jsonl"
    done = set()
    if results.exists():
        previous = read_jsonl(results)
        if {r.get("plan_id") for r in previous} - {plan["plan_id"]}:
            raise SystemExit(f"{results} holds rows of another plan; use a fresh output")
        done = {R.job_key(r) for r in previous if r["status"] == "ok"}
    assets = check_assets(plan)
    tok, model = load_tokenizer(), load_model(precision=PRECISION)
    if next(model.parameters()).dtype != torch.bfloat16:
        raise SystemExit("Model is not BF16")
    policies = {}
    for sid, s in slots.items():
        policy, info = load_checkpoint(str(s["path"]), "cuda")
        if (info["checkpoint_sha256"], info["checkpoint_id"]) != (s["checkpoint_sha256"], s["checkpoint_id"]):
            raise SystemExit(f"Loaded checkpoint identity differs for {sid}")
        policies[sid] = policy
    run_id = args.run_id or f"supp-{plan['purpose']}"
    shard = f"_shard{args.shard.replace('/', 'of')}" if args.shard else ""
    config = {"run_id": run_id, "plan": R.rel(args.plan), "plan_id": plan["plan_id"], "matrix_hash": plan["matrix_hash"],
              "split": plan["split"], "model_assets": assets, "shard": args.shard, "precision": PRECISION,
              "checkpoint_slots": {sid: {k: v for k, v in s.items() if k != "path"} for sid, s in slots.items()},
              "git": git, "sources": sources(), "model": model_identity(), "tokenizer": tokenizer_identity(tok),
              "torch": torch.__version__, "transformers": __import__("transformers").__version__,
              "gpu": torch.cuda.get_device_name(), "python": platform.python_version(),
              "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    config_path = out / f"run_config_{run_id}{shard}.json"
    if done:
        if not config_path.exists():
            raise SystemExit("Existing results lack their run configuration; use a fresh output")
        old, fresh = load_json(config_path), json.loads(json.dumps(config))
        if any(old.get(k) != v for k, v in fresh.items() if k not in ("plan", "git", "python", "started")):
            raise SystemExit("Resume provenance differs; use a fresh output")
    else:
        dump_json(config_path, config)
    spec = S.active_spec()
    capacity = {t: S.capacity_plan(t, spec) for t in plan["trajectories"]}
    todo = [j for j in jobs if R.job_key(j) not in done][:args.limit]
    print(f"{len(jobs)} jobs, {sum(R.job_key(j) in done for j in jobs)} already complete, {len(todo)} to run now", flush=True)
    failed = 0
    for n, j in enumerate(todo, 1):
        s = slots.get(j["slot"])
        base = {"run_id": run_id, "run_config_id": config_path.name, "plan_id": plan["plan_id"],
                "checkpoint_slot": j["slot"], "code_commit": git["commit"], "model_revision": MODEL_REVISION,
                "checkpoint_id": None}
        if s:
            base |= {k: s[k] for k in ("checkpoint_id", "checkpoint_sha256", "training_stage", "training_setting",
                                       "policy_seed", "group")} | {"training_precision": s["precision"]}
        for attempt in range(args.retries + 1):
            try:
                with torch.no_grad():
                    row = run_episode(model, tok, cases[(j["case_id"], j["prompt_version"])],
                                      j["schedule_id"] or "unconstrained", j["method_id"], policies.get(j["slot"]),
                                      forward_fn=forward, capacity_plan=capacity.get(j["schedule_id"]),
                                      block_scores=scores.get((TASK, j["case_id"], j["method_id"])))
                if j["method_id"] == "random" and row["random_case_seed"] != j["random_case_seed"]:
                    raise RuntimeError("runtime seed differs from the plan seed")
                if row["policy_calls_after_prefix"] or row["evictions_after_prefix"]:
                    raise RuntimeError("policy call or eviction after the prefix freeze")
                row.update(base, attempts=attempt + 1)
                break
            except Exception as error:  # recorded and retried, never dropped
                row = {**base, **{k: j[k] for k in ("case_id", "task_id", "prompt_version", "schedule_id", "method_id")},
                       "split": plan["split"], "status": "error", "error": f"{type(error).__name__}: {error}",
                       "attempts": attempt + 1, "traceback": traceback.format_exc(limit=4)}
                if attempt < args.retries:
                    append_jsonl(results, row)
        append_jsonl(results, row)
        failed += row["status"] != "ok"
        if n % args.log_every == 0 or n == len(todo) or row["status"] != "ok":
            print(json.dumps({"done": n, "of": len(todo), "failed": failed, "job": j["slot"] or j["method_id"],
                              "trajectory": j["schedule_id"], "status": row["status"],
                              "ms": round(row.get("timings_ms", {}).get("total", 0))}), flush=True)
    if failed:
        raise SystemExit(f"{failed} jobs failed; rerun the same command to retry them")


# ---------------------------------------------------------------- score / check

def cmd_score(args):
    from t3.scoring import score
    plan, _ = load_plan(args.plan)
    (entry,) = plan["tasks"][TASK]["sets"].values()
    labels = {l["case_id"]: l for l in R.read_set(entry, "labels")}
    scored, counts = [], Counter()
    for r in (r for p in args.results for r in read_jsonl(p)):
        label = labels.get(r["case_id"])
        if r.get("plan_id") != plan["plan_id"]:
            counts["stale_plan_rows"] += 1
        elif r["status"] != "ok":
            counts["error_rows"] += 1
        elif label is None or (label["split"], label["prompt_version"]) != (r["split"], r["prompt_version"]):
            counts["unlabeled"] += 1
        elif label["context_hash"] != r["context_hash"]:
            raise SystemExit(f"Context hash mismatch for {r['case_id']}")
        else:
            a, b = label["evidence_token_span"]
            kept = set(r["prefix_kept_positions"])
            scored.append({**r, **score(TASK, r["prediction_raw"], label["gold_aliases"]),
                           "position_stratum": label["position_stratum"],
                           "evidence_retained": all(p in kept for p in range(a, b))})
    write_jsonl(args.output, scored)
    print(json.dumps({"scored": len(scored), **counts}))
    if counts["unlabeled"] or counts["stale_plan_rows"]:
        raise SystemExit(1)


def slot_problem(s, c):
    """Whether a run configuration's checkpoint entry differs from the plan's slot (see resolve_slots)."""
    return ((c.get("run_id"), c.get("training_stage"), c.get("training_setting"), c.get("policy_seed"), c.get("group"))
            != (s["run_id"], s["stage"], s["regime"], s["policy_seed"], s["group"])
            or not str(c.get("checkpoint_id", "")).startswith(f"{s['run_id']}-")
            or s["checkpoint_sha256"] not in (None, c.get("checkpoint_sha256"))
            or (s["checkpoint_sha256"] is None and not (c.get("index") or {}).get("sha256")))


def coverage(plan, jobs, rows, configs):
    """Failure counts; the original runner's coverage plus split, trajectory, residency and slot-identity checks.

    Every slot is anchored to the plan, not only to the run configuration: a reused slot must name the original
    checkpoint the plan pins, a new one its training run from T2's matrix and an audited index.
    """
    fails = Counter(R.coverage(plan, jobs, rows, configs))
    if plan.get("split") != ("final" if plan.get("purpose") == "final" else "validation"):
        fails["plan_split_purpose_mismatch"] += 1
    for config in configs.values():
        if config.get("plan_id") != plan["plan_id"]:
            continue
        if config.get("split") != plan["split"]:
            fails["run_config_wrong_split"] += 1
        for sid, c in config.get("checkpoint_slots", {}).items():
            s = plan["slots"].get(sid)
            if s is None or slot_problem(s, c):
                fails["checkpoint_not_in_plan"] += 1
    shas, strata = defaultdict(set), defaultdict(set)
    for r in rows:
        if r.get("plan_id") == plan["plan_id"] and r.get("split") != plan["split"]:
            fails["row_wrong_split"] += 1
        if r.get("status") != "ok":
            continue
        strata[r["case_id"]].add(r.get("position_stratum"))
        if r["schedule_id"] is not None:
            caps, trace = plan["trajectories"].get(r["schedule_id"]), r["prefix_trace"]
            if (caps is None or [x["capacity"] for x in trace] != caps
                    or [x["resident_tokens_after_append"] for x in trace] != S.residency(caps)):
                fails["wrong_trajectory"] += 1
        if r["checkpoint_slot"]:
            shas[r["checkpoint_slot"]].add(r.get("checkpoint_sha256"))
            s = plan["slots"].get(r["checkpoint_slot"], {})
            if ((r.get("training_stage"), r.get("training_setting"), r.get("policy_seed"))
                    != (s.get("stage"), s.get("regime"), s.get("policy_seed"))):
                fails["wrong_slot_identity"] += 1
            if s.get("checkpoint_sha256") not in (None, r.get("checkpoint_sha256")):
                fails["not_the_reused_checkpoint"] += 1
    fails["slot_with_several_checkpoints"] = sum(len(v) > 1 for v in shas.values())
    fails["inconsistent_stratum"] = sum(len(v) > 1 or None in v for v in strata.values())
    return dict(fails)


def load_rows(scored, run_configs):
    """Scored rows and run configurations; a file name may not stand for two different configurations."""
    rows = [r for p in scored for r in read_jsonl(p)]
    configs = {}
    for p in map(Path, run_configs):
        for f in (sorted(p.glob("run_config_*.json")) if p.is_dir() else [p]):
            config = load_json(f)
            if configs.setdefault(f.name, config) != config:
                raise SystemExit(f"Two different run configurations are named {f.name}")
    return rows, configs


def cmd_check(args):
    plan, jobs = load_plan(args.plan)
    rows, configs = load_rows(args.scored, args.run_configs)
    fails = coverage(plan, jobs, rows, configs)
    report = {"plan_id": plan["plan_id"], "jobs": len(jobs), "rows": len(rows), "failures": fails,
              "pass": not any(fails.values())}
    if args.output:
        dump_json(args.output, report)
    print(json.dumps(report, indent=1))
    if not report["pass"]:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--split", choices=["development", "final"], required=True)
    p.add_argument("--output", help="default for final: artifacts/t3_supp/final_plan.json")
    p.add_argument("--seeds", type=int, nargs="+", help="development only; default: the three original seeds")
    p.add_argument("--cases", type=int, help="development only: this many cases, spread over the set")
    p.set_defaults(fn=cmd_plan)
    for name, fn in (("preflight", cmd_preflight), ("run", cmd_run)):
        x = sub.add_parser(name)
        x.add_argument("--plan", required=True)
        x.add_argument("--index", action="append", help="main=path or ablation=path; repeat for the new seeds")
        x.add_argument("--checkpoint-root", help="folder holding <run_id>/<file>.pt, for indexes from another machine")
        x.add_argument("--output", required=name == "run")
        x.set_defaults(fn=fn)
        if name == "run":
            x.add_argument("--run-id")
            x.add_argument("--shard", help="i/n")
            x.add_argument("--limit", type=int, help="stop after this many jobs; rerun to continue")
            x.add_argument("--retries", type=int, default=2)
            x.add_argument("--log-every", type=int, default=50)
            x.add_argument("--allow-final", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--plan", required=True)
    s.add_argument("--results", nargs="+", required=True)
    s.add_argument("--output", required=True)
    s.set_defaults(fn=cmd_score)
    c = sub.add_parser("check")
    c.add_argument("--plan", required=True)
    c.add_argument("--scored", nargs="+", required=True)
    c.add_argument("--run-configs", nargs="+", required=True)
    c.add_argument("--output")
    c.set_defaults(fn=cmd_check)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
