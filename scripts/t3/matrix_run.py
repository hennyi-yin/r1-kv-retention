"""Run a T3 job matrix with the T3 runtime: one resumable command for the final evaluation.

Input is the exported job matrix (``t3_run.py matrix``) and T2's checkpoint index. Before any episode the
runner checks the matrix hash, the input files against the frozen manifests, every checkpoint file against
its index hash, the RL slot mapping, and every random job's seed against the T3 convention. Each output row
carries the job's identity plus the checkpoint's id, training setting, policy seed and file hash, so
``score`` and ``check --matrix`` can verify completeness and provenance without the runner's logs.
"""

import json
import platform
import time
import traceback
from collections import Counter
from pathlib import Path

from .common import (MODEL_REVISION, ROOT, append_jsonl, dump_json, git_state, load_json, load_tokenizer,
                     model_identity, obj_hash, read_jsonl, sha256_file, sha256_text, source_hashes,
                     tokenizer_identity)
from .runtime import case_random_seed

ART = ROOT / "artifacts" / "t3_m2"


def slot_name(k, total):
    return f"<T2 checkpoint index entry {k}/{total}>"


def resolve_checkpoints(index_path, base, decisions):
    """Map RL slots to the index's main entries (index order) and verify files, settings and balance."""
    index = load_json(index_path)
    native = index.get("schema_version") in ["t2-t3-prefix-v2", "t2-t3-prefix-v3"]
    if native and index.get("stage") != "main":
        raise SystemExit("Pilot checkpoints cannot fill the final nine-main-policy matrix")
    main = index["checkpoints"] if native else [c for c in index["checkpoints"] if c.get("role") == "main"]
    if native and (not index.get("pass") or any(c.get("status") != "complete" for c in main)):
        raise SystemExit("Native T2 main checkpoint audit is incomplete; no pilot/withdrawn checkpoint substitution")
    settings = decisions.get("training_settings", ["fixed", "episode_random", "shock"])
    per = decisions.get("rl_checkpoints_per_setting", 3)
    if len(main) != per * len(settings):
        raise SystemExit(f"Checkpoint index has {len(main)} main entries; the matrix needs {per * len(settings)}")
    count = Counter(c["training_setting"] for c in main)
    if count != Counter({s: per for s in settings}):
        raise SystemExit(f"Main checkpoints are not {per} per setting {settings}: {dict(count)}")
    if len({c["checkpoint_id"] for c in main}) != len(main):
        raise SystemExit("Duplicate checkpoint_id in the index")
    if len({(c["training_setting"], c["policy_seed"]) for c in main}) != len(main):
        raise SystemExit("Duplicate training setting/seed in the main matrix")
    slots = {}
    for k, c in enumerate(main, 1):
        path = (Path(base) / c["checkpoint_path" if native else "checkpoint"]).resolve()
        if not path.exists():
            raise SystemExit(f"Missing checkpoint file {path}")
        sha = sha256_file(path)
        if sha != c["checkpoint_sha256"]:
            raise SystemExit(f"Checkpoint hash mismatch for {c['checkpoint_id']}")
        if native:
            if index["schema_version"] == "t2-t3-prefix-v3":
                from t2v3.training import load_policy
            else:
                from t2v2.training import load_policy
            _, payload = load_policy(path)
            if payload["schema_version"] != index["schema_version"]:
                raise SystemExit("Checkpoint schema differs from matrix index")
            if index["schema_version"] == "t2-t3-prefix-v3" and (payload["backend"].get("mock_NOT_LLM") or payload["backend"].get("backend") != "qwen_cuda"):
                raise SystemExit("CPU/mock checkpoints cannot populate the v3 final matrix")
            config = payload["config"]
            if config["stage"] != "main" or config["regime"] != c["training_setting"] or config["policy_seed"] != c["policy_seed"]:
                raise SystemExit("Native checkpoint payload is not the declared main setting/seed")
            if payload["config_sha256"] != c["config_sha256"] or payload["completed_updates"] != c["selection_update"] or payload["backend"] != c["backend"]:
                raise SystemExit("Native checkpoint payload differs from its audited index")
        slots[slot_name(k, len(main))] = {"path": path, "checkpoint_id": c["checkpoint_id"],
                                          "training_setting": c["training_setting"], "policy_seed": c["policy_seed"],
                                          "checkpoint_sha256": sha,
                                          "precision": c.get("backend",{}).get("precision") if native else None}
    return slots, {"path": str(Path(index_path).as_posix()), "sha256": sha256_file(index_path),
                   "main_count": len(main)}


def load_inputs(meta):
    cases = {}
    for pv, rel in meta["inputs"].items():
        path = ROOT / rel
        if not path.exists():
            hint = "run `t3_run.py materialize-final` first" if meta["split"] == "final" else "check the artifact"
            raise SystemExit(f"Missing inputs {rel}; {hint}")
        rows = read_jsonl(path)
        if meta["split"] == "final":
            frozen = load_json(ART / "final_manifest" / f"{pv}.json")
            got = "sha256:" + sha256_text(json.dumps(rows, separators=(",", ":"), sort_keys=True))
            if got != frozen["inputs_hash"]:
                raise SystemExit(f"{rel} does not match the frozen manifest; rerun `t3_run.py materialize-final`")
        for c in rows:
            if c["prompt_version"] != pv:
                raise SystemExit(f"{rel} contains prompt_version {c['prompt_version']}")
            cases[(c["case_id"], pv)] = c
    return cases


def run_matrix(args):
    import torch
    from .common import load_model
    from .policy import load_checkpoint
    from .runtime import run_episode

    meta = load_json(args.matrix)
    if "split" not in meta or "inputs" not in meta:
        raise SystemExit("Matrix predates the runner; re-export it with `t3_run.py matrix`")
    jobs = read_jsonl(Path(args.matrix).with_suffix(".jobs.jsonl.gz"))
    if obj_hash(jobs) != meta["matrix_hash"]:
        raise SystemExit("Job list does not match the matrix hash")
    if meta["split"] == "final" and not args.allow_final:
        raise SystemExit("This is the frozen final matrix; pass --allow-final to run it")
    git = git_state()
    if meta["split"] == "final" and git["dirty_tracked_sources"] and not args.allow_dirty:
        raise SystemExit("Tracked sources have uncommitted changes; final rows must come from a committed version")
    decisions = load_json(ART / "freeze.json")["decisions"]
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        if not 1 <= i <= n:
            raise SystemExit("--shard must be i/n with 1 <= i <= n")
        jobs = jobs[i - 1::n]
    if args.limit:
        jobs = jobs[:args.limit]

    for j in jobs:
        if j["method_id"] == "random" and j["random_case_seed"] != case_random_seed(j["case_id"]):
            raise SystemExit(f"Random seed in the matrix differs from the T3 convention for {j['case_id']}")
    cases = load_inputs(meta)
    missing = {(j["case_id"], j["prompt_version"]) for j in jobs} - set(cases)
    if missing:
        raise SystemExit(f"{len(missing)} job cases are absent from the inputs, e.g. {sorted(missing)[:3]}")

    slots, index_info = {}, None
    if any(j["method_id"] == "rl" for j in jobs):
        if not args.checkpoint_index:
            raise SystemExit("RL jobs need --checkpoint-index")
        slots, index_info = resolve_checkpoints(args.checkpoint_index, args.checkpoint_base
                                                or Path(args.checkpoint_index).parent, decisions)
        unknown = {j["checkpoint"] for j in jobs if j["method_id"] == "rl"} - set(slots)
        if unknown:
            raise SystemExit(f"Matrix names RL slots the index cannot fill: {sorted(unknown)}")

    precision = getattr(args, "precision", "bf16")
    if any(c["precision"] not in [None, precision] for c in slots.values()):
        raise SystemExit("Checkpoint precision differs from --precision; no undeclared precision transfer")
    if args.verify_only:
        print(json.dumps({"verified": True, "split": meta["split"], "matrix_hash": meta["matrix_hash"],
                          "jobs": len(jobs), "cases": len(cases), "git": git, "checkpoint_index": index_info,
                          "checkpoint_slots": {s: c["checkpoint_id"] for s, c in slots.items()}}, indent=1))
        return
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / "results.jsonl"
    done = set()
    if results_path.exists():
        done = {(r["case_id"], r["prompt_version"], r["method_id"], r.get("schedule_id"), r.get("checkpoint_id"))
                for r in read_jsonl(results_path) if r["status"] == "ok"}

    tok = load_tokenizer()
    model = load_model(precision=precision)
    policies = {}
    for slot, c in slots.items():
        policy, info = load_checkpoint(str(c["path"]), "cuda")
        if info["checkpoint_sha256"] != c["checkpoint_sha256"] or info["checkpoint_id"] != c["checkpoint_id"]:
            raise SystemExit(f"Loaded checkpoint identity differs from the index for {slot}")
        if info["training_setting"] not in (None, c["training_setting"]):
            raise SystemExit(f"Checkpoint config setting differs from the index for {slot}")
        policies[slot] = policy

    run_id = args.run_id or f"{meta['split']}-matrix"
    config = {"run_id": run_id, "matrix": str(Path(args.matrix).as_posix()), "matrix_hash": meta["matrix_hash"],
              "split": meta["split"], "freeze_id": meta["freeze_id"], "shard": args.shard, "limit": args.limit, "precision": precision,
              "jobs_in_this_run": len(jobs), "inputs": meta["inputs"], "checkpoint_index": index_info,
              "checkpoint_slots": {s: {k: v for k, v in c.items() if k != "path"} for s, c in slots.items()},
              "git": git, "sources": source_hashes(), "model": model_identity(), "tokenizer": tokenizer_identity(tok),
              "torch": torch.__version__, "transformers": __import__("transformers").__version__,
              "gpu": torch.cuda.get_device_name(), "python": platform.python_version(),
              "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    config_path = out / f"run_config_{run_id}{'_shard' + args.shard.replace('/', 'of') if args.shard else ''}.json"
    if results_path.exists():
        if not config_path.exists(): raise SystemExit("Existing results lack the matching run configuration; use a fresh output")
        previous = load_json(config_path)
        identity_keys = ["run_id", "matrix_hash", "precision", "inputs", "checkpoint_index", "checkpoint_slots", "sources", "model", "tokenizer", "torch", "transformers", "gpu"]
        if any(previous.get(k) != config.get(k) for k in identity_keys):
            raise SystemExit("Resume provenance differs (source/data/checkpoint/model/precision); use a fresh output")
    dump_json(config_path, config)
    todo = [j for j in jobs if (j["case_id"], j["prompt_version"], j["method_id"], j["schedule_id"],
                                slots[j["checkpoint"]]["checkpoint_id"] if j["method_id"] == "rl" else None) not in done]
    print(f"{len(jobs)} jobs in this run, {len(jobs) - len(todo)} already complete", flush=True)
    for n, j in enumerate(todo):
        ck = slots.get(j["checkpoint"]) if j["method_id"] == "rl" else None
        base = {"run_id": run_id, "run_config_id": config_path.name, "job_matrix_hash": meta["matrix_hash"],
                "checkpoint_id": ck and ck["checkpoint_id"], "training_setting": ck and ck["training_setting"],
                "policy_seed": ck and ck["policy_seed"], "checkpoint_sha256": ck and ck["checkpoint_sha256"],
                "checkpoint_slot": j["checkpoint"], "code_commit": git["commit"], "model_revision": MODEL_REVISION,
                "case_manifest_id": j["prompt_version"]}
        case = cases[(j["case_id"], j["prompt_version"])]
        try:
            row = run_episode(model, tok, case, j["schedule_id"] or "unconstrained", j["method_id"],
                              policies.get(j["checkpoint"]))
            if j["method_id"] in ("full_cache", "closed_book"):
                row["schedule_id"] = None
            if j["method_id"] == "random" and row["random_case_seed"] != j["random_case_seed"]:
                raise RuntimeError("runtime seed differs from the matrix seed")
            row.update(base)
        except Exception as error:  # infrastructure failure: recorded, stays missing until retried
            row = {**base, "case_id": j["case_id"], "task_id": case["task_id"], "split": case["split"],
                   "prompt_version": j["prompt_version"], "schedule_id": j["schedule_id"], "method_id": j["method_id"],
                   "status": "error", "error": f"{type(error).__name__}: {error}",
                   "traceback": traceback.format_exc(limit=4)}
        append_jsonl(results_path, row)
        if n % args.log_every == 0 or row["status"] != "ok":
            print(json.dumps({k: row.get(k) for k in ["case_id", "method_id", "schedule_id", "checkpoint_id", "status",
                                                       "prediction_raw"]} |
                             {"done": n + 1, "of": len(todo), "ms": round(row.get("timings_ms", {}).get("total", 0))}),
                  flush=True)
