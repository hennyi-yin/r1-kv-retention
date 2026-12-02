"""T2/T3 prefix-only integration: prepare, gate, train, diagnose, audit, queue.

Legacy t2-v1 remains independently reproducible. Final labels are never opened.
"""
import argparse
import json
import os
from pathlib import Path
import sys

from t2.protocol import digest
from t2v2.contract import VERSION, SCHEDULES, matrix, source_identity, validate
from t2v2.training import file_hash, load_policy, train, write


def prepare(output, precision):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    jobs = matrix("pilot", precision)+matrix("main", precision)
    for config in jobs:
        write(output/(config["run_id"]+".json"), validate(config))
    write(output/"manifest.json", {"schema_version": VERSION,
        "status": "candidate_not_frozen", "main_jobs": 9, "pilot_jobs": 3,
        "source": source_identity(), "final_split_open": False,
        "optional_ablation": "deferred_until_core_nine_runs_and_diagnostics_complete",
        "jobs": [{"run_id": c["run_id"], "sha256": digest(c)} for c in jobs]})
    write(output/"evaluation_contract.json", {"schema_version": VERSION,
        "schedules": SCHEDULES, "timing_endpoint": "late-minus-early",
        "validation_schedules_for_selection": ["fixed_448", "id_shock"],
        "scorer_version": jobs[0]["scorer_version"], "prompt_version":jobs[0]["prompt_version"], "prefix_freeze": True,
        "training_pool": 256, "train_episodes_candidate": 8192,
        "validation_cases_candidate": 24, "final_cases_T3_proposed": 96,
        "final_split_open": False, "freeze_pending": ["v2_pilot", "resource_queue", "T1_T3_review"]})
    return {"output": str(output), "pilot_jobs": 3, "main_jobs": 9}


def diagnose(checkpoint, gate_path, output, count, schedules):
    import torch
    from t2.policy import Retainer
    from t2v2.backend import Backend
    from t2v2.runtime import METHODS
    from t2v2.tasks import score, synthetic
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    backend = Backend(gate_path)
    device = next(backend.model.parameters()).device
    policy, data = load_policy(checkpoint, device, backend.identity)
    initial_path = Path(checkpoint).parent/"initial.pt"
    initial, _ = load_policy(initial_path, device, backend.identity)
    for p in [policy, initial]: p.action_diagnostics = None
    cases = [synthetic(backend.tokenizer, "validation", i, cue=data["config"]["prompt_version"].endswith("-code-cue")) for i in range(count)]
    methods = ["rl", "untrained", "position_only", "sink_recent", "k_norm", "k_norm_min_diag", "random", "full_cache"]
    records, summaries = [], []
    # Full-cache once per case, outside the constrained schedule ranking.
    with torch.no_grad():
        for method in methods:
            for schedule in (["fixed_448"] if method == "full_cache" else schedules):
                group = []
                for case, label in cases:
                    chosen = initial if method == "untrained" else policy
                    row, _, _ = backend.run(case, schedule, method, chosen,
                        history_features=data["config"]["history_features"], detailed=method in ["rl","untrained"],
                        synchronized_timing=True)
                    reward = score(row["prediction_raw"], label["gold_aliases"], case["task_id"])
                    evidence = set(range(*label["evidence_token_span"]))
                    kept = set(row["prefix_kept_positions"])
                    row.update(reward=reward, training_setting=data["config"]["regime"] if method in ["rl","untrained"] else None,
                        policy_seed=data["config"]["policy_seed"] if method in ["rl","untrained"] else None,
                        checkpoint_id=("initial" if method=="untrained" else file_hash(checkpoint)) if method in ["rl","untrained"] else None,
                        evidence_all_tokens_kept=evidence.issubset(kept),
                        evidence_fraction_kept=len(evidence&kept)/len(evidence),
                        scorer_version=data["config"]["scorer_version"], case_manifest_id=digest(cases),
                        run_config_id=data["config_sha256"], model_revision=data["config"]["model_revision"])
                    records.append(row); group.append(row)
                    print(json.dumps({"method":method,"schedule":schedule,"case":case["case_id"],"reward":reward}),flush=True)
                summaries.append({"method": method, "schedule_id": schedule, "n": count,
                    "accuracy": sum(r["reward"] for r in group)/count,
                    "evidence_all_kept": sum(r["evidence_all_tokens_kept"] for r in group)/count})
    (output/"episodes.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records), encoding="utf-8")
    write(output/"summary.json", {"schema_version": VERSION, "scope": "validation-only diagnostics, not final inference",
        "source": source_identity(), "checkpoint_sha256": file_hash(checkpoint), "backend": backend.identity,
        "rows": summaries, "independent_cases": count, "episodes": len(records),
        "query_policy_calls": sum(r["query_policy_calls"] for r in records),
        "query_evictions": sum(r["query_evictions"] for r in records), "final_split_open": False})
    return {"output": str(output), "independent_cases": count, "episodes": len(records)}


def queue(config_dir, runs_dir, gate_path, stage, resume, freeze_path=None, max_updates=None):
    from t2v2.backend import Backend
    from t2v2.handoff import audit
    config_dir, runs_dir = Path(config_dir), Path(runs_dir)
    configs = [validate(json.loads(p.read_text(encoding="utf-8"))) for p in sorted(config_dir.glob(f"v2-{stage}-*.json"))]
    # Matrix validation is performed even if no checkpoints exist.
    audit(config_dir, runs_dir, stage)
    if stage == "main":
        if freeze_path is None:
            raise ValueError("Main queue requires a concrete reviewed freeze.json; use pilot first")
        frozen = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
        expected = {c["run_id"]:digest(c) for c in configs}
        if frozen.get("schema_version") != VERSION or frozen.get("config_sha256") != expected or frozen.get("source") != source_identity():
            raise ValueError("Freeze does not match current matrix/source")
        if not all(frozen.get(k) is True for k in ["v2_pilot_pass", "runtime_budget_reviewed", "T1_T3_contract_reviewed"]):
            raise ValueError("Main training freeze lacks concrete pilot/resource/integration review")
    backend = Backend(gate_path)
    runs_dir.mkdir(parents=True, exist_ok=True)
    for config in configs:
        current = audit(config_dir, runs_dir, stage)
        item = next(r for r in current["checkpoints"] if r["run_id"]==config["run_id"])
        if item["status"] == "complete":
            saved = json.loads((runs_dir/config["run_id"]/"manifest.json").read_text(encoding="utf-8"))
            if saved["source"] != source_identity() or saved["backend"] != backend.identity:
                raise ValueError("Completed run belongs to a different source/environment")
            continue
        train(config, backend, runs_dir/config["run_id"], resume=resume, max_updates=max_updates)
        write(runs_dir/"checkpoint_index.json", audit(config_dir, runs_dir, stage))
    return audit(config_dir, runs_dir, stage)


def evaluate_cases(checkpoint, gate_path, inputs_path, labels_path, output, methods, schedules):
    """T3 can supply its own tokenized validation cases without changing the runner."""
    import torch
    from t2v2.backend import Backend
    from t2v2.tasks import validate_pair, score, scorer_version
    inputs = [json.loads(s) for s in Path(inputs_path).read_text(encoding="utf-8").splitlines()]
    labels = [json.loads(s) for s in Path(labels_path).read_text(encoding="utf-8").splitlines()]
    def key(row):return (row["task_id"],row["split"],row["case_id"])
    if len({key(c) for c in inputs})!=len(inputs) or len({key(l) for l in labels})!=len(labels):
        raise ValueError("Duplicate input or label keys")
    by_key={key(l):l for l in labels}
    if not inputs or set(map(key,inputs))!=set(by_key):
        raise ValueError("Missing or extra scoring labels")
    for c in inputs:validate_pair(c,by_key[key(c)])
    for c in inputs:
        label=by_key[key(c)]
        if c.get("prompt_version") and label.get("prompt_version") and c["prompt_version"] != label["prompt_version"]:
            raise ValueError("Input and label prompt_version conflict")
        if c["task_id"] == "squad_qa" and not (c.get("prompt_version") or label.get("prompt_version")):
            raise ValueError("Natural QA requires its actual prompt_version")
    if any(c["split"]!="validation" for c in inputs):
        raise ValueError("This integration evaluator only accepts validation, never final")
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    backend=Backend(gate_path)
    policy,data=load_policy(checkpoint,next(backend.model.parameters()).device,backend.identity)
    policy.action_diagnostics=None
    case_manifest_id=digest(inputs)
    results=[]
    with torch.no_grad():
        for method in methods:
            for schedule in (["fixed_448"] if method=="full_cache" else schedules):
                for case in inputs:
                    label=by_key[key(case)]
                    row,_,_=backend.run(case,schedule,method,policy,
                        history_features=data["config"]["history_features"],synchronized_timing=True)
                    row.update(reward=score(row["prediction_raw"],label["gold_aliases"],case["task_id"]),
                        scorer_version=scorer_version(case["task_id"]),
                        prompt_version=case.get("prompt_version") or label.get("prompt_version") or data["config"]["prompt_version"],
                        training_setting=data["config"]["regime"] if method=="rl" else None,
                        policy_seed=data["config"]["policy_seed"] if method=="rl" else None,
                        checkpoint_id=file_hash(checkpoint) if method=="rl" else None,
                        case_manifest_id=case_manifest_id,run_config_id=data["config_sha256"],
                        model_revision=data["config"]["model_revision"],code_source=source_identity())
                    results.append(row)
    (output/"episodes.jsonl").write_text("".join(json.dumps(r)+"\n" for r in results), encoding="utf-8")
    result={"schema_version":VERSION,"episodes":len(results),"independent_cases":len(inputs),
        "inputs_sha256":file_hash(inputs_path),"labels_sha256":file_hash(labels_path),
        "final_split_open":False,"backend":backend.identity,"natural_dataset_construction_complete":False}
    write(output/"manifest.json",result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda","mps"], default="cuda")
    parser.add_argument("--precision", choices=["fp16","bf16"], default="fp16")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["prepare","gate"]:
        sub.add_parser(name).add_argument("--output", required=True)
    t = sub.add_parser("train")
    t.add_argument("--config", required=True);t.add_argument("--gate", required=True);t.add_argument("--output", required=True)
    t.add_argument("--resume", action="store_true");t.add_argument("--max-updates", type=int)
    d = sub.add_parser("diagnose")
    d.add_argument("--checkpoint", required=True);d.add_argument("--gate", required=True);d.add_argument("--output", required=True)
    d.add_argument("--cases", type=int, default=6)
    d.add_argument("--schedules", nargs="+", default=["early_drop","late_drop"])
    e=sub.add_parser("evaluate-cases")
    for name in ["checkpoint","gate","inputs","labels","output"]:e.add_argument("--"+name,required=True)
    e.add_argument("--methods",nargs="+",choices=["rl","sink_recent","k_norm","random","full_cache"],default=["rl","sink_recent","k_norm","random","full_cache"])
    e.add_argument("--schedules",nargs="+",default=["early_drop","late_drop"])
    for name in ["audit","queue"]:
        a = sub.add_parser(name)
        a.add_argument("--configs", required=True);a.add_argument("--runs", required=True)
        a.add_argument("--stage", choices=["pilot","main"], default="main")
        if name=="audit":a.add_argument("--output", required=True)
        else:
            a.add_argument("--gate", required=True);a.add_argument("--resume", action="store_true")
            a.add_argument("--freeze");a.add_argument("--max-updates", type=int)
    args = parser.parse_args()
    os.environ["R1_DEVICE"] = args.device
    os.environ["R1_PRECISION"] = args.precision
    if getattr(args,"max_updates",None) is not None and args.max_updates<1:
        parser.error("--max-updates must be positive")
    if args.command=="prepare": result=prepare(args.output,args.precision)
    elif args.command=="gate":
        from t2v2.backend import gate
        result=gate(args.output)
    elif args.command=="train":
        from t2v2.backend import Backend
        result=train(json.loads(Path(args.config).read_text(encoding="utf-8")),Backend(args.gate),args.output,args.resume,args.max_updates)
    elif args.command=="diagnose":
        if not 1<=args.cases<=1000 or len(set(args.schedules))!=len(args.schedules):
            parser.error("Invalid case count or duplicate schedules")
        result=diagnose(args.checkpoint,args.gate,args.output,args.cases,args.schedules)
    elif args.command=="evaluate-cases":
        result=evaluate_cases(args.checkpoint,args.gate,args.inputs,args.labels,args.output,args.methods,args.schedules)
    elif args.command=="audit":
        from t2v2.handoff import audit
        result=audit(args.configs,args.runs,args.stage);write(args.output,result)
    else:result=queue(args.configs,args.runs,args.gate,args.stage,args.resume,args.freeze,args.max_updates)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if args.command=="audit" and not result["pass"]:sys.exit(2)


if __name__=="__main__":main()
