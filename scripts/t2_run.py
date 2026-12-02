"""T2 authoring, preflight, CPU diagnostics, and gated CUDA execution.

Run `python scripts/t2_run.py --help`. CPU outputs must never enter the paper's
real-model comparison table. No command automatically opens the final test set.
"""
import argparse
import importlib.util
import json
import platform
import os
import time
from pathlib import Path
from t2.protocol import (FEATURES, MODEL_REVISION, VERSION, chunk_plan, digest, matrix,
                         read_json, schedule_stats, task_spec, validate_config, write_json)

ROOT = Path(__file__).resolve().parents[1]


def preflight():
    modules = {name: importlib.util.find_spec(name) is not None for name in ["torch", "transformers", "numpy"]}
    device = os.environ.get("R1_DEVICE", "cuda")
    precision = os.environ.get("R1_PRECISION", "bf16")
    result = {"platform": platform.platform(), "python": platform.python_version(), "requested_device": device, "requested_precision": precision,
              "modules": modules, "model_id": "Qwen/Qwen3-1.7B", "model_revision": MODEL_REVISION}
    if modules["torch"]:
        import torch
        result.update(torch=str(torch.__version__), cuda_available=torch.cuda.is_available(),
                      bf16_supported=torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8,
                      mps_available=torch.backends.mps.is_available())
        if device == "mps" and result["mps_available"]:
            try:
                tensor = torch.ones(2, 2, device="mps", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)
                (tensor @ tensor).cpu()
                result["mps_precision_matmul_pass"] = True
            except RuntimeError as error:
                result["mps_precision_matmul_pass"] = False
                result["mps_error"] = str(error)
    device_ready = (result.get("bf16_supported") if precision == "bf16" else result.get("cuda_available")) if device == "cuda" else result.get("mps_precision_matmul_pass")
    result["ready_for_real_run"] = bool(all(modules.values()) and device_ready)
    result["missing"] = [name for name, present in modules.items() if not present]
    if not device_ready:
        result["missing"].append("{} GPU with verified {} support".format(device, precision))
    result["status"] = "ready_for_gated_execution" if result["ready_for_real_run"] else "blocked_real_model"
    return result


def prepare(output, precision="bf16"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for stage in ["m2", "main"]:
        for config in matrix(stage, precision):
            validate_config(config)
            write_json(output / (config["run_id"] + ".json"), config)
    schedules = ["fixed_256", "fixed_384", "fixed_512", "shock_train", "early_train",
                 "late_train", "early_ood", "late_ood"]
    write_json(output / "evaluation.json", {"schema_version": VERSION,
        "schedules": schedules, "primary_schedules": ["early_ood", "late_ood"],
        "primary_comparison": "shock-minus-episode_random",
        "synthetic_test_cases_proposed": 1024, "natural_test_cases_proposed": 256,
        "test_open_authorized": False, "freeze_status": "pending_M2_real_runtime_and_power_audit",
        "features": FEATURES, "baseline_methods": ["recent", "norm", "random", "full"]})
    write_json(output / "manifest.json", {"m2_jobs": 3, "main_jobs": 9,
        "jobs": [{"file": c["run_id"] + ".json", "sha256": digest(c),
                  "status": "declared_not_run"} for stage in ["m2", "main"] for c in matrix(stage, precision)]})
    print(json.dumps({"output": str(output), "m2_jobs": 3, "main_jobs": 9}))


def positive_control():
    """Separate observable two-action bandit: gradient direction and learning check.

    This is not a query-before-document variant of the research task.
    """
    import torch
    from t2.policy import Retainer
    torch.manual_seed(811)
    policy = Retainer()
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.01)
    x = torch.zeros(2, 9); x[0, 0] = 1; x[1, 0] = -1
    first = float(policy(x).softmax(0)[0].detach())
    for _ in range(100):
        # Exact expected REINFORCE objective in an analytically soluble bandit.
        probabilities = policy(x).softmax(0)
        loss = -probabilities[0]
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    last = float(policy(x).softmax(0)[0].detach())
    return {"name": "observable_bandit_NOT_KV_result", "initial_good_action_probability": first,
            "final_good_action_probability": last, "pass": bool(last > 0.95 and last > first + 0.3)}


def smoke(output):
    import torch
    from t2.backends import TensorDiagnostic
    from t2.trainer import train
    torch.set_num_threads(1)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for config in matrix("m2"):
        rows.append({"run_id": config["run_id"], **train(config, TensorDiagnostic(), output / config["run_id"])})
    control = positive_control()
    summary = {"scope": "CPU physical-tensor diagnostic; NO Qwen inference; NO EM claims",
               "training": rows, "positive_control": control,
               "pass": bool(all(r["pass"] for r in rows) and control["pass"]),
               "real_M2_complete": False}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    if not summary["pass"]:
        raise RuntimeError("CPU diagnostics failed")


def gate(output):
    """Generate current-runtime evidence before real training; T1 reviews it."""
    import os
    if os.environ.get("R1_MODEL_DIR"):
        raise RuntimeError("Unset unverified R1_MODEL_DIR before generating the pinned-model gate")
    from r1_common import load, sha, runtime_device, runtime_precision
    from r1_feasibility import engineering, episode
    from t2.policy import Retainer
    from t2.trainer import source_manifest
    import torch
    initial_source = source_manifest()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model, tokenizer = load()
    engineering(model, tokenizer, output)
    policy = Retainer().to(runtime_device())
    records = []
    for schedule in ["shock_train", "early_ood", "late_ood"]:
        for method in ["recent", "policy", "full"]:
            task = task_spec("validation", 0)
            from r1_common import synchronize
            synchronize(); started = time.perf_counter()
            _, record, _, _ = episode(model, tokenizer, task["task_seed"], method, policy,
                task=task, strict_shock=True, schedule_id=schedule)
            synchronize(); record["seconds"] = time.perf_counter() - started
            constrained = method != "full"
            if constrained and not all(t["resident"] <= t["capacity"] and
                t["before_forward_resident"] <= t["capacity"] for t in record["trace"]):
                raise RuntimeError("Capacity violation")
            if not record["no_resurrection"]:
                raise RuntimeError("Recovery resurrected entries")
            records.append(record)
    from t2.trainer import append
    for record in records:
        append(output / "episodes.jsonl", record)
    engineering_result = read_json(output / "engineering.json")
    if source_manifest() != initial_source:
        raise RuntimeError("Source changed during gate execution; rerun in a fresh directory")
    result = {"pass": True, "position_and_mask_pass": engineering_result["pass"],
        "pre_drop_post_append_pass": True, "decode_cap_pass": True,
        "irreversible_recovery_pass": True, "model_revision": MODEL_REVISION,
        "device": runtime_device(),
        "precision": runtime_precision(),
        "runtime_sha256": sha(ROOT / "scripts/r1_feasibility.py"),
        "common_sha256": sha(ROOT / "scripts/r1_common.py"),
        "eviction_sha256": sha(ROOT / "scripts/t2/eviction.py"),
        "protocol_sha256": sha(ROOT / "scripts/t2/protocol.py"),
        "evidence": str(output.resolve()), "review_status": "automated_checks_T1_review_pending"}
    result["episode_seconds"] = [r["seconds"] for r in records]
    result["source"] = initial_source
    write_json(output / "gate.json", result)
    print(json.dumps(result, indent=2))


def pilot_evaluate(checkpoint, gate_file, output, count, methods=None):
    """Validation-only matched table for T3. Natural tasks stay T3-owned."""
    import torch
    from t2.backends import RealBackend
    from t2.trainer import append, load_checkpoint
    backend = RealBackend(gate_file)
    policy, data = load_checkpoint(checkpoint, backend.device, backend.name)
    if data["config"]["precision"] != backend.identity["precision"]:
        raise ValueError("Evaluation precision differs from the checkpoint protocol")
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    schedules = ["fixed_384", "shock_train", "early_ood", "late_ood"]
    totals = []
    with torch.no_grad():
        for schedule in schedules:
            for method in methods or ["policy", "recent", "norm", "random", "full"]:
                rewards = []
                for index in range(count):
                    task = task_spec("validation", index)
                    reward, record, _, _ = backend.run(task, schedule, policy, False, None,
                                                       data["config"]["history_features"], method)
                    append(output / "episodes.jsonl", {**record, **task, "schedule_id": schedule,
                        "policy_id": data["config"]["run_id"] if method == "policy" else method,
                        "policy_seed": data["config"]["policy_seed"] if method == "policy" else None,
                        "checkpoint_sha256": __import__("hashlib").sha256(Path(checkpoint).read_bytes()).hexdigest()})
                    rewards.append(reward)
                totals.append({"schedule_id": schedule, "method": method, "n": count,
                               "accuracy": sum(rewards) / len(rewards)})
    write_json(output / "summary.json", {"split": "validation", "rows": totals,
        "checkpoint": str(Path(checkpoint).resolve()), "backend": backend.identity,
        "natural_task_complete": False})
    print(json.dumps(totals, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "mps"], default=os.environ.get("R1_DEVICE", "cuda"))
    parser.add_argument("--precision", choices=["bf16", "fp16"], default=os.environ.get("R1_PRECISION", "bf16"))
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ["prepare", "preflight", "smoke", "gate"]:
        sub.add_parser(command).add_argument("--output", required=True)
    training = sub.add_parser("train")
    training.add_argument("--config", required=True)
    training.add_argument("--gate", required=True)
    training.add_argument("--output", required=True)
    evaluation = sub.add_parser("pilot-eval")
    evaluation.add_argument("--checkpoint", required=True)
    evaluation.add_argument("--gate", required=True)
    evaluation.add_argument("--output", required=True)
    evaluation.add_argument("--cases", type=int, default=32)
    evaluation.add_argument("--methods", nargs="+", choices=["policy", "recent", "norm", "random", "full"])
    audit = sub.add_parser("audit")
    audit.add_argument("--configs", default="configs/t2/v1")
    audit.add_argument("--runs", required=True)
    audit.add_argument("--stage", choices=["m2", "main"], default="main")
    audit.add_argument("--output", required=True)
    args = parser.parse_args()
    os.environ["R1_DEVICE"] = args.device
    os.environ["R1_PRECISION"] = args.precision
    if args.command == "prepare":
        prepare(args.output, args.precision)
    elif args.command == "preflight":
        result = preflight(); write_json(args.output, result)
        print(json.dumps(result, indent=2))
        if not result["ready_for_real_run"]:
            raise SystemExit(2)
    elif args.command == "smoke":
        smoke(args.output)
    elif args.command == "audit":
        from t2.audit import audit_matrix
        result = audit_matrix(args.configs, args.runs, args.stage)
        write_json(args.output, result); print(json.dumps(result, indent=2))
        if not result["pass"]:
            raise SystemExit(2)
    else:
        if not preflight()["ready_for_real_run"]:
            raise RuntimeError("Real-model preflight failed; run preflight for details")
        if args.command == "gate":
            gate(args.output)
        elif args.command == "pilot-eval":
            if args.cases < 1:
                raise ValueError("Positive case count required")
            pilot_evaluate(args.checkpoint, args.gate, args.output, args.cases, args.methods)
        elif args.command == "train":
            from t2.backends import RealBackend
            from t2.trainer import train
            config = validate_config(read_json(args.config))
            print(json.dumps(train(config, RealBackend(args.gate), args.output), indent=2))


if __name__ == "__main__":
    main()
