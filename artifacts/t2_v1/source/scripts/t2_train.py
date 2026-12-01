"""Finite T2 training matrix with separate task, order, action and policy seeds."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import time

import torch
from r1_common import ROOT, MODEL_ID, MODEL_REVISION, append, dump, load, metadata, sha
from t2_policy import FEATURES, SCHEMA, RetentionPolicy, load_policy, save_policy
from t2_runtime import BOUNDARY, PROMPT_VERSION, Case, make_case, run_episode, schedule_for, strict_code_reward

SOURCE_FILES = ["scripts/t2_policy.py", "scripts/t2_runtime.py", "scripts/t2_train.py",
                "scripts/r1_common.py", "scripts/r1_feasibility.py"]


def source_hashes():
    return {p: sha(ROOT/p) for p in SOURCE_FILES}


def prepare_cases(tokenizer, destination, count=256, split="train"):
    start = 51000 if split == "train" else 52000
    pairs = [make_case(tokenizer, start+i, split) for i in range(count)]
    hashes = [label["context_hash"] for _, label in pairs]
    if len(hashes) != len(set(hashes)):
        raise RuntimeError("Duplicate contexts")
    destination.mkdir(parents=True, exist_ok=True)
    for name, entries in [("cases.jsonl", [asdict(c) for c, _ in pairs]),
                          ("labels.jsonl", [label for _, label in pairs])]:
        content = "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in entries)
        path = destination/name
        if path.exists() and path.read_text(encoding="utf-8") != content:
            raise RuntimeError("Refusing to change an existing case manifest")
        path.write_text(content, encoding="utf-8")
    dump(destination/"manifest.json", {"split": split, "count": count, "case_seed_start": start,
         "prompt_version": PROMPT_VERSION, "model_revision": MODEL_REVISION,
         "cases_sha256": sha(destination/"cases.jsonl"),
         "labels_sha256": sha(destination/"labels.jsonl"),
         "final_test_generated": False})
    return pairs


def decode_row(tokenizer, row, label):
    row["prediction"] = tokenizer.decode(row["generated_token_ids"], skip_special_tokens=True)
    row["correct"] = bool(strict_code_reward(row["prediction"], label["gold_aliases"]))
    row["format_failure"] = (len(row["prediction"].strip()) != 4 or
                             not all("0" <= c <= "9" for c in row["prediction"].strip()))
    return row


def external_training_cases(cases_path, labels_path, destination, count):
    """Consume the proposed T3 JSONL contract without exposing labels to policy."""
    rows = [json.loads(s) for s in Path(cases_path).read_text(encoding="utf-8").splitlines()]
    labels = [json.loads(s) for s in Path(labels_path).read_text(encoding="utf-8").splitlines()]
    keys = [(r["case_id"], r["task_id"], r["split"]) for r in rows]
    label_keys = [(r["case_id"], r["task_id"], r["split"]) for r in labels]
    if len(keys) != len(set(keys)) or len(label_keys) != len(set(label_keys)) or set(keys) != set(label_keys):
        raise ValueError("Duplicate or unmatched case/label keys")
    if len(rows) != count or any(r["split"] != "train" or r["task_id"] != "synthetic_code" for r in rows):
        raise ValueError("Expected the declared synthetic training pool only")
    by_key = dict(zip(label_keys, labels))
    result = []
    for r, key in zip(rows, keys):
        if len(r["prefix_ids"]) != 1024 or r["decode"]["strategy"] != "greedy":
            raise ValueError("Task does not match the declared prefix and decoding protocol")
        label = by_key[key]
        if not label["gold_aliases"] or any(not strict_code_reward(g, [g]) for g in label["gold_aliases"]):
            raise ValueError("Invalid four-digit scoring labels")
        result.append((Case(**{k: r[k] for k in Case.__dataclass_fields__}), label))
    destination.mkdir(parents=True, exist_ok=True)
    for name, source in [("cases.jsonl", cases_path), ("labels.jsonl", labels_path)]:
        target = destination/name
        if target.exists() and sha(target) != sha(source):
            raise RuntimeError("Refusing to replace external training cases")
        shutil.copyfile(source, target)
    dump(destination/"manifest.json", {"split": "train", "count": count,
         "cases_sha256": sha(destination/"cases.jsonl"), "labels_sha256": sha(destination/"labels.jsonl"),
         "external_case_contract": True, "final_test_generated": False})
    return result


def train_one(model, tokenizer, pairs, config, output, task_hash):
    output = Path(output)
    hashes = source_hashes()
    if (output/"completed.json").exists():
        completed = json.loads((output/"completed.json").read_text(encoding="utf-8"))
        if completed["config"] != config or completed["source_hashes"] != hashes or completed["task_hash"] != task_hash:
            raise RuntimeError("Completed run has incompatible provenance")
        if sha(output/"policy.pt") != completed["checkpoint_sha256"]:
            raise RuntimeError("Completed checkpoint was changed")
        print(json.dumps({"reused_completed": config["run_id"]}), flush=True)
        return completed
    if output.exists() and any(output.iterdir()):
        raise RuntimeError("Use a fresh run directory for interrupted runs")
    output.mkdir(parents=True)
    for rel in SOURCE_FILES:
        target = output/"source"/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/rel, target)
    dump(output/"config.json", config)
    dump(output/"metadata.json", {**metadata("bf16"), "source_hashes": hashes,
         "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
         "task_hash": task_hash, "expected_model_revision": MODEL_REVISION})
    torch.manual_seed(config["policy_seed"])
    policy = RetentionPolicy(config["mask_capacity_delta"]).cuda()
    initial = {k: v.detach().clone() for k, v in policy.named_parameters()}
    optimizer = torch.optim.Adam(policy.parameters(), lr=config["learning_rate"])
    order = list(range(len(pairs)))
    random.Random(config["order_seed"]).shuffle(order)
    baseline = 0.5
    records = []
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for update, case_idx in enumerate(order):
        case, label = pairs[case_idx]
        schedule = schedule_for(config["training_setting"], update)
        policy.train()
        row, logp, entropy = run_episode(model, case, schedule, policy, True,
                                        action_seed=config["action_seed"]+update)
        row = decode_row(tokenizer, row, label)
        if logp is None:
            raise RuntimeError("Training episode has no eviction decisions")
        reward = float(row["correct"])
        # Baseline depends only on earlier trajectories, not this episode's reward.
        advantage = reward-baseline
        loss = -advantage*logp-config["entropy_coefficient"]*entropy
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0))
        if not math.isfinite(grad) or not math.isfinite(float(loss.detach())):
            raise RuntimeError("Non-finite loss or gradient")
        optimizer.step()
        baseline = .9*baseline+.1*reward
        if any(p.grad is not None for p in model.parameters()):
            raise RuntimeError("Frozen LLM acquired gradients")
        row.update(update=update, policy_id=config["run_id"], training_setting=config["training_setting"],
                   policy_seed=config["policy_seed"], action_seed=config["action_seed"]+update,
                   baseline_before=reward-advantage, loss=float(loss.detach()), grad_norm=grad)
        append(output/"episodes.jsonl", row)
        brief = {k: v for k, v in row.items() if k not in
                 ("choices", "prefix_trace", "prefix_positions", "generated_token_ids")}
        append(output/"learning.jsonl", brief)
        records.append(brief)
        if update % 16 == 0 or update == len(order)-1:
            print(json.dumps({"run": config["run_id"], "updates": update+1,
                  "reward_mean": sum(r["correct"] for r in records)/len(records),
                  "seconds": round(time.perf_counter()-start, 1)}), flush=True)
    delta = sum(float((v.detach()-initial[k]).square().sum()) for k, v in policy.named_parameters())**.5
    save_policy(output/"policy.pt", policy, config, {"updates": len(records), "task_hash": task_hash,
                "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
                "boundary": BOUNDARY, "prompt_version": PROMPT_VERSION})
    restored, payload = load_policy(output/"policy.pt", "cuda")
    probe = torch.linspace(-1, 1, 45, device="cuda").reshape(5, 9)
    policy.eval()
    with torch.no_grad():
        checkpoint_exact = torch.equal(policy(probe), restored(probe))
    checks = {"finite_gradients": all(math.isfinite(r["grad_norm"]) for r in records),
              "nonzero_controller_delta": delta > 0, "checkpoint_exact_logits": checkpoint_exact,
              "llm_frozen": all(not p.requires_grad for p in model.parameters()),
              "llm_gradient_count": sum(p.grad is not None for p in model.parameters()),
              "prefix_only": all(r["policy_calls_after_prefix"] == 0 and r["evictions_after_prefix"] == 0 for r in records),
              "all_nonresurrection_checks_pass": all(r["no_resurrection"] for r in records)}
    if not all(v for k, v in checks.items() if k != "llm_gradient_count") or checks["llm_gradient_count"] != 0:
        raise RuntimeError("Training integrity failed")
    summary = {"config": config, "source_hashes": hashes, "task_hash": task_hash,
               "checkpoint_sha256": sha(output/"policy.pt"), "updates": len(records),
               "correct": sum(r["correct"] for r in records),
               "format_failures": sum(r["format_failure"] for r in records),
               "controller_delta_l2": delta, "checks": checks,
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
               "wall_seconds": time.perf_counter()-start,
               "mean_nominal_capacity": sum(r["nominal_budget"] for r in records)/(1024*len(records)),
               "mean_realized_prefix_occupancy": sum(r["realized_prefix_occupancy"] for r in records)/(1024*len(records)),
               "mean_action_normalized_entropy": sum(r["action_normalized_entropy"] for r in records)/len(records)}
    dump(output/"completed.json", summary)
    print(json.dumps({"completed": config["run_id"], "correct": summary["correct"],
                      "controller_delta_l2": delta, "seconds": summary["wall_seconds"]}), flush=True)
    del restored, policy, optimizer
    torch.cuda.empty_cache()
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default="configs/t2_matrix.json")
    ap.add_argument("--output", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cases", help="Optional T3-format training cases JSONL")
    ap.add_argument("--labels", help="Scoring labels JSONL paired with --cases")
    args = ap.parse_args()
    matrix = json.loads((ROOT/args.matrix).read_text(encoding="utf-8"))
    output = ROOT/args.output
    model, tok = load()
    count = 16 if args.smoke else matrix["training_cases"]
    if bool(args.cases) != bool(args.labels) or (args.smoke and args.cases):
        ap.error("Pass both --cases and --labels, for main runs only")
    pairs = (external_training_cases(ROOT/args.cases, ROOT/args.labels, output/"data/train", count)
             if args.cases else prepare_cases(tok, output/"data/train", count))
    task_hash = sha(output/"data/train/cases.jsonl")
    if args.smoke:
        # Freeze diagnostics before doing any main-matrix training or validation.
        refs = []
        for case, label in pairs[:8]:
            row, _, _ = run_episode(model, case, "fixed_512", method="full_cache")
            refs.append(decode_row(tok, row, label))
        for row in refs:
            append(output/"full_cache.jsonl", row)
        if sum(r["correct"] for r in refs) < 6:
            raise RuntimeError("Full-cache task answerability gate failed")
        jobs = [dict(matrix["jobs"][2], run_id="smoke_shock")]
    else:
        jobs = matrix["jobs"]
    dump(output/"matrix.json", matrix)
    summaries = []
    for config in jobs:
        summaries.append(train_one(model, tok, pairs, config, output/"runs"/config["run_id"], task_hash))
    dump(output/"completion_index.json", {"schema": SCHEMA, "features": FEATURES,
         "main_runs": sum(not x["config"]["mask_capacity_delta"] for x in summaries),
         "ablation_runs": sum(x["config"]["mask_capacity_delta"] for x in summaries),
         "runs": summaries, "final_test_generated": False})


if __name__ == "__main__":
    main()
