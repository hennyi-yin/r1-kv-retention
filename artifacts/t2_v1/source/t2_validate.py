"""Validation-only policy comparison; does not generate or open final test cases."""

import argparse
import json
from pathlib import Path

import torch
from r1_common import ROOT, append, dump, load, sha
from t2_policy import RetentionPolicy, load_policy
from t2_runtime import run_episode
from t2_train import decode_row, prepare_cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--training-root", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=24)
    args = ap.parse_args()
    root, output = ROOT/args.training_root, ROOT/args.output
    if output.exists() and any(output.iterdir()):
        raise RuntimeError("Validation requires a fresh output directory")
    index = json.loads((root/"completion_index.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    (output/"source.py").write_bytes(Path(__file__).read_bytes())
    dump(output/"protocol.json", {"schedules": ["early_drop", "late_drop"],
         "case_count": args.limit, "evaluation_seed_start": 650000,
         "initial_policy_seeds": [7917, 7918, 7919], "source_sha256": sha(__file__),
         "checkpoint_selection": "none; predeclared last update", "final_test_generated": False})
    model, tok = load()
    pairs = prepare_cases(tok, output/"data/validation", args.limit, "validation")
    train_manifest = json.loads((root/"data/train/manifest.json").read_text(encoding="utf-8"))
    train_labels = [json.loads(s) for s in (root/"data/train/labels.jsonl").read_text().splitlines()]
    if set(x["context_hash"] for x in train_labels) & set(label["context_hash"] for _, label in pairs):
        raise RuntimeError("Training/validation context overlap")
    specs = [("full_cache", None, None)]
    specs += [(m, None, None) for m in ["sink_recent", "k_norm", "random"]]
    for seed in [7917, 7918, 7919]:
        specs.append(("rl", None, {"run_id": f"initial_seed{seed}", "policy_seed": seed,
                                   "training_setting": "initial", "mask_capacity_delta": False}))
    for run in index["runs"]:
        checkpoint = root/"runs"/run["config"]["run_id"]/"policy.pt"
        if sha(checkpoint) != run["checkpoint_sha256"]:
            raise RuntimeError("Checkpoint digest mismatch")
        specs.append(("rl", checkpoint, run["config"]))
    cells = []
    for method, checkpoint, config in specs:
        if checkpoint:
            policy = load_policy(checkpoint, "cuda")[0]
        elif config:
            torch.manual_seed(config["policy_seed"])
            policy = RetentionPolicy().cuda().eval()
        else:
            policy = None
        policy_id = config["run_id"] if config else method
        schedules = ["fixed_512"] if method == "full_cache" else ["early_drop", "late_drop"]
        for schedule in schedules:
            records = []
            for i, (case, label) in enumerate(pairs):
                row, _, _ = run_episode(model, case, schedule, policy, method=method, action_seed=650000+i)
                row = decode_row(tok, row, label)
                row.update(policy_id=policy_id, policy_seed=config["policy_seed"] if config else None,
                           training_setting=config["training_setting"] if config else None,
                           mask_capacity_delta=config["mask_capacity_delta"] if config else None,
                           evaluation_seed=650000+i)
                evidence = label["evidence_token_span"]
                row["evidence_fully_retained"] = set(range(*evidence)).issubset(row["prefix_positions"])
                append(output/"episodes.jsonl", row)
                records.append(row)
            cell = {"policy_id": policy_id, "schedule_id": schedule, "n": len(records),
                    "correct": sum(r["correct"] for r in records),
                    "format_failures": sum(r["format_failure"] for r in records),
                    "mean_action_normalized_entropy": sum(r["action_normalized_entropy"] for r in records)/len(records)}
            cells.append(cell)
            print(json.dumps(cell), flush=True)
        del policy
    dump(output/"completed.json", {"purpose": "validation, descriptive; no checkpoint selection",
         "cells": cells, "case_count": len(pairs), "train_cases_sha256": train_manifest["cases_sha256"],
         "validation_cases_sha256": sha(output/"data/validation/cases.jsonl"),
         "final_test_generated": False})


if __name__ == "__main__":
    main()
