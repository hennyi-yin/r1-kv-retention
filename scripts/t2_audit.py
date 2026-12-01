"""Audit every training record and reload all released policies."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from r1_common import ROOT, dump, sha
from t2_policy import load_policy
from t2_runtime import capacities, strict_code_reward


def audit(root):
    matrix = json.loads((root/"matrix.json").read_text())
    index = json.loads((root/"completion_index.json").read_text())
    data = root/"data/train"
    cases = [json.loads(s) for s in (data/"cases.jsonl").read_text().splitlines()]
    labels = {r["case_id"]: r for r in map(json.loads, (data/"labels.jsonl").read_text().splitlines())}
    checks = {"nine_main_three_ablation": index["main_runs"] == 9 and index["ablation_runs"] == 3,
              "training_pool_count": len(cases) == matrix["training_cases"],
              "unique_training_ids": len(set(r["case_id"] for r in cases)) == len(cases),
              "unique_contexts": len(set(r["context_hash"] for r in labels.values())) == len(cases),
              "train_only": all(r["split"] == "train" for r in cases),
              "final_not_generated": index["final_test_generated"] is False}
    by_id = {r["case_id"]: r for r in cases}
    summaries = []
    case_orders = []
    for summary in index["runs"]:
        config = summary["config"]
        run = root/"runs"/config["run_id"]
        records = [json.loads(s) for s in (run/"episodes.jsonl").read_text().splitlines()]
        tag = config["run_id"]
        checks[tag+"/updates"] = len(records) == matrix["training_cases"] == summary["updates"]
        checks[tag+"/case_pool"] = Counter(r["case_id"] for r in records) == Counter(by_id.keys())
        checks[tag+"/checkpoint_hash"] = sha(run/"policy.pt") == summary["checkpoint_sha256"]
        checks[tag+"/task_hash"] = sha(data/"cases.jsonl") == summary["task_hash"]
        checks[tag+"/source_snapshots"] = all(sha(run/"source"/rel) == digest
                                              for rel, digest in summary["source_hashes"].items())
        checks[tag+"/finite_updates"] = summary["checks"]["finite_gradients"] and summary["controller_delta_l2"] > 0
        checks[tag+"/frozen_llm"] = summary["checks"]["llm_frozen"] and summary["checks"]["llm_gradient_count"] == 0
        checks[tag+"/nominal_budget"] = summary["mean_nominal_capacity"] == 448
        checks[tag+"/prefix_boundary"] = all(r["policy_calls_after_prefix"] == 0 and r["evictions_after_prefix"] == 0 for r in records)
        checks[tag+"/score_recomputed"] = all(bool(strict_code_reward(r["prediction"], labels[r["case_id"]]["gold_aliases"])) == r["correct"] for r in records)
        checks[tag+"/query_and_final_positions"] = all(r["resident_tokens_at_query"] == len(r["prefix_positions"])
                                                       and all(0 <= p < 1024 for p in r["prefix_positions"]) for r in records)
        deleted_sets_valid = True
        for row in records:
            blocks = [c["block_id"] for c in row["choices"]]
            expected_positions = set(range(1024))
            for block in blocks:
                expected_positions.difference_update(range(block*16, (block+1)*16))
            deleted_sets_valid &= (len(blocks) == len(set(blocks)) and 0 not in blocks
                                   and set(row["prefix_positions"]) == expected_positions)
        checks[tag+"/retained_identity_matches_deletions"] = bool(deleted_sets_valid)
        valid = True
        expected_bytes = None
        for row in records:
            expected = capacities(row["schedule_id"])
            for i, step in enumerate(row["prefix_trace"]):
                valid &= (step["capacity"] == expected[i] and step["resident"] <= expected[i]
                          and step["before_forward_resident"] <= expected[i]
                          and step["position"] == 64*(i+1))
                ratio = step["kv_bytes"] // step["resident"]
                expected_bytes = ratio if expected_bytes is None else expected_bytes
                valid &= ratio == expected_bytes == 114688
        checks[tag+"/all_capacity_traces"] = bool(valid)
        restored, payload = load_policy(run/"policy.pt")
        checks[tag+"/config_reload"] = payload["config"] == config
        checks[tag+"/feature_mask"] = (float(restored.feature_mask[5]) == (0 if config["mask_capacity_delta"] else 1))
        checks[tag+"/roundtrip_logits"] = summary["checks"]["checkpoint_exact_logits"]
        case_orders.append([r["case_id"] for r in records])
        summaries.append({"run_id": tag, "updates": len(records), "correct": summary["correct"],
                          "format_failures": summary["format_failures"],
                          "checkpoint_sha256": summary["checkpoint_sha256"]})
    checks["identical_case_order_all_runs"] = all(x == case_orders[0] for x in case_orders)
    result = {"pass": all(checks.values()), "checks": checks, "check_count": len(checks),
              "failed": [k for k, v in checks.items() if not v], "runs": summaries}
    dump(root/"integrity_audit.json", result)
    if not result["pass"]:
        raise RuntimeError(str(result["failed"]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    result = audit(ROOT/args.root)
    print(json.dumps({"pass": result["pass"], "check_count": result["check_count"]}))
