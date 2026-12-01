"""Optional disjoint worker; the main runner later verifies/reuses its completed runs.

Use only alongside the unchanged main matrix, on a GPU with enough memory for a
second frozen model. It writes no shared matrix or completion-index files.
"""
import argparse
import json

from r1_common import ROOT, dump, load, sha
from t2_runtime import Case
from t2_train import train_one


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--run-ids", nargs="+", help="Explicit disjoint future jobs; defaults to ablations")
    args = ap.parse_args()
    root = ROOT/args.root
    matrix = json.loads((root/"matrix.json").read_text())
    cases = [json.loads(s) for s in (root/"data/train/cases.jsonl").read_text().splitlines()]
    labels = {r["case_id"]: r for r in map(json.loads, (root/"data/train/labels.jsonl").read_text().splitlines())}
    pairs = [(Case(**c), labels[c["case_id"]]) for c in cases]
    task_hash = sha(root/"data/train/cases.jsonl")
    model, tok = load()
    summaries = []
    selected = set(args.run_ids) if args.run_ids else None
    if selected and not selected.issubset(c["run_id"] for c in matrix["jobs"]):
        raise ValueError("Unknown job IDs")
    for config in matrix["jobs"]:
        if (config["run_id"] in selected) if selected else config["mask_capacity_delta"]:
            summaries.append(train_one(model, tok, pairs, config, root/"runs"/config["run_id"], task_hash))
    name = "worker_"+"_".join(args.run_ids)+"_completed.json" if args.run_ids else "ablation_worker_completed.json"
    dump(root/name, summaries)


if __name__ == "__main__":
    main()
