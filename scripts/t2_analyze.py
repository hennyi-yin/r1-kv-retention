"""Generate a portable T2 release, validation analysis and figures."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import shutil
import statistics

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from r1_common import ROOT, dump, sha
from t2_audit import audit
from t2_policy import FEATURES, SCHEMA


def jsonl(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines()]


def paired_interval(differences, strata, seed=6885):
    rng = np.random.default_rng(seed)
    differences = np.asarray(differences, dtype=float)
    groups = [np.flatnonzero(np.asarray(strata) == s) for s in sorted(set(strata))]
    samples = []
    for _ in range(10000):
        ids = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        samples.append(float(differences[ids].mean()))
    return {"mean_pp": float(differences.mean()*100),
            "ci95_pp": [float(x*100) for x in np.quantile(samples, [.025, .975])]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--training-root", required=True)
    ap.add_argument("--validation-root", required=True)
    ap.add_argument("--release", default="artifacts/t2_v1")
    args = ap.parse_args()
    root, val, release = ROOT/args.training_root, ROOT/args.validation_root, ROOT/args.release
    integrity = audit(root)
    complete = json.loads((root/"completion_index.json").read_text())
    val_complete = json.loads((val/"completed.json").read_text())
    rows = jsonl(val/"episodes.jsonl")
    labels = jsonl(val/"data/validation/labels.jsonl")
    keys = [(r["policy_id"], r["case_id"], r["schedule_id"]) for r in rows]
    expected = len(labels)*(1+2*(3+3+len(complete["runs"])))
    if len(keys) != len(set(keys)) or len(keys) != expected:
        raise RuntimeError("Incomplete or duplicate validation cells")
    train_ids = {r["case_id"] for r in jsonl(root/"data/train/cases.jsonl")}
    if train_ids.intersection(r["case_id"] for r in labels):
        raise RuntimeError("Split overlap")
    by_label = {r["case_id"]: r for r in labels}
    from t2_runtime import strict_code_reward
    for row in rows:
        if row["correct"] != bool(strict_code_reward(row["prediction"], by_label[row["case_id"]]["gold_aliases"])):
            raise RuntimeError("Validation scoring mismatch")
        if row["policy_calls_after_prefix"] or row["evictions_after_prefix"]:
            raise RuntimeError("Validation boundary mismatch")
        if row["method_id"] != "full_cache":
            expected_resident = 512 if row["schedule_id"] == "early_drop" else 384
            if (row["resident_tokens_at_query"] != expected_resident or row["nominal_budget"] != 458752
                    or row["realized_prefix_occupancy"] != 316*1024):
                raise RuntimeError("Validation schedule/occupancy mismatch")
    release.mkdir(parents=True, exist_ok=True)
    for sub in ["checkpoints", "learning", "data", "figures", "diagnostics", "source"]:
        (release/sub).mkdir(exist_ok=True)
    first_run = root/"runs"/complete["runs"][0]["config"]["run_id"]
    shutil.copytree(first_run/"source", release/"source", dirs_exist_ok=True)
    shutil.copyfile(val/"source.py", release/"source/t2_validate.py")
    shutil.copyfile(val/"protocol.json", release/"diagnostics/validation_protocol.json")
    for name in ["t2_model_verification.json", "t2_environment.json"]:
        provenance = ROOT/"results"/name
        if provenance.exists():
            shutil.copyfile(provenance, release/"diagnostics"/name)
    for smoke_name in ["t2_smoke_v1", "t2_smoke_v2"]:
        source = ROOT/"results"/smoke_name/"runs/smoke_shock/completed.json"
        if source.exists():
            shutil.copyfile(source, release/f"diagnostics/{smoke_name}.json")
    # Keep compressed raw evidence alongside compact summaries; never upload LLM weights.
    for split, origin in [("train", root/"data/train"), ("validation", val/"data/validation")]:
        for kind in ["cases", "labels"]:
            with gzip.open(release/f"data/{split}_{kind}.jsonl.gz", "wb") as file:
                file.write((origin/f"{kind}.jsonl").read_bytes())
        shutil.copyfile(origin/"manifest.json", release/f"data/{split}_manifest.json")
    with gzip.open(release/"training_episodes.jsonl.gz", "wb") as file:
        for run in complete["runs"]:
            file.write((root/"runs"/run["config"]["run_id"]/"episodes.jsonl").read_bytes())
    with gzip.open(release/"validation_episodes.jsonl.gz", "wb") as file:
        file.write((val/"episodes.jsonl").read_bytes())
    release_index = []
    curves = {}
    for run in complete["runs"]:
        cfg = run["config"]
        name = cfg["run_id"]
        checkpoint = root/"runs"/name/"policy.pt"
        shutil.copyfile(checkpoint, release/f"checkpoints/{name}.pt")
        shutil.copyfile(root/"runs"/name/"learning.jsonl", release/f"learning/{name}.jsonl")
        curves[name] = jsonl(root/"runs"/name/"learning.jsonl")
        release_index.append({"checkpoint_id": name, "policy_id": name,
             "role": "ablation" if cfg["mask_capacity_delta"] else "main",
             "training_setting": cfg["training_setting"], "policy_seed": cfg["policy_seed"],
             "mask_capacity_delta": cfg["mask_capacity_delta"], "policy_schema": SCHEMA,
             "feature_order": FEATURES, "model_revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
             "checkpoint": f"checkpoints/{name}.pt",
             "checkpoint_sha256": sha(checkpoint), "config": cfg,
             "updates": run["updates"], "source_hashes": run["source_hashes"],
             "task_hash": run["task_hash"], "boundary": "prefix-only-v1",
             "reward": "strict-four-ascii-digits", "prompt_version": "t2-synthetic-v1-nonthinking-codecue"})
    dump(release/"checkpoint_index.json", {"schema": "r1-t2-checkpoint-index-v1",
         "main_count": 9, "ablation_count": 3, "checkpoints": release_index})
    dump(release/"integrity_audit.json", integrity)
    dump(release/"training_summary.json", complete)
    shutil.copyfile(root/"matrix.json", release/"matrix.json")
    groups = defaultdict(list)
    for run in complete["runs"]:
        cfg = run["config"]
        group = "shock_no_delta" if cfg["mask_capacity_delta"] else cfg["training_setting"]
        groups[group].append(cfg["run_id"])
    lookup = {(r["policy_id"], r["case_id"], r["schedule_id"]): r for r in rows}
    cells = []
    validation_groups = {**groups, "initial": [f"initial_seed{s}" for s in [7917, 7918, 7919]]}
    for group, ids in validation_groups.items():
        for schedule in ["early_drop", "late_drop"]:
            values = [sum(lookup[(p, r["case_id"], schedule)]["correct"] for r in labels)/len(labels) for p in ids]
            relevant = [lookup[(p, r["case_id"], schedule)] for p in ids for r in labels]
            choices = [choice for row in relevant for choice in row["choices"]]
            cells.append({"group": group, "schedule": schedule, "per_seed_accuracy": values,
                          "format_failures_per_seed": [sum(lookup[(p, r["case_id"], schedule)]["format_failure"] for r in labels) for p in ids],
                          "mean_accuracy": statistics.mean(values), "seed_sample_sd": statistics.stdev(values),
                          "resident_tokens_at_query": statistics.mean(r["resident_tokens_at_query"] for r in relevant),
                          "mean_action_normalized_entropy": statistics.mean(r["action_normalized_entropy"] for r in relevant),
                          "oldest_eligible_choice_fraction": sum(c["candidate_rank"] == 0 for c in choices)/len(choices),
                          "newest_eligible_choice_fraction": sum(c["candidate_rank"] == c["candidate_count"]-1 for c in choices)/len(choices),
                          "realized_prefix_occupancy": statistics.mean(r["realized_prefix_occupancy"]/1024 for r in relevant)})
    def contrast(a, b, schedule):
        diffs = [statistics.mean(lookup[(p, r["case_id"], schedule)]["correct"] for p in validation_groups.get(a, [a]))
                 - statistics.mean(lookup[(p, r["case_id"], schedule)]["correct"] for p in validation_groups.get(b, [b])) for r in labels]
        return paired_interval(diffs, [r["position_stratum"] for r in labels])
    contrasts = {f"{a}-minus-{b}/{s}": contrast(a, b, s)
                 for a, b in [("shock", "fixed"), ("episode_random", "fixed"), ("shock", "shock_no_delta"),
                              ("fixed", "initial"), ("episode_random", "initial"), ("shock", "initial"),
                              ("fixed", "sink_recent"), ("episode_random", "sink_recent"), ("shock", "sink_recent")]
                 for s in ["early_drop", "late_drop"]}
    validation = {"case_count": len(labels), "expected_rows": expected, "actual_rows": len(rows),
                  "cells": cells, "baseline_cells": [c for c in val_complete["cells"] if c["policy_id"] in
                                    ["full_cache", "sink_recent", "k_norm", "random"]],
                  "contrasts": contrasts, "selection": "none; final checkpoint fixed before validation",
                  "interval_scope": "stratified paired case bootstrap conditional on fitted policies; not seed uncertainty",
                  "final_test_generated": False}
    dump(release/"validation_summary.json", validation)
    # Per-seed training curves expose variability rather than hiding it in an average.
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
    for ax, (group, ids) in zip(axes.flat, groups.items()):
        for name in ids:
            rewards = [float(r["correct"]) for r in curves[name]]
            rolling = np.convolve(rewards, np.ones(32)/32, mode="valid")
            ax.plot(np.arange(32, len(rewards)+1), rolling, label=name.split("seed")[-1])
        ax.set_title(group)
        ax.set_ylim(0, 1)
        ax.legend(title="Policy seed", fontsize=7)
        ax.set_xlabel("Update")
        ax.set_ylabel("Trailing 32-episode reward")
    fig.tight_layout()
    fig.savefig(release/"figures/learning_curves.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(validation_groups)
    for i, schedule in enumerate(["early_drop", "late_drop"]):
        subset = [next(c for c in cells if c["group"] == group and c["schedule"] == schedule) for group in names]
        x = np.arange(len(names))+(i-.5)*.3
        ax.bar(x, [c["mean_accuracy"] for c in subset], width=.3, label=schedule)
        for xx, cell in zip(x, subset):
            ax.scatter([xx]*3, cell["per_seed_accuracy"], color="black", s=14, zorder=3)
    ax.set_xticks(np.arange(len(names)), names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Validation exact match")
    ax.set_title("24 validation cases; dots show policy seeds (initial is untrained)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(release/"figures/validation_accuracy.png", dpi=150)
    plt.close(fig)
    files = {str(p.relative_to(release)).replace("\\", "/"): sha(p)
             for p in release.rglob("*") if p.is_file() and p.name != "file_manifest.json"}
    dump(release/"file_manifest.json", {"files_sha256": files})
    print(json.dumps({"release": str(release), "files": len(files), "validation_rows": len(rows),
                      "integrity_checks": integrity["check_count"]}))


if __name__ == "__main__":
    main()
