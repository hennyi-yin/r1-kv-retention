"""Verify raw queue records and build a portable descriptive systems release."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import shutil
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from r1_common import ROOT
from t1.queue import file_hash, write_atomic
from t1.schedules import digest, standard_plans, check_pair
from t1.runtime import content_hash
from t2v2.tasks import score
from t1_run import make_cells, read_rows


def audit_queue(path, spec_path):
    ledger = json.loads((path/"manifest.json").read_text())
    spec = json.loads(spec_path.read_text())
    cases = read_rows(ROOT/spec["cases"])
    expected = make_cells(cases, spec["policy_ids"], spec["schedules"], spec["repeats"], spec["order_seed"])
    assert set(ledger["cells"]) == {digest(c) for c in expected}, "Missing or extra jobs"
    assert ledger["identity"]["ordered_cells_sha256"] == digest(expected)
    provenance = ledger["identity"]["provenance"]
    assert provenance["spec_sha256"] == digest(spec)
    for field, item in [("cases_sha256", "cases"), ("labels_sha256", "labels"), ("checkpoint_index_sha256", "checkpoint_index")]:
        assert file_hash(ROOT/spec[item]) == provenance[field]
    for name, checksum in provenance["source_hashes"].items():
        assert file_hash(path/"source"/name) == checksum, name
    case_map = {c["case_id"]: c for c in cases}
    label_map = {l["case_id"]: l for l in read_rows(ROOT/spec["labels"])}
    rows = []
    checks = 0
    for cell in expected:
        entry = ledger["cells"][digest(cell)]
        assert entry["cell"] == cell and entry["status"] == "success"
        assert file_hash(path/entry["result_file"]) == entry["result_sha256"]
        row = json.loads((path/entry["result_file"]).read_text())
        assert all(row[k] == v for k, v in cell.items())
        assert row["split"] == "validation" and row["run_status"] == "success"
        assert row["query_policy_calls"] == row["query_evictions"] == 0 and row["no_resurrection"]
        kept, deleted = set(row["prefix_kept_positions"]), set(row["prefix_deleted_positions"])
        assert not kept.intersection(deleted)
        assert kept.union(deleted) == set(range(len(case_map[row["case_id"]]["prefix_ids"])))
        assert len(kept) == row["resident_tokens_at_query"]
        assert row["source_sha256"] == digest(provenance["source_hashes"])
        assert row["dataset_id"] == spec["dataset_id"] and row["runtime_version"] == provenance["runtime"]
        assert row["input_sha256"] == content_hash(case_map[row["case_id"]])
        assert row["schedule_sha256"] == digest(standard_plans(len(case_map[row["case_id"]]["prefix_ids"]))[row["schedule_id"]])
        assert row["exact_match"] == bool(score(row["prediction_raw"], label_map[row["case_id"]]["gold_aliases"], row["task_id"]))
        if row["method_id"] == "rl":
            assert row["checkpoint_sha256"] == provenance["checkpoints"][row["policy_id"]]["sha256"]
            assert row["policy_seed"] == provenance["checkpoints"][row["policy_id"]]["policy_seed"]
        assert row["peak_resident_kv_bytes"] >= row["resident_kv_bytes_at_query"]
        assert row["peak_gpu_allocated_bytes"] >= row["base_gpu_allocated_bytes"]
        assert row["peak_gpu_reserved_bytes"] >= row["peak_gpu_allocated_bytes"]
        assert row["timings_ms"]["forward"] <= row["timings_ms"]["total"]
        assert abs(row["timings_ms"]["forward"]-row["timings_ms"]["forward_prefill"]-row["timings_ms"]["forward_answer"]) < .001
        if row["method_id"] != "full_cache":
            assert all(t["resident_tokens_before_append"] <= t["capacity"] and t["resident_tokens_after_append"] <= t["capacity"] for t in row["prefix_trace"])
        assert all(e["timing_synchronized"] for e in row["action_events"])
        checks += 1
        rows.append(row)
    pair_checks = [check_pair(standard_plans(len(c["prefix_ids"]))["early_drop"], standard_plans(len(c["prefix_ids"]))["late_drop"]) for c in cases]
    return rows, {"pass": True, "episodes": len(rows), "warmup": sum(r["phase"] == "warmup" for r in rows),
                  "measurement": sum(r["phase"] == "measurement" for r in rows),
                  "rows_checked": checks, "manifest_source_and_file_hashes_verified": True,
                  "pair_checks": pair_checks}, ledger, spec


def family(row):
    return row.get("training_setting") or row["method_id"]


def metric(row, name):
    if name.endswith("_ms"): return row["timings_ms"][name[:-3]]
    return row[name]


METRICS = ["total_ms", "forward_ms", "forward_prefill_ms", "forward_answer_ms", "policy_ms", "compaction_ms",
           "resident_tokens_at_query", "resident_kv_bytes_at_query", "peak_resident_kv_bytes", "peak_gpu_allocated_bytes",
           "base_gpu_allocated_bytes", "peak_incremental_gpu_allocated_bytes", "peak_gpu_reserved_bytes", "generated_tokens"]


def summarize(rows, group="policy_id"):
    groups = defaultdict(list)
    for row in rows:
        if row["phase"] == "measurement": groups[(family(row) if group == "family" else row[group], row["schedule_id"])].append(row)
    result = []
    for (key, schedule), values in sorted(groups.items()):
        item = {group: key, "schedule_id": schedule, "n": len(values)}
        for name in METRICS:
            observed = [metric(r, name) for r in values]
            for stat, fn in [("median", statistics.median), ("min", min), ("max", max)]:
                item[f"{name}_{stat}"] = fn(observed)
        result.append(item)
    return result


def dump_gzip(path, rows):
    with gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as file:
        for row in rows: file.write((json.dumps(row, ensure_ascii=False)+"\n").encode())


def plot(summary, output):
    names = ["fixed", "episode_random", "shock", "sink_recent", "k_norm", "random", "full_cache"]
    values = [next(r for r in summary if r["family"] == name and r["schedule_id"] == ("fixed_512" if name == "full_cache" else "early_drop")) for name in names]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    bottom = [0.]*len(names)
    for name, label in [("forward_prefill_ms", "Prefix forward"), ("forward_answer_ms", "Question/answer forward"), ("policy_ms", "Decision + features"), ("compaction_ms", "Physical compaction")]:
        heights = [v[name+"_median"] for v in values]
        axes[0].bar(names, heights, bottom=bottom, label=label)
        bottom = [a+b for a,b in zip(bottom, heights)]
    axes[0].set_ylabel("Median component wall time (ms)")
    axes[0].set_title("Early drop; full cache is unconstrained")
    axes[0].set_ylim(0, max(bottom)*1.45)
    axes[0].legend(fontsize=7)
    x = list(range(len(names)))
    axes[1].bar([i-.2 for i in x], [v["resident_kv_bytes_at_query_median"]/2**20 for v in values], width=.4, label="KV at question")
    axes[1].bar([i+.2 for i in x], [v["peak_resident_kv_bytes_median"]/2**20 for v in values], width=.4, label="Peak KV incl. transient")
    axes[1].set_xticks(x, names)
    axes[1].set_ylabel("KV tensor storage (MiB)")
    axes[1].set_title("Model and compaction workspace excluded")
    axes[1].legend(fontsize=8)
    for ax in axes: ax.tick_params(axis="x", labelrotation=35, labelsize=8)
    fig.suptitle("T1 descriptive CUDA profile: 3 validation cases × 2 repeats\nRL families pool 3 seeds; medians of components need not sum to median total", fontsize=11)
    fig.savefig(output/"system_costs.png", dpi=180)
    fig.savefig(output/"system_costs.pdf")
    plt.close(fig)
    constrained = names[:-1]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for offset, schedule, label in [(-.2, "early_drop", "Early drop"), (.2, "late_drop", "Late drop")]:
        selected = [next(r for r in summary if r["family"] == name and r["schedule_id"] == schedule) for name in constrained]
        ax.bar([i+offset for i in range(len(constrained))], [r["resident_tokens_at_query_median"] for r in selected], width=.4, label=label)
    ax.set_xticks(range(len(constrained)), constrained, rotation=25)
    ax.set_ylabel("Median prefix positions retained at question")
    ax.set_ylim(0, 650)
    ax.set_title("Matched nominal budgets can have different final occupancy\nRecovery permits new KV; deleted positions never return")
    ax.legend()
    fig.savefig(output/"paired_occupancy.png", dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="results/t1_benchmark_v1")
    ap.add_argument("--native", default="results/t1_native_v1")
    ap.add_argument("--reproduction", default="results/t1_reproduction_v1")
    ap.add_argument("--gate", default="results/t1_gate_v2")
    ap.add_argument("--output", default="artifacts/t1_v1")
    args = ap.parse_args()
    out = ROOT/args.output
    out.mkdir(parents=True, exist_ok=False)
    bundles = {}
    for name, folder, spec_path in [("benchmark", args.benchmark, "configs/t1/benchmark/spec.json"),
                                    ("native", args.native, "configs/t1/native_validation/spec.json"),
                                    ("reproduction", args.reproduction, "configs/t1/reproduction/spec.json")]:
        rows, audit, ledger, spec = audit_queue(ROOT/folder, ROOT/spec_path)
        destination = out/name
        destination.mkdir()
        dump_gzip(destination/"records.jsonl.gz", rows)
        dump_gzip(destination/"manifest.jsonl.gz", [ledger])
        write_atomic(destination/"audit.json", audit)
        write_atomic(destination/"spec.json", spec)
        for kind in ["cases", "labels"]: shutil.copyfile(ROOT/spec[kind], destination/f"{kind}.jsonl")
        bundles[name] = (rows, audit, ledger, spec)
    rows, audit, ledger, spec = bundles["benchmark"]
    shutil.copytree(ROOT/args.benchmark/"source", out/"source")
    (out/"tools").mkdir()
    for utility in sorted((ROOT/"scripts").glob("t1_*.py")):
        shutil.copyfile(utility, out/"tools"/utility.name)
    shutil.copytree(ROOT/args.gate, out/"gate")
    shutil.copyfile(ROOT/"results/t1_gate_console.log", out/"gate/initial_bf16_failed.log")
    shutil.copyfile(ROOT/"results/t1_unit_tests.log", out/"unit_tests.log")
    shutil.copyfile(ROOT/"configs/t1/upstream_sources.json", out/"upstream_sources.json")
    training_check = json.loads((ROOT/"results/t1_train_smoke_v1/check.json").read_text())
    assert training_check["pass"]
    write_atomic(out/"training_interface_check.json", training_check)
    resume_check = json.loads((ROOT/"results/t1_resume_check_v1.json").read_text())
    assert resume_check["pass"]
    write_atomic(out/"resume_check.json", resume_check)
    reference = {(r["dataset_id"], r["case_id"], r["policy_id"], r["schedule_id"], r["repeat"]): r for r in rows if r["phase"] == "measurement"}
    reruns = [r for r in bundles["reproduction"][0] if r["phase"] == "measurement"]
    fields = ["prediction_raw", "prefix_kept_positions", "prefix_deleted_positions", "resident_kv_bytes_at_query",
              "peak_resident_kv_bytes", "schedule_sha256", "input_sha256", "generated_tokens", "exact_match"]
    comparisons = []
    for row in reruns:
        ref = reference[(row["dataset_id"], row["case_id"], row["policy_id"], row["schedule_id"], row["repeat"])]
        matching = {name: row[name] == ref[name] for name in fields}
        comparisons.append({"case_id": row["case_id"], "policy_id": row["policy_id"], "schedule_id": row["schedule_id"], "matches": matching})
    assert comparisons and all(all(c["matches"].values()) for c in comparisons), "Reference reproduction changed"
    write_atomic(out/"reproduction_check.json", {"pass": True, "comparisons": comparisons, "timing_and_allocator_peaks_allowed_to_vary": True})
    summaries = summarize(rows)
    families = summarize(rows, "family")
    write_atomic(out/"policy_schedule_summary.json", summaries)
    write_atomic(out/"family_schedule_summary.json", families)
    with (out/"policy_schedule_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0])); writer.writeheader(); writer.writerows(summaries)
    plot(families, out)
    measured = [r for r in rows if r["phase"] == "measurement"]
    runtime_s = sum(r["timings_ms"]["total"] for r in rows)/1000
    attempts = [a for e in ledger["cells"].values() for a in e["attempts"]]
    wall_s = max(a["finished_unix"] for a in attempts)-min(a["started_unix"] for a in attempts)
    queue_stats = {"episodes": len(rows), "measurement": len(measured), "warmup": audit["warmup"],
                   "sum_episode_seconds": runtime_s, "queue_wall_seconds": wall_s,
                   "mean_measurement_episode_seconds": statistics.mean(r["timings_ms"]["total"] for r in measured)/1000,
                   "successful_policy_ids": sorted({r["policy_id"] for r in measured}),
                   "exact_match_measured": sum(r["exact_match"] for r in measured),
                   "synthetic_malformed_measured": sum(not (r["prediction_raw"].strip().isascii() and r["prediction_raw"].strip().isdigit() and len(r["prediction_raw"].strip()) == 4) for r in measured),
                   "all_queues_pass": True, "final_split_opened": False}
    write_atomic(out/"queue_summary.json", queue_stats)
    write_atomic(out/"release_hashes.json", {str(p.relative_to(out)).replace("\\", "/"): file_hash(p) for p in sorted(out.rglob("*")) if p.is_file()})
    print(json.dumps(queue_stats))


if __name__ == "__main__": main()
