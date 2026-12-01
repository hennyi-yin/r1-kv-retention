"""Generate the factual English T1 delivery report from audited artifacts."""
import json
from r1_common import ROOT


def main():
    root = ROOT/"artifacts/t1_v1"
    read = lambda p: json.loads((root/p).read_text())
    q = read("queue_summary.json")
    summary = read("family_schedule_summary.json")
    gate = read("gate/gate.json")
    audits = {name: read(f"{name}/audit.json") for name in ["benchmark", "native", "reproduction"]}
    grad = read("training_interface_check.json")
    provenance = gate["provenance"]
    lines = []
    for family in ["fixed", "episode_random", "shock", "sink_recent", "k_norm", "random", "full_cache"]:
        row = next(r for r in summary if r["family"] == family and r["schedule_id"] == ("fixed_512" if family == "full_cache" else "early_drop"))
        lines.append(f'| {family} | {row["n"]} | {row["total_ms_median"]:.1f} | {row["policy_ms_median"]:.1f} | {row["compaction_ms_median"]:.1f} | {row["resident_kv_bytes_at_query_median"]/2**20:.2f} | {row["peak_resident_kv_bytes_median"]/2**20:.2f} | {row["peak_incremental_gpu_allocated_bytes_median"]/2**20:.1f} |')
    estimates = []
    for count in [24, 96, 192]:
        episodes = count*61
        estimates.append(f'| {count} | {episodes:,} | {episodes*q["mean_measurement_episode_seconds"]/3600:.2f} h |')
    paired = []
    for name in ["fixed", "episode_random", "shock", "sink_recent", "k_norm", "random"]:
        values = [next(r for r in summary if r["family"] == name and r["schedule_id"] == schedule) for schedule in ["early_drop", "late_drop"]]
        paired.append(f'| {name} | {values[0]["resident_tokens_at_query_median"]:.0f} | {values[1]["resident_tokens_at_query_median"]:.0f} |')
    report = f'''# T1 delivery: shared KV runtime, execution, and system profiling

## Delivery status

T1.1–T1.7 are implemented and verified for the versioned BF16 integration study. All nine completed T2 bridge checkpoints run through the shared prefix runtime alongside sink-plus-recent, K-norm, random eviction, and full cache. The delivery provides configurable schedules, real-model correctness checks, atomic job manifests, resource measurements, and a fresh-directory reproduction.

This is a systems delivery on validation data. It does not complete the project's natural-text study or independent final evaluation. T3 retains ownership of those data and task-quality analyses. The separate FP16 candidate training matrix is not treated as completed by this release.

| T1 item | Delivered evidence |
|---|---|
| T1.1 Shared episode interface | `t1.runtime.run`; separate inputs and labels; all nine policies and four references; diagnostic training gradient path |
| T1.2 Configurable schedules | Fixed and event-based plans, custom repeated-drop execution, shared early/late boundaries, matched nominal weighted budgets |
| T1.3 Eviction correctness | FP32 cache/mask equivalence and causality; BF16 cap enforcement, deletion permanence, query isolation and prefix freeze |
| T1.4 Experiment launcher | Atomic per-cell attempts, exclusive lock, source/data/model/checkpoint identities, changed-output rejection and failed-job recovery tests |
| T1.5 GPU integration | Complete main profile matrix, separate T3-format integration queue, clean joins and queue estimates |
| T1.6 System costs | Synchronized component timing, resident/transient KV, GPU allocated/reserved peaks, tables and plots |
| T1.7 Reproduction | New-directory rerun with matching predictions/retained positions; completed-queue resume leaves files and attempts unchanged |

## Completed runs and checks

| Queue | Real CUDA episodes | Warm-up | Measured | Purpose |
|---|---:|---:|---:|---|
| Main profile | {audits["benchmark"]["episodes"]} | {audits["benchmark"]["warmup"]} | {audits["benchmark"]["measurement"]} | Three bridge validation cases, nine policies, three constrained baselines, full cache, five schedules, two repetitions |
| T3-format integration | {audits["native"]["episodes"]} | {audits["native"]["warmup"]} | {audits["native"]["measurement"]} | Three native prefix-v2 validation inputs; one RL checkpoint and all references under the timing pair |
| Reference reproduction | {audits["reproduction"]["episodes"]} | {audits["reproduction"]["warmup"]} | {audits["reproduction"]["measurement"]} | One unchanged bridge case, one RL checkpoint and sink-plus-recent, both paired schedules |

All {sum(a["rows_checked"] for a in audits.values())} episode records passed completeness, result-hash, archived-source, input/schedule/checkpoint identity, scorer replay, budget, no-resurrection, and prefix-freeze checks. Thirteen CPU contract tests passed, including injected failed-cell recovery, successful-cell reuse, tamper rejection, provenance mismatch, duplicate jobs, exclusive locking, and checkpoint-family/precision boundaries. TEST_ONLY callbacks and synthetic checkpoint fixtures are excluded from real-model counts.

Two additional CUDA episodes check the training interface and an externally supplied repeated-drop plan. The diagnostic update has finite gradients (pre-clip norm {grad["gradient_norm_before_clip"]:.4f}), changes {grad["controller_tensors_changed"]} controller tensors, and leaves every LLM parameter frozen and unmodified. It uses a declared fixed diagnostic advantage to exercise autograd, and is not a new reward-trained experiment. Published checkpoints remain unchanged.

The fresh reference rerun matches all four measured cells on prediction, original retained/deleted positions, generated length, exact match, schedule/input hash, and KV memory. Timing and allocator peaks are allowed to vary. The completed main queue was also resumed through the CUDA launcher; all files and attempts remained unchanged.

## Correctness and precision

Physical compaction reduced the verification cache from 256 to 94 positions, and FP32 KV tensor storage from {gate["kv_bytes_before"]/2**20:.2f} to {gate["kv_bytes_after"]/2**20:.2f} MiB. Compaction versus equivalent visibility masking achieved max JS {gate["comparisons"]["compact_vs_mask"]["max_js"]:.3g} and argmax agreement {gate["comparisons"]["compact_vs_mask"]["argmax_agreement"]:.2f}. Chunked versus full inference achieved max JS {gate["comparisons"]["chunked_vs_full"]["max_js"]:.3g} and complete argmax agreement. Perturbing future tokens changed no earlier logits in the tested slice.

The initial BF16 comparison failed the predeclared 0.95 argmax-agreement threshold (0.90625 compact/masked; 0.9375 chunked/full), although JS was below 0.001. The archived failure is retained. FP32 checks isolate cache semantics from BF16 shape-dependent attention rounding, using the same thresholds. BF16 episode invariants pass separately. This does not establish bit-identical BF16 logits across different cache layouts or attention shapes.

At 1024 prefix tokens, paired early and late drops share 64-token append boundaries, capacities 512/256, a 256-token low-capacity interval, and weighted nominal budget 458,752. Drops occur before append and the cap is re-enforced after append. Realized occupancy may undershoot the cap because whole eligible blocks are removed. Recovery never resurrects deleted positions.

## Resource results

Hardware: {provenance["gpu"]}; PyTorch {provenance["torch"]}, CUDA {provenance["cuda_runtime"]}, Transformers {provenance["transformers"]}. Model: `{provenance["model_id"]}` at revision `{provenance["model_revision"]}`. Episode precision is BF16. For the main profile, all nine small controllers stay loaded for each method.

The following table describes early-drop runs; full cache is an unconstrained reference. Each RL family pools three policy seeds (18 observations); each baseline has six observations from three cases and two repetitions. Medians are descriptive, not independent case counts or service latency percentiles.

| Method / training family | n | Total ms | Decision + features ms | Compaction ms | KV at question MiB | Peak KV MiB | Incremental peak GPU MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

![System costs](../artifacts/t1_v1/system_costs.png)

On these short early-drop inputs, constrained methods halve prefix KV storage at the question (56 versus 112 MiB), while measured total time is higher than full cache. Candidate/feature computation is a substantial cost in this implementation. These measurements support a KV-storage tradeoff, not a latency-speedup claim.

Matched nominal capacity does not imply equal final resident occupancy. Recovery allows future tokens to be retained; it cannot restore evicted evidence. Actual median prefix occupancy at the question is:

| Method / training family | Early-drop positions | Late-drop positions |
|---|---:|---:|
{chr(10).join(paired)}

![Paired occupancy](../artifacts/t1_v1/paired_occupancy.png)

This difference is part of the timing intervention under irreversible deletion. Any claim isolating timing at equal final occupancy would require an additional matched-occupancy protocol. The shared pair matches nominal weighted capacity, extrema, duration, and append boundaries as specified; it does not silently impose that extra condition.

Full per-policy/per-schedule medians and ranges are in [CSV](../artifacts/t1_v1/policy_schedule_summary.csv). The raw records include prefix versus question/answer forward timing, generated tokens, base allocation, absolute peak allocation, and allocator reserved bytes.

One warm-up per method/schedule precedes randomized measured cells. Cleanup and allocator-cache reset happen outside the measured region. CUDA synchronization brackets forward calls, decision/feature computation, and compaction. Total includes host control and diagnostic overhead; it excludes loading, cleanup, task scoring, and output serialization. Component medians need not add to median total. These instrumented timings describe this implementation and single-request workload, not production serving.

Resident KV at the question includes only physically retained prefix tensors. Peak KV also includes pre-compaction append storage and later question/answer KV. GPU allocation peaks include model/controller state, feature/logit/mask/forward workspace, and old/new compaction tensor overlap. Incremental peak subtracts episode base live allocation. These are PyTorch allocator counters; they exclude driver/context memory and other processes. Reserved bytes describe allocator reservation and must not be added to live allocation. The prefix cap is not a hard bound on total GPU use: append/compaction workspace is allowed, and question/answer KV grows after the frozen prefix.

## Queue planning and limits

The main queue accumulated {q["sum_episode_seconds"]:.1f} seconds of measured episode wall time and {q["queue_wall_seconds"]:.1f} seconds from first job start to last job completion, including per-cell cleanup/bookkeeping. Mean measured episode time was {q["mean_measurement_episode_seconds"]:.3f} seconds. The estimates below assume the same 1024-token synthetic workload, 61 method/schedule cells per case, and one repetition; add warm-up, model loading, orchestration and retries. Longer contexts, natural-text answer lengths, training, and other hardware require a new pilot.

| Cases | Evaluation episodes | Estimated episode time only |
|---|---:|---:|
{chr(10).join(estimates)}

The main profile reuses three previously examined bridge validation cases, one per positional stratum. The separate native inputs use 32 records and padding before facts; the bridge uses 44 records and different padding. Their dataset namespaces and input hashes remain distinct even where seed-derived IDs overlap elsewhere. No task-quality aggregation pools these datasets. There were {q["synthetic_malformed_measured"]} malformed synthetic predictions among {q["measurement"]} measured main-profile runs; they remain incorrect under the strict scorer. These repetitions are not new evidence for RL superiority.

Natural QA inputs/scoring are accepted by the contract, but no natural-text CUDA dataset was supplied in this T1 release. The team's native FP16 checkpoint adapter has schema/precision validation; real native-FP16 execution remains unverified until its artifacts and a precision-specific gate are available. Final cases were not opened. Overall M3 completion must still include T3's natural-text and final evaluation.

## Reproduction and handoff

The [protocol](T1_PROTOCOL.md) defines all interfaces, timing boundaries, and provenance rules. From a fresh checkout with CUDA, install the README dependencies plus `requirements-t2-analysis.txt`, and set `R1_MODEL_DIR` to the verified pinned snapshot (omit for a pinned Hub download in the main launcher).

```powershell
python -m unittest discover -s tests -v
python scripts/t1_run.py gate --output results/t1_gate_v2
python scripts/t1_run.py execute --gate results/t1_gate_v2/gate.json --output results/t1_benchmark_v1
python scripts/t1_run.py execute --spec configs/t1/native_validation/spec.json --gate results/t1_gate_v2/gate.json --output results/t1_native_v1
python scripts/t1_run.py execute --spec configs/t1/reproduction/spec.json --gate results/t1_gate_v2/gate.json --output results/t1_reproduction_v1
python scripts/t1_train_smoke.py --model-dir $env:R1_MODEL_DIR --output results/t1_train_smoke_v1
python scripts/t1_resume_check.py --model-dir $env:R1_MODEL_DIR
# New analysis destination, because the audited release is already committed:
python scripts/t1_analyze.py --output results/t1_regenerated_release
python scripts/t1_verify_release.py --release results/t1_regenerated_release
# Verify the published artifact without CUDA execution:
python scripts/t1_verify_release.py
```

For analysis regeneration, the archived initial BF16 failure and unit-test log are required at the paths read by `t1_analyze.py`; copy `artifacts/t1_v1/gate/initial_bf16_failed.log` to `results/t1_gate_console.log`, and capture unit-test output at `results/t1_unit_tests.log`. The new gate is a fresh correctness test, not a forced replay of the earlier failed BF16 attempt. Model load and numerical rounding can differ across compatible hardware; record a new gate and provenance.

The portable [artifact](../artifacts/t1_v1/) contains compressed raw rows and manifests, inputs and labels, source snapshots, gate and failed-attempt evidence, resume and training-interface checks, summaries, figures, and a SHA-256 release inventory. A CPU-only read-only verifier reconstructs each original result serialization and checks it against the manifest hash. Weights are not redistributed. T3 can supply additional versioned JSONL inputs with an explicit frozen spec; T1's launcher returns the same auditable schema for downstream task-quality analysis.
'''
    (ROOT/"docs/T1_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"report": "docs/T1_REPORT.md", "profile_episodes": q["episodes"]}))


if __name__ == "__main__": main()
