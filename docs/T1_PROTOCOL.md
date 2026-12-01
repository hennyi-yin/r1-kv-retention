# T1 runtime and profiling protocol

## Scope and provenance

This release integrates the nine completed BF16 T2 bridge policies with the shared prefix runtime and T3 input/scorer contract. It profiles three already-used validation cases (one per positional stratum), five schedules, and two measurement repetitions. It is a systems integration study, not an independent task-quality test. Final cases remain closed. Natural-text evaluation remains a T3 deliverable.

Selected source modules were imported from team branch `T2`, commit `02b0f0d6e5f81d6b2bbbc0760bed91e98c7f5c17`. Original file hashes are in `configs/t1/upstream_sources.json`. The imported policy, physical eviction, task rendering, scoring, and contract files are preserved. `t2v2/runtime.py` adds optional external plans, synchronized forward timers, allocation counters, and observation immediately after append. T1 does not replace the team's sequential block-eviction algorithm. The bridge's earlier deferred-compaction timing is not pooled with this runtime's measurements.

The alternate team's FP16 candidate training matrix is a distinct study. T1 checks checkpoint family and precision and does not relabel or pool its checkpoints with BF16 policies. The adapter supports its schema; native FP16 checkpoint execution needs those checkpoints and its own engineering gate. See `T2_BRANCH_COMPARISON.md`.

## Shared contract

`t1.runtime.run(model, tokenizer, case, schedule_id, method_id, policy=None, capacity_plan=None, synchronized_timing=False, allow_final=False, baseline_seed=814, train=False, generator=None)` returns `(record, summed_log_probability, mean_entropy)`. The final two outputs support REINFORCE when `train=True`; evaluation uses deterministic argmax actions. All model parameters remain frozen.

Cases contain `case_id`, `task_id`, `split`, tokenized `prefix_ids` and `query_ids`, and `decode`. Labels are separate files joined and validated by the launcher, then scored after the episode. Labels, answer spans, questions, and future cache states are absent from controller features. Tokenized prefix and question remain separate. A changed-question check verifies unchanged prefix selection.

Methods: `rl`, `sink_recent`, `k_norm`, `random`, and unconstrained `full_cache`. As declared by T3, K-norm evicts the largest last-layer block key RMS; its direction differs from the original pilot's minimum-score diagnostic. All methods share protected first-eight/recent-48 positions and original-position 16-token groups. Nine controller features and checkpoint schemas are documented in `T2_PROTOCOL.md`. Block eligibility may leave occupancy below the nominal cap.

Standard plans support fixed capacities, one drop/recovery, and repeated drops. `make_plan` accepts ordered `{at_token, capacity}` events; `run(..., capacity_plan=rows)` accepts validated contiguous `{start,end,capacity}` rows. Chunks are at most 64 tokens. At length 1024, early drop is at 384, late drop at 640, each lasts 256 tokens, and both use 512→256→512. Shared append boundaries and token-weighted nominal capacity are checked independently. Weighted nominal budget is 458,752 token-capacity units; realized occupancy is logged separately.

Drops are enforced before appending and again after appending. Logical positions retain original indices for RoPE and causal masking. Deleted positions never return after recovery. Prefix selection freezes before the question. Question and generated-token KV can exceed the prefix cap; no eviction or policy calls occur during that phase.

## Acceptance checks and numerical precision

The engineering gate compares physical compaction against a full backing cache with the same visibility mask, chunked against full causal inference, and earlier logits after perturbing future tokens. Predeclared equivalence thresholds are max JS < 0.001 and argmax agreement ≥ 0.95.

The initial BF16 equivalence attempt failed the argmax criterion (0.90625 for compaction/masking and 0.9375 for chunked/full) despite max JS below 0.001. Its console evidence is retained. The gate therefore separates FP32 numerical equivalence from BF16 episode invariants, without loosening the numerical thresholds. FP32 passes all three comparisons with complete argmax agreement. This establishes the tested cache/mask semantics; it does not guarantee bit-identical BF16 logits across different attention shapes. BF16 runs separately verify capacity enforcement, irreversible deletion, prefix freeze, and hidden-query isolation.

Gate identity binds source hashes, precision, pinned model assets, hardware, and software versions. A changed source or precision requires a new gate directory.

## Queue and measurement plan

`configs/t1/benchmark/spec.json` freezes the input namespace, checkpoint index, policies, schedules, two repetitions, order seed 31415, and baseline seed 814. There are 366 measured episodes: three cases × (12 constrained policies × five schedules + one full-cache reference) × two repetitions. One warm-up per policy/schedule on the first case adds 61 episodes. The total queue contains 427 episodes. Full cache is a quality/memory reference outside the constrained ranking.

Each cell gets a content-addressed output directory and an atomic result file. The manifest records ordered job identities, source/data/checkpoint/model hashes, hardware, software, status, and attempts. An exclusive lock prevents concurrent writers. Resume verifies identical provenance and successful-file hashes, skips successful cells, and retries only missing/failed/interrupted jobs with a new attempt number. Do not remove a lock until its process has stopped. Unit-test injected failures are labeled TEST_ONLY and are not model evidence.

For the main profile, all nine small controllers remain loaded for every method, including baselines. Before each episode, collect Python garbage, synchronize CUDA, and empty the allocator cache outside the measured region. Warm-ups are excluded from summaries. CUDA synchronization brackets each forward, scoring decision, and physical compaction. Total is synchronized wall time for the episode, including Python/diagnostic overhead but excluding model load, cleanup, scoring, JSON serialization, and queue bookkeeping. Per-forward timings separate prefix processing from question/answer processing. Policy time includes candidate construction, feature extraction, and action selection for both learned and heuristic methods; it is not pure MLP kernel time. Different generated lengths can affect total time.

Memory fields distinguish resident prefix KV at question, peak KV tensor storage including transient append and question/answer KV, allocator peak allocated/reserved bytes, and peak allocation above the episode's resident model/controller base. Compaction's old/new tensor overlap and forward/features/logit/mask workspaces contribute to GPU allocation peaks, not resident KV bytes. Reserved bytes describe the caching allocator, not additional live tensor use. This instrumented single-request profile is not production-serving latency or an OOM-proof hard memory bound.

The three cases and two repetitions support descriptive medians/ranges, not service p95/p99 estimates or efficacy confidence intervals. Estimate other queues from observed episode totals and keep model loading and orchestration overhead separate.

## Commands

Use the pinned dependencies and CUDA setup in the README; set `R1_MODEL_DIR` to the verified Qwen3-1.7B snapshot, or omit it to download the pinned revision. Run from the repository root with fresh output paths:

```powershell
python -m unittest discover -s tests -v
python scripts/t1_run.py gate --output results/my_t1_gate
python scripts/t1_run.py execute --spec configs/t1/benchmark/spec.json --gate results/my_t1_gate/gate.json --output results/my_t1_profile
# Only after an interruption or failed cell, with the identical inputs/source:
python scripts/t1_run.py execute --spec configs/t1/benchmark/spec.json --gate results/my_t1_gate/gate.json --output results/my_t1_profile --resume
```

`prepare` exports a new copy of the predeclared bridge profiling cases; committed benchmark inputs already exist. External T3 files can use the same JSONL contract and a distinct dataset namespace. Never join studies by case ID alone. Final use additionally requires explicit `allow_final: true` in a frozen spec; it remains false in all delivered T1 specs.
