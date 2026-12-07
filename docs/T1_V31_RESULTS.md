# T1 v3.1 BF16 systems results — 2026-12-04

**Historical scope:** This report records the December 4 untrained-controller engineering study. The two real canonical pilots have since completed and passed their existing acceptance checks; see the [December 6 pilot execution report](T1_V31_PILOT_RESULTS.md). Its new trained-checkpoint evidence is separate from the measurements below.

Evidence: `artifacts/t1_v31_readiness/`. This is a development-validation systems sample, with zero optimizer steps and an unchanged seed-7917 untrained controller. It makes no learning or accuracy claim.

## Checks

- Official actual-BF16 engineering gate: pass. Chunk/full max JS 0.00044642; compact/masked max JS 0.00040128; both argmax agreements 1.0. Future perturbation leaves earlier logits unchanged. Physical KV compaction and no resurrection pass.
- Profile: 56/56 successful cells (42 measured, 14 warmups), covering three published validation cases, two schedules and seven methods.
- Native T2/T3 checks: 6/6 profile pairs plus 2/2 independently rerun reference pairs agree in both retained prefix positions and generated answer. Each also passes a prefix-only native proxy validation.
- Fresh reference queue: 28/28 successful cells (14 measured, 14 warmups). All 14 measured outputs exactly reproduce original retained positions, generated IDs and prediction; timings are measured afresh.
- Completed-queue resume: callback never runs; all 59 file hashes remain identical.
- Regression suite: 155 passed, 1 skipped, 2 intentionally deselected final-generating tests, 1 failed. The failure is the inherited `tests/test_t2v2_notebook.py::test_embedded_source_is_exact_and_rejects_corruption`: the old v2 notebook embeds stale source relative to the combined dependency base. This T1 change does not edit T2 notebook/training code; the failure remains an explicit reproduction handoff item. The skip is the optional local SQuAD-data test.
- Final split unopened; no pilot/main/ablation/control training executed by T1.

## Matched systems sample

Per method: six measured episodes. Time values are medians; memory values are maxima across those episodes. Resident KV includes query/answer append after prefix freeze; it is distinct from the prefix capacity. Absolute GPU allocation includes model weights and live controller buffers. Incremental allocation subtracts the episode baseline. Reserved allocator memory and transient append storage are recorded separately in raw rows.

| Method | Total ms | Policy ms | Compaction ms | Resident KV MiB | Peak GPU GiB | Incremental MiB |
|---|---:|---:|---:|---:|---:|---:|
| full_cache | 838.39 | 0.00 | 0.00 | 115.83 | 3.365 | 154.05 |
| sink_recent | 900.94 | 14.14 | 7.11 | 59.83 | 3.315 | 103.29 |
| k_norm | 868.48 | 27.25 | 6.45 | 59.83 | 3.315 | 103.29 |
| random | 995.16 | 17.55 | 8.65 | 59.83 | 3.315 | 103.29 |
| position_prior | 1041.68 | 34.48 | 8.25 | 60.48 | 3.315 | 103.29 |
| Oracle (privileged) | 962.90 | 26.90 | 6.95 | 59.83 | 3.315 | 103.29 |
| Untrained v3 controller | 1228.17 | 96.65 | 9.25 | 60.48 | 3.315 | 103.29 |

CUDA synchronization and per-episode cache clearing apply consistently. Counts are repeated engineering observations, not independent learning seeds; method order is fixed and no confidence intervals are claimed. Oracle receives labels and is excluded from constrained-comparator rankings. These small-sample numbers should be replaced by trained-checkpoint measurements before the final report.

The six prefix-only native proxy episodes have median 712.98 ms. Multiplying that by 15 × 1,536 gives 4.56 GPU-hours of illustrative inference-only work. This is not a training time forecast: it excludes stochastic rollout graphs/backward, optimizer, checkpoint I/O, scheduled validation and diagnosis, and uses a different schedule/task mixture. The T2 owner should measure real pilot throughput before reserving the formal queue.

## Outstanding dependencies

The source-integrated T2 v3.1 branch remains pending review/merge. Its old v2 notebook payload needs synchronization by its owner if that delivery path is retained. The two real v3.1 pilot results and acceptance diagnosis remain absent; consequently all 15 formal candidates stay unlaunched. T1 can deliver final trained-controller system costs only after accepted checkpoints exist. See [handoff and reproduction commands](T1_V31_HANDOFF.md).
