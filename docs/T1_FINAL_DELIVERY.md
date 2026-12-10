# T1 execution and systems delivery — December 9, 2026

T1 has completed the frozen training queue, final prediction execution, scoring/coverage checks and trained-controller system-cost study. The delivery supplies reproducible evidence and inputs for the team's analysis. It does not determine the research hypotheses, statistical significance or Task U equivalence result.

## Completed execution

| Delivery | Verified output |
|---|---|
| Formal training | 9 main + 3 content ablations + 3 Task U controls; 15 real runs |
| Training budget | 48 updates and 1,536 prefix-only rollouts per run; 720 updates and 23,040 rollouts total |
| Checkpoints | 45 byte-verified initial/best/final files; three passing canonical stage indexes |
| Final predictions | Task P 11,136; Task U 3,456; SQuAD 5,952; total 20,544 |
| Final score/coverage | 20,544 scored rows; no missing/duplicate/wrong-model/foreign-checkpoint/seed-coverage failures |
| System costs | 856 measured validation episodes + 214 warmups; all 18 actual checkpoint slots; 114 task/role/schedule cost rows |
| Fresh reference | Six new portable-driver episodes reproduce retained positions, generated token IDs and answers exactly |

The final plan is the committed T3 plan, unchanged: `plan_id` is `sha256:df0337f7e0519fcc2b79fb4413e5b912a10b9d5053a5d2973111d6c8dc683115`. Formal training used merged main `5c4d31a`; evaluation used `8abdea0`. Their frozen training-source bytes agree. The evaluated model is pinned Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, CUDA BF16 on RTX 5070, torch 2.11.0+cu128 and transformers 4.57.6. No pilot or withdrawn v2 checkpoint counts as a formal policy.

Final scope is 96 cases each for P/U/QA. The additional 96 closed-book input entries reuse the QA questions under their declared prompt and are not additional independent cases. Checkpoint selection used the frozen ID-validation rule, not final predictions. T1 did not change rewards, hyperparameters, gates, final scope or analysis choices after final access.

The first formal run was interrupted after 13 committed updates. The missing processes and stale locks were documented, the locks were archived, and canonical resume restored the committed checkpoint/RNG state. A separate hidden Windows launcher then completed the queue. All 15 runs have exactly 48 verified journal updates; the partial attempt is not double-counted. Original logs and the recovery receipt are retained.

## Independent final audit

Packaging re-ran canonical `verify_run(require_current=True)` on every run, checked all 45 checkpoint hashes against the three indexes, and checked current model/source identities. It then re-scored the 20,544 original predictions in a fresh process context. The resulting scored file is byte-identical to the original, and a fresh full coverage check passes. Every cost-cell result hash and the cost-table hash were also verified. These checks validate execution and lineage, not a scientific superiority claim.

## System-cost protocol and results

Costs use the published validation sets, with two cases per task, all five schedules, the real main/ablation/control/initial slots, the declared heuristics and privileged references. Two measured repetitions follow one warmup per task/prompt/method/slot/schedule. Measured cell order is shuffled with seed 31415. CUDA timings synchronize forward, selection and compaction; garbage collection and allocator-cache clearing occur outside each timed episode. All controllers remain resident consistently across comparisons.

The following Task P rows use the same `fixed_448` prefix schedule. Full cache is an unconstrained reference. Times are medians; memory columns are maxima across observations.

| Method | Observations | Selection/controller ms | Compaction ms | Total ms | Resident KV MiB | Peak allocated GiB |
|---|---:|---:|---:|---:|---:|---:|
| Random | 4 | 15.86 | 7.99 | 794.90 | 52.83 | 3.306 |
| RL shock, three actual seeds | 12 | 77.51 | 7.73 | 871.68 | 52.83 | 3.306 |
| Full cache, reference | 4 | 0 | 0 | 769.78 | 115.83 | 3.365 |

The learned controller has a measurable selection cost in this instrumented sample. Physical KV storage is lower than full cache, while the change in total process allocation is much smaller because model weights remain resident. These observations do not establish throughput or latency superiority: output lengths can differ, synchronized instrumentation adds overhead, only two validation cases per task were profiled, and other GPU processes could exist. External GPU exclusivity was not guaranteed. Do not describe these numbers as an uncontended serving benchmark or infer accuracy from a cost row.

Definitions:

- **Resident KV** is physical K/V tensor storage after enforcement, including query/answer append after the prefix freeze.
- **Transient append KV** is the peak during prefix append before enforcement/compaction. It is separate from the nominal prefix cap.
- **Allocated/reserved GPU memory** is measured by PyTorch for this process, not whole-device memory. Incremental allocation subtracts the episode's baseline; absolute allocation includes the model, controllers, KV and temporary workspace.
- **Seeds/repetitions:** actual policy seeds remain distinct; case/repetition observations are not extra independent training seeds. Reported medians do not provide uncertainty over general serving workloads.
- **Ablation:** the frozen implementation masks content features; it is not an implementation that removes all feature-preparation work. Its row cannot identify the cost of deleting projection code.

[Full cost table](../artifacts/t1_delivery_20261209/costs/by_task_role_schedule.csv) · [Fixed-448 table and references](../artifacts/t1_delivery_20261209/costs/fixed448_and_references.csv)

![Selection and compaction costs](../artifacts/t1_delivery_20261209/costs/selection_compaction_fixed448.png)

![Physical resident and transient KV](../artifacts/t1_delivery_20261209/costs/resident_transient_KV.png)

PDF versions are beside the PNG figures. Raw validation cost observations, warmup flags and provenance are in the release archive.

## Reproduction and team handoff

See [T1 reproduction and artifact commands](T1_REPRODUCTION.md) and the [artifact manifest](../artifacts/t1_delivery_20261209/manifest.json). Full raw runs, predictions, scored rows and cost cells are published as hash-inventoried [release assets](https://github.com/hennyi-yin/r1-kv-retention/releases/tag/t1-v31-delivery-20261209). The repository keeps the reports, figures, check receipts, exact executed drivers and a lightweight checkpoint bundle. Model weight shards and final input labels are not republished in this delivery.

- **T2 receives:** complete per-update logs/journals, checkpoint identities, 15 passing runs and raw learning/validation records for its training/ablation/seed analysis.
- **T3 receives:** the unchanged plan, all 20,544 scored predictions, 12 run configurations, complete coverage and raw predictions. It owns the paired bootstrap, Holm family, Task U equivalence and accuracy/failure interpretation.
- **T1 supplies:** this systems section, figures/tables, audited execution and reproduction evidence. All T1 package items now have current v3.1 evidence; the shared paper/submission is not marked complete by this handoff.
