# T1 native T2/T3 systems protocol — v2

This replaces the withdrawn T1 study based on PR #1's `r1-t2-policy-v1` checkpoints. No old checkpoint, profile row, accuracy result or completion count enters this release. Stable queue/schedule/correctness utilities are reused as code, and all evidence is generated afresh.

## Canonical dependencies and boundaries

The integration base contains the team's T2 `02b0f0d`, the review fixes `efbfcba`, and T3 `058031e`. It is an integration checkout; it does not claim these open PRs are merged into main. Original team experiments and historical artifacts are preserved as historical evidence. In particular, T3's earlier interoperability/246-row smoke used the withdrawn checkpoints and is not the evidence for this native integration.

Native T2 checkpoint schema is `t2-t3-prefix-v2`. Three fresh canonical pilot jobs (fixed, episode-random, shock; seed 7917, 16 episodes, batch 8, two updates each) exercise the interface on CUDA FP16. They are integration pilots, not the nine main training jobs, additional independent seeds, or substitutes for final policies. They use T2's 256-context native pool, strict reward, `Code:` prompt, optimizer, ID validation selection and source-bound provenance unchanged. There are 48 training trajectories and 72 initial/post-training ID-validation executions across the three pilots; these counts describe executions, not independent examples.

T1 evaluation delegates to the T3 episode implementation. It uses whole-question feeding, T3 context hashes/random seeds/row fields, physical block compaction, task-specific scorers and the frozen prefix boundary. Optional forward injection, profiling, and external plans are added to the same Episode class; ordinary T3 callers retain their existing defaults. The new native adapter carries checkpoint precision/history-feature metadata, applies the history mask during feature construction, and rejects undeclared precision transfer. T1 refuses the withdrawn schema. The final-matrix resolver supports an audited native main index and refuses pilot/incomplete indices.

T2's training runtime retains its declared 32-token question pieces; T3 evaluation uses its whole-question convention. The paired native-runtime check requires identical prefix selection and records prediction agreement separately. Any numeric query-layout effects are reported, not silently described as identical training/evaluation arithmetic. Training data contain 32 records and differ from T3's synthetic validation construction; these are separate versioned task namespaces.

## Inputs and planned execution

Prepared inputs contain three already-published T3 synthetic validation cases, three QA validation cases from distinct articles, and the three matching closed-book inputs. They use T3's selected synthetic Code cue and QA Answer cue. Inputs and labels are separate files; labels never enter the policy observation or episode. No final split is materialized, read, scored or used for tuning.

`configs/t1_native_v2/study.json` freezes FP16, two measured repetitions, five schedules (fixed 256/448/512, early/late drop), order seed 31415, and pilot identities. For each of six open-context cases there are three native pilots, three constrained heuristics and full cache. Three closed-book cases run once per repetition. This gives 378 measured episodes. One warm-up per task/prompt, policy and schedule adds 63, for **441 profile episodes**. A fresh reference queue repeats eight measured cells (one synthetic and one QA case, one pilot and sink-plus-recent, early/late), plus eight warm-ups.

The correctness gate uses FP32 to verify compacted/masked and chunked/full logit equivalence (max JS < 0.001, argmax agreement ≥ 0.95) and future-token causality. Actual FP16 episodes separately check pre-/post-append caps, irreversible deletion, hidden-query isolation, prefix freeze, and an externally supplied repeated-drop plan. The numerical gate does not promise bit-identical lower-precision logits across different attention shapes.

Real interoperability checks compare T1 against direct T3 on synthetic and QA inputs using sink, random and native RL under both timing schedules (12 pairs). Another 18 pairs compare all three native pilots against T2's runtime on three native synthetic validation cases and the timing pair. Prefix positions must match; native-T2/T3 predictions are a recorded query-layout diagnostic. No accuracy threshold is used to select configurations.

## Measurements and reproducibility

All three small controllers stay loaded for every method in the profile. Each cell performs garbage collection, synchronization and allocator-cache release outside the timed region. Prefix and question/answer forward timers synchronize CUDA; T3 already synchronizes decision/feature and compaction timing. Total includes runtime/host diagnostics but excludes loading, scoring, cleanup and output serialization. Warm-ups are excluded from statistics. Small-case medians/ranges are descriptive; no production tail-latency or speedup claim follows from this profile.

Memory distinguishes retained prefix KV at query, resident KV including later question/answer writes, transient prefix-append KV, absolute PyTorch allocation/reservation peaks, and incremental allocation above the model/controller base. Allocation peaks include feature/mask/logit/forward and old/new compaction workspace. Driver/context allocations and other processes are excluded. Prefix capacity is not a hard total-GPU bound; query/decode writes may exceed it.

The atomic queue uses an exclusive lock, separate attempt files, configuration/source/model/checkpoint identities and successful-file hashes. Resume skips verified successes and retries failed/interrupted cells. Changed provenance or output corruption requires a new output. The completed real queue is resumed as a no-op check. An independent output directory verifies predictions, retained positions and logical memory against the original reference. Timing and allocator peaks may vary.

Schedule pairs share append boundaries, extrema, low-capacity duration and nominal weighted capacity. At 1024 tokens their nominal budget is 458,752; early/late final occupancy can differ (512/384) because deletion is irreversible. Log realized occupancy rather than claiming equal final cache size.

## Commands and remaining project work

Use the README CUDA setup and `requirements-dev.txt`, and set `R1_MODEL_DIR` to the pinned model snapshot. Local weights are independently SHA-256 checked against `model_assets.json` before each run. Fresh output directories are required:

```powershell
python scripts/t1_native.py prepare  # committed inputs already exist; omit on an ordinary checkout
python scripts/t1_native.py gate --output results/t1_native_gate_v3
python scripts/t1_native.py pilots --output results/t1_native_pilots
python scripts/t1_native.py profile --output results/t1_native_profile
python scripts/t1_native.py profile --output results/t1_native_profile --resume
python scripts/t1_native.py interop --output results/t1_native_interop
python scripts/t1_native.py reproduce --output results/t1_native_reproduction
```

The native main matrix remains 0/9 until T2 actually trains/audits its nine policies. T1's native final-matrix adapter refuses to replace them with pilots. T3's published final matrix and data isolation remain intact, but FP16 native checkpoints require a declared FP16 execution and fresh source/precision-specific gates. The candidate 8192-episode allocation is not approved by profiling a 16-episode pilot. Final execution, formal task-quality statistics and the report freeze remain shared follow-up work.
