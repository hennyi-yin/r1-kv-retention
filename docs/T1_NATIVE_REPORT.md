# T1 native T2/T3 delivery — December 2, 2026

## Replacement and scope

This is a fresh systems delivery based on the team's `t2-t3-prefix-v2` code and latest T3 validation interface. The old T1 experiment using withdrawn PR #1 checkpoints is superseded. None of its checkpoints, profile records, accuracy results or completion counts is used here. Historical T3 artifacts are preserved, but their old-checkpoint interoperability is not evidence for this release.

Native T1 runs CUDA FP16 with the pinned Qwen3-1.7B revision. The evaluation path is T3's Episode with whole-question feeding, its random case seed and context hash, task-specific scoring, and complete T3 result fields. Native checkpoint precision, history masking and audited matrix loading are supported. Withdrawn checkpoints are rejected by the T1 loader; pilot or incomplete native indices cannot fill the nine-main-policy matrix. Resume rejects changed source/model/precision/checkpoint provenance.

## Completed execution

| Evidence | Completed scope |
|---|---|
| Fresh native T2 pilots | Three regimes, seed 7917, 16 episodes and two updates each: 48 training trajectories and 72 initial/post-training ID-validation executions |
| FP32 semantics / FP16 invariants | Compaction-versus-mask, chunked-versus-full, causality, capacity, no resurrection, query isolation, freeze, external repeated-drop plan |
| Profile queue | 441 successful episodes: 378 measured and 63 warm-ups |
| Reference reproduction | 16 successful episodes; all eight measured reference cells match original predictions, retained positions and logical KV memory |
| T1 versus direct T3 | 12 real paired runs; prediction, retained positions, random seed, context hash and generated token IDs agree |
| Native T2 versus T3 | 18 real paired runs over three native cases and all three pilots; prefix positions agree; predictions agree in 18/18 pairs |

All profile/reproduction rows passed per-file hashes, archived-source checks, input and checkpoint identities, strict scorer replay, capacity and prefix-freeze checks. The completed real queue resumes without changing any result or attempt. Published pilot weights load with the native loader and their original hashes; they are labeled **integration pilots**, not nine completed main policies.

The T3 auditor also accepts all 189/189 explicitly expected validation-matrix rows from measurement repetition zero, with no missing, duplicate, unexpected or invariant-failing rows. Those rows are a subset of the profile, not additional episodes. The matrix declares three integration pilots and never substitutes them into the official nine-main-policy matrix.

The CPU suite passes 91 tests with 0 skips. Two inherited tests that generate final cases are deliberately deselected, keeping this delivery validation-only. Tokenizer replay uses the local snapshot, and the validation QA-builder check uses a SHA-256-verified official SQuAD dev source. Fixture rollouts/checkpoints used by unit tests are not counted as model experiments.

### Precision and query layout

FP32 compacted/masked max JS is 1.46e-08, with argmax agreement 1.00. Numerical thresholds were max JS < 0.001 and argmax agreement ≥ 0.95. Episode checks use actual FP16. This verifies tested cache semantics without promising bit-identical low-precision logits across attention shapes.

T2's canonical training runtime still feeds questions in 32-token pieces. T3 evaluation feeds the whole question, as selected by its validation protocol. Prefix decisions must agree; the prediction-agreement diagnostic above reports the actual outcome rather than silently equating these arithmetic paths. The checkpoint metadata and fresh source hashes identify the exact training/evaluation implementations.

## System measurements

The profile uses three published synthetic validation cases, three QA cases from distinct validation articles, and three matching closed-book controls. There are two repetitions, five constrained schedules, three one-seed native pilots and sink-plus-recent/K-norm/random baselines; full-cache and closed-book references are outside the constrained ranking. These are descriptive systems measurements on already-used validation data, not independent final accuracy or proof of RL superiority.

Early-drop medians (six executions per method/task):

| Task | Policy / method | n | Total ms | Decision + features ms | Compaction ms | Prefix KV MiB | Incremental allocation peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| synthetic_code | k_norm | 6 | 1359.2 | 16.1 | 14.5 | 56.00 | 103.3 |
| synthetic_code | random | 6 | 1357.6 | 16.7 | 14.9 | 56.00 | 103.3 |
| synthetic_code | sink_recent | 6 | 1410.6 | 17.3 | 14.6 | 56.00 | 103.3 |
| synthetic_code | v2-pilot-episode_random-s7917 | 6 | 1454.6 | 46.6 | 16.3 | 56.00 | 103.3 |
| synthetic_code | v2-pilot-fixed-s7917 | 6 | 1178.6 | 39.9 | 14.2 | 56.00 | 103.3 |
| synthetic_code | v2-pilot-shock-s7917 | 6 | 1422.0 | 48.1 | 16.8 | 56.00 | 103.3 |
| squad_qa | k_norm | 6 | 1083.2 | 17.1 | 14.9 | 56.00 | 103.3 |
| squad_qa | random | 6 | 1172.6 | 16.6 | 15.9 | 56.00 | 103.3 |
| squad_qa | sink_recent | 6 | 1123.9 | 16.5 | 14.4 | 56.00 | 103.3 |
| squad_qa | v2-pilot-episode_random-s7917 | 6 | 1207.2 | 46.0 | 15.4 | 56.00 | 103.3 |
| squad_qa | v2-pilot-fixed-s7917 | 6 | 1159.3 | 41.0 | 14.3 | 56.00 | 103.3 |
| squad_qa | v2-pilot-shock-s7917 | 6 | 1245.8 | 48.4 | 16.9 | 56.00 | 103.3 |

![Native system costs](../artifacts/t1_native_v2/system_costs.png)

Full reference, closed-book, per-schedule ranges, forward splits and absolute/reserved allocation are in the [cost table](../artifacts/t1_native_v2/system_costs.csv). All three controllers remain resident for every profile method. Warm-ups are excluded. Cleanup/cache release is outside the timer; forward, selection/features and compaction timings synchronize CUDA. Total includes host runtime/diagnostic overhead and excludes task scoring, serialization, model load and cleanup. Pure MLP inference is not isolated. Component medians need not sum to median total, and this is not service p95/p99.

At 1024 tokens the nominal early/late budgets both equal 458,752. Final retained prefix occupancy differs under irreversible deletion (typically 512/384); actual occupancy is recorded. Prefix KV excludes model and temporary compaction overlap. Resident peaks include query/answer KV; append peaks track temporary prefix writes. PyTorch allocation peaks include model/controllers, masks/features/logits/forward and old/new compaction workspace. Reserved bytes are allocator reservations, and driver/context/other-process memory is excluded. The prefix cap is not a total-GPU hard limit.

## Project handoff and remaining work

The native training matrix still has **0/9 main policies**. These three integration pilots do not change that count or complete T2.4/T2.5. The measured final-matrix forecast is 4.09 episode-hours for the published 11,808-job layout on this workload/hardware, before loading, orchestration, retries and warm-up; RL cost is estimated from the small pilots. The 8192-episode training allocation remains a separate resource decision.

T3 has now supplied natural-text validation data and the formal matrix tools; the earlier statement that those implementations were absent is superseded. Native loaders/precision/index support are integrated here. Formal final execution still waits for nine genuinely completed native main checkpoints and a newly recorded source/precision gate. No final inputs/labels were materialized or scored by this delivery, and no frozen final sample counts/prompts were changed. Native FP16 results cannot be pooled with T3's historical BF16 measurements.

T1.1–T1.4 and T1.6–T1.7 are complete for this release. T1.5's integration pilot and measured scheduling estimates are complete; execution/audit of the official nine-policy final matrix remains explicitly pending those checkpoints. This report does not certify full-project M3 completion.

## Reproduction

See [the protocol](T1_NATIVE_PROTOCOL.md) and `configs/t1_native_v2/study.json` for predeclared inputs, warm-ups and schedules. Commands use a fresh directory and the pinned model snapshot:

```powershell
python -m pip install -r requirements-dev.txt
$env:R1_MODEL_DIR = 'C:/path/to/pinned/Qwen3-1.7B'
$env:R1_TOKENIZER_DIR = $env:R1_MODEL_DIR
New-Item -ItemType Directory -Force results | Out-Null
python -m pytest -q -k 'not test_splits_disjoint and not test_synthetic_prompt_replay_and_span' *> results/t1_native_unit.log
python scripts/t1_native.py gate --output results/t1_native_gate_v3
python scripts/t1_native.py pilots --output results/t1_native_pilots
python scripts/t1_native.py profile --output results/t1_native_profile
python scripts/t1_native.py profile --output results/t1_native_profile --resume
python scripts/t1_native_resume.py --model-dir $env:R1_MODEL_DIR
python scripts/t1_native.py interop --output results/t1_native_interop
python scripts/t1_native.py reproduce --output results/t1_native_reproduction
python scripts/t1_native_report.py build --output results/t1_native_regenerated
python scripts/t1_native_report.py verify --output results/t1_native_regenerated
python scripts/t1_native_report.py verify
```

For the optional raw QA-builder unit test, place official SQuAD v1.1 dev at `data/raw/squad-dev-v1.1.json` with SHA-256 `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`. Without it, that one test is skipped; profiling uses committed validation inputs and does not need the raw dataset. No final case builders should be run for this validation-only reproduction.

The portable [native artifact](../artifacts/t1_native_v2/) contains fresh raw records/manifests, validation inputs/labels, source snapshots, three native pilot checkpoints and complete pilot logs/banks, correctness/interoperability/resume/reproduction evidence, measurements and a SHA-256 inventory. Model weights are not redistributed. Gate/queue provenance binds source, model assets, precision, checkpoint hashes and hardware/software versions. Recompute a new gate after changing core source; never relabel old results or bypass the main-matrix guard.
