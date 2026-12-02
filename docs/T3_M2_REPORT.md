# T3 M2 report: validated tasks, baselines and frozen final split

> Native handoff update (Dec 2): the active T1 now uses the team prefix-v2 T2 code and fresh FP16 evidence; see [T1 native report](T1_NATIVE_REPORT.md). Native loader/index/precision support and interoperability are implemented. Earlier old-checkpoint smoke results below are historical and are not reused as native evidence. Native main policies remain 0/9, so do not use the withdrawn index in the historical command examples. The final matrix is unchanged and unexecuted by the new T1.


T3 owns the tasks, baselines and evaluation. This report covers the M2 deliverables for T3:
- validated baselines, scoring and a small natural-text evaluation;
- auditable outputs for a comparison table;
- a full-cache answerability check;
- a frozen final split, sample sizes and job matrix.

It follows the [M1 protocol](T3_M1_PROTOCOL.md) and the pre-registered [M2 plan](../artifacts/t3_m2/m2_plan.json). Every number below comes from committed files under [`artifacts/t3_m2`](../artifacts/t3_m2/). Final-split results have not been generated or viewed.

## TL;DR

- **Splits are reproducible and isolated (T3.1).**
  - Synthetic retrieval: 24 validation cases and 96 final cases, 32 in each query-position stratum.
  - SQuAD v1.1 QA: 24 validation articles × 2 questions, plus 24 different final articles × 4 questions.
  - Training pool: 256 synthetic cases.
  - Two rebuilds are byte-identical. No context hash overlaps across validation, train, final and the historical pilot, and no article is shared between QA validation and final.
- **Scorer and prompts are fixed on validation (T3.2).**
  - Under the pre-registered rule, the code-cue synthetic prompt and the answer-cue QA prompt were selected.
  - Full cache reaches 100% exact match on synthetic and 77.1% on QA (F1 0.853), clearing the 80% and 60% answerability gates.
  - Closed book reaches 18.8% on QA, so most answers require the passage.
- **Baselines are verified under the shared interface (T3.3).**
  - Sink-plus-recent, K-norm and random eviction ran on all 5 schedules for every validation case: 1,440 of 1,440 episodes, with no errors, missing or duplicate rows, and every invariant check passing.
  - Seed replay reproduces 48 of 48 episodes exactly.
  - Running identical inputs through the T2 bridge gives identical retained positions and generated tokens (96/96).
  - Running them through the T1 shared runtime, including all nine main RL checkpoints, gives identical retained positions, eviction sequence and query occupancy (160/160).
  - 5 of 160 T1 predictions differ. All five come from T1 feeding the question in 32-token pieces, and all of them are wrong answers either way.
- **Validation signal is strong enough for the final comparison.**
  - On synthetic retrieval, a late drop costs 12.5–29.2 percentage points relative to an early drop at the same nominal budget, across all four heuristics.
  - The natural-text contrasts point the same way but are less precise.
- **The final split is frozen.**
  - 96 synthetic and 96 QA cases (plus 96 closed-book controls) over all 5 schedules, with no scope cuts.
  - The job matrix for T1 has 11,808 jobs. Measured runtime on the RTX 4060 laptop puts it at about 13.8 GPU-hours, of which baselines and references are 3.5 hours.

## Status against the task packages

| Item | Status | Evidence |
|---|---|---|
| T3.1 Reproducible task splits | Done | [`data/build_report.json`](../artifacts/t3_m2/data/build_report.json), [`freeze.json`](../artifacts/t3_m2/freeze.json), [`final_manifest/`](../artifacts/t3_m2/final_manifest/) |
| T3.2 Scorer and natural-text validation | Done | [`prompt_selection.json`](../artifacts/t3_m2/prompt_selection.json), [`tests/test_t3_scoring.py`](../tests/test_t3_scoring.py), [reference runs](../artifacts/t3_m2/results/reference_scored.jsonl.gz) |
| T3.3 Baseline configurations and T1 job matrix | Done | [`evidence/`](../artifacts/t3_m2/evidence/), [`t1_job_matrix.json`](../artifacts/t3_m2/t1_job_matrix.json) |
| T3.4 Aggregation, main table, timing plot | Pipeline validated on the validation split, including RL per training setting on a 246-job smoke run with all nine checkpoints; final run pending T1 | [`analysis/`](../artifacts/t3_m2/analysis/), [`smoke/`](../artifacts/t3_m2/smoke/) |
| T3.5 Uncertainty and failure analysis | Same; seed variation is reported separately from case-level intervals | [`analysis/summary.json`](../artifacts/t3_m2/analysis/summary.json), [`smoke/analysis/`](../artifacts/t3_m2/smoke/analysis/) |

The M2 target date was November 24, so this delivery is a week late. The final split is frozen, but it has not been run yet.

## Data and splits (T3.1)

| Split | Synthetic `syn-v1` | Natural QA `squad11-v1` | Purpose |
|---|---|---|---|
| Train | 256 (seeds 51000+) | – | Shared RL training pool for all three settings |
| Validation | 24 (seeds 52000+), 8 per stratum | 48 = 24 articles × 2 | Prompt selection, baseline checks, K-norm direction |
| Final | 96 (seeds 53000+), 32 per stratum | 96 = 24 articles × 4, 32 per placement | Held out; generated only by the freeze step |

**Synthetic cases**
- Each case has 47 records.
- The queried record is drawn from position thirds `first` [0,16), `middle` [16,31) and `last` [31,47).
- Pilot seeds 31000–31011 and 41000–41031 are excluded by seed and by prefix hash. The record-set hash is also checked.

**Natural QA cases**
- Source: SQuAD v1.1 dev, sha256 `95aa6a52…66972c9`.
- The 48 articles are ordered by `sha256("r1-squad-v1:<title>")` and split 24/24 into validation and final. Final-split articles are listed in the build report.
- Each prefix contains the answer paragraph plus distractor paragraphs from other articles in the same split. Distractors never contain a gold alias.
- The answer paragraph's placement cycles through first, middle and last.
- Every prefix is padded to exactly 1,024 tokens.

**Identity**
- Every case carries a stable `case_id`, a `context_hash` and its prompt version.
- The context hash is `"sha256:" + sha256` of the compact JSON token list.
- T1's validator accepts both this form and the spaced `str(list)` convention used on the T2 branch, so the two branches can share case files.

**Final split**
- The final inputs and labels are generated by `t3_run.py freeze` into the git-ignored `data/t3_final/`.
- Only the [manifests](../artifacts/t3_m2/final_manifest/) are committed: case IDs, per-case context hashes, and input and label hashes.
- Regenerating the final split gives byte-identical files:

| File under `data/t3_final/` | File sha256 (gzip, mtime 0) |
|---|---|
| `syn-v1-qwen3-nonthinking-codecue/inputs.jsonl.gz` | `bf05b161a36a323f8f2a5bbf3eb98acea26dd5413eb34190e7ef4411496e11f8` |
| `syn-v1-qwen3-nonthinking-codecue/labels.jsonl.gz` | `a3c83a0b6096dc8071ced1fc174a2e903158abf8a8a608b94ca58a9280f516ed` |
| `qa-v1-qwen3-nonthinking-answercue/inputs.jsonl.gz` | `32808aaebe44c99ed5eb19dc21341cfd042d5912aca06c275459773ad83396ca` |
| `qa-v1-qwen3-nonthinking-answercue/labels.jsonl.gz` | `fc3b7465db83293d315743cbcc08b5917c61a9265fa4492bc23816a06498f937` |
| `qa-closedbook-v1-qwen3-nonthinking-answercue/inputs.jsonl.gz` | `9a7a97cdfcfac1ead26f6f95832670671f1e8ee5774dd978ee484f05e57da9a2` |
| `qa-closedbook-v1-qwen3-nonthinking-answercue/labels.jsonl.gz` | `12c5f98da3aabca3ad517d4b4677a543e2b0c705782495ceb46b76686d0c68ea` |

The canonical content hashes (`inputs_hash`, `labels_hash`, per-case `context_hash`) are in [`freeze.json`](../artifacts/t3_m2/freeze.json) and the manifests. Use them to verify a rebuild.

## Scoring and prompt selection (T3.2)

**Scorers**
- Synthetic, `t3-strict-code-v1`: the first non-space token must be exactly the four-digit code. Alias or extra text counts as a miss.
- QA, `t3-squad-em-v1`: SQuAD normalization (lowercase, strip punctuation and articles, collapse whitespace), exact match over gold aliases, and token F1.
- Unit tests check representative correct, incorrect, malformed and alias answers.
- On all 528 synthetic validation rows, the strict scorer and the pilot rule agree.

**Prompt selection**
- Before any constrained run, full cache was run on both prompt variants per task, and closed book on both QA variants.
- The pre-registered rule picks the higher full-cache exact match. Ties go to the higher format-OK rate, then to the cue variant.

| Task | Variant | Full-cache EM | F1 | Closed-book EM | Selected |
|---|---|---:|---:|---:|---|
| Synthetic | `syn-v1-qwen3-nonthinking-codecue` | 100.0% | – | – | ✓ (tie, cue rule) |
| Synthetic | `syn-v1-qwen3-nonthinking-plain` | 100.0% | – | – | |
| QA | `qa-v1-qwen3-nonthinking-answercue` | 77.1% | 0.853 | 18.8% | ✓ |
| QA | `qa-v1-qwen3-nonthinking-plain` | 58.3% | 0.709 | 12.5% | |

**Generations**
- Generations are non-thinking: no `<think>` blocks appear, and 99.1% of rows end on a stop token.
- Full-cache QA misses are mostly span-boundary disagreements, such as "tropical climate" versus a shorter gold alias, rather than wrong passages.
- Under eviction, synthetic misses either hallucinate a code or refuse, e.g. " 365 is not present in the provided records." Refusals hit the 12-token limit and count as format failures. They are scored as misses, as the protocol specifies.

## Baselines and the validation matrix (T3.3)

**Shared definitions for every method**
- The 1,024-token prefix streams in 16 chunks of 64 tokens.
- Eviction acts on 16-position blocks.
- Positions < 8 and the 48 newest positions are protected.
- Capacity is enforced before an append (when it drops) and after every append.
- After the last prefix chunk, the retained prefix is frozen: no policy calls and no evictions during the question or decoding.

**Methods**

| Method | What it evicts |
|---|---|
| `sink_recent` | The oldest eligible block |
| `k_norm` | The eligible block with the largest mean last-layer key RMS (declared direction) |
| `k_norm_min_diag` | The smallest key RMS instead (validation-only diagnostic) |
| `random` | A uniformly chosen eligible block, using a case-level seed shared across schedules |

Exact match (%) on validation, from [`analysis/tables.md`](../artifacts/t3_m2/analysis/tables.md), with full cache as the unconstrained reference:

| Task (n) | Method | fixed_256 | fixed_448 | fixed_512 | early_drop | late_drop |
|---|---|---:|---:|---:|---:|---:|
| Synthetic (24) | sink_recent | 25.0 | 54.2 | 62.5 | 62.5 | 37.5 |
| | k_norm | 25.0 | 45.8 | 45.8 | 50.0 | 33.3 |
| | random | 20.8 | 33.3 | 45.8 | 54.2 | 25.0 |
| | *k_norm_min_diag* | 37.5 | 45.8 | 50.0 | 50.0 | 37.5 |
| | *full cache* | 100.0 | | | | |
| QA (48) | sink_recent | 35.4 | 43.8 | 47.9 | 45.8 | 35.4 |
| | k_norm | 29.2 | 45.8 | 47.9 | 50.0 | 43.8 |
| | random | 35.4 | 50.0 | 41.7 | 47.9 | 33.3 |
| | *k_norm_min_diag* | 33.3 | 43.8 | 41.7 | 45.8 | 45.8 |
| | *full cache* | 77.1 | | | | |

The [tables](../artifacts/t3_m2/analysis/tables.md) also report:
- evidence-retention rates;
- the full-cache-correct subset with its denominators (24 synthetic and 37 QA cases);
- QA accuracy split by closed-book correctness (9 of 48 cases are answerable closed-book; they stay in the denominator);
- runtime and memory.

### Matched-budget timing contrast

![Late minus early, validation](../artifacts/t3_m2/analysis/timing_late_minus_early.png)

| Task | Method | Late − early (pp) | 95% CI | Late-only / early-only cases |
|---|---|---:|---|---|
| Synthetic | sink_recent | −25.0 | [−33.3, −12.5] | 0 / 6 |
| Synthetic | k_norm | −16.7 | [−29.2, −4.2] | 1 / 5 |
| Synthetic | random | −29.2 | [−50.0, −8.3] | 1 / 8 |
| Synthetic | k_norm_min_diag | −12.5 | [−25.0, 0.0] | 0 / 3 |
| QA (24 articles) | sink_recent | −10.4 | [−20.8, 0.0] | 1 / 6 |
| QA | k_norm | −6.2 | [−16.7, +4.2] | 2 / 5 |
| QA | random | −14.6 | [−31.2, 0.0] | 3 / 10 |
| QA | k_norm_min_diag | 0.0 | [−10.4, +8.3] | 2 / 2 |

**How the intervals were computed**
- Paired bootstrap with 10,000 resamples and RNG seed 20261124.
- Synthetic cases are resampled within position strata. QA resamples article clusters.
- These are validation estimates for planning, not test results.

**What "matched budget" means here**
- Early and late drops have the same nominal budget (458,752 token-chunks, equal to `fixed_448`), the same 256/512 extrema and the same four-chunk low window.
- Their realized token-weighted occupancy is also identical: 323,584 for both.
- The difference is that after a late drop only two chunks remain to refill the cache. A late drop therefore reaches the query with 384 resident prefix tokens, against 512 for an early drop.
- This is a property of irreversible deletion, which T1 also reports. The final report must describe the contrast as "same budget, different timing", not "same cache at the query".

### K-norm diagnostic and direction

![Block K-RMS spread](../artifacts/t3_m2/analysis/k_norm_spread.png)

- The spread of eligible blocks' last-layer key RMS within one eviction step is small. The median (max − min) divided by the chosen score is 3–12%, around a median score of about 3.1–3.3.
- This is consistent with Qwen3's learned key RMSNorm flattening the scores, so K-norm is close to an arbitrary but deterministic choice.
- Reversing the direction changes schedule-averaged exact match by +4.2 pp on synthetic [−14.2, +23.3] and −1.2 pp on QA [−15.0, +14.2].
- Neither direction is distinguishable, so the M1 direction (evict the largest) stays. `k_norm_min_diag` is kept out of the final matrix. The decision is recorded in [`decisions.json`](../artifacts/t3_m2/decisions.json).

### Integrity checks

| Check | Result | File |
|---|---|---|
| Reference audit: full cache on 4 prompts, closed book on 2 | 240/240 expected keys, no missing, duplicate or unexpected rows, 0 invariant failures | [`audit_reference.json`](../artifacts/t3_m2/evidence/audit_reference.json) |
| Matrix audit: 4 methods × 5 schedules × 72 cases | 1,440/1,440, 0 failures | [`audit_matrix.json`](../artifacts/t3_m2/evidence/audit_matrix.json) |
| Seed replay: random and k_norm × early/late, 6 cases per task | 48/48 identical kept positions, eviction sequence, generated IDs and seed | [`replay_syn.json`](../artifacts/t3_m2/evidence/replay_syn.json), [`replay_qa.json`](../artifacts/t3_m2/evidence/replay_qa.json) |
| T2 bridge (`codex/t2-training` d8d81b4): 2 checkpoints + sink_recent + k_norm, 3 schedules, 8 cases | 96/96 identical retained prefix, generated IDs and query occupancy | [`interop_t2_bridge.json`](../artifacts/t3_m2/evidence/interop_t2_bridge.json) |
| T1 shared runtime (`codex/t1-runtime` 723561c): full cache, sink_recent, k_norm, k_norm_min_diag, random, all 9 main checkpoints; 3 schedules, 4 cases | 160/160 identical retained prefix, eviction sequence, generated-token count and query occupancy; 155/160 identical prediction text, with all 5 differences explained by query chunking (below) | [`interop_t1_runtime.json`](../artifacts/t3_m2/evidence/interop_t1_runtime.json) |
| Engineering gate: physical compaction vs masking | JS < 0.001, argmax agreement 1.0, no resurrection; KV storage 29.4 MB → 10.8 MB | [`engineering_gate.json`](../artifacts/t3_m2/evidence/engineering_gate.json) |

**What the audit checks on every row**
- the expected and observed join keys;
- 16 chunks covering 1,024 tokens;
- the per-chunk capacity trace against the declared schedule;
- the nominal budget;
- the capacity before and after each append;
- that protected positions are retained;
- zero policy calls or evictions after the prefix;
- that query occupancy equals the last trace entry;
- the decode limits;
- the context hash against the input file;
- that one random seed per case is shared across schedules, and that it equals the T3 convention below (rows seeded the T1/T2v2 way fail the audit: a negative test with those seeds flags all 360 validation random rows).

**Query feeding.** The 5 prediction differences against T1 come from one implementation difference:
- T1 feeds the question in 32-token forward passes. The questions are 33 tokens (synthetic) and 26–42 tokens (QA).
- T3 and the T2 bridge feed the whole question in one pass.
- The math is identical, but BF16 attention kernels round differently, which can flip a near-tie argmax during decoding.

The attribution check confirms that this explains all five:
- With 32-token query pieces, the T3 runtime reproduces T1's output exactly (5/5).
- Fed whole, it reproduces its own original output.
- All five pairs are late-drop episodes whose evidence was evicted, and both outputs are wrong.

The frozen decision is to feed the whole question in one pass, as all validation results did. It is written into `decisions.json` and the job-matrix rules.

**Random seed convention.** Both runtimes sample random blocks with the same algorithm, but they derive the case seed differently:
- T3: `sha256("t3-random-v1:814:<case_id>")`.
- T1/T2v2: `814 + sha256(case_id)[:8]`.

The T1 check verifies algorithm identity by injecting T1's seed into the T3 runtime. The frozen evaluation uses the T3 convention, recorded in each row as `random_case_seed`. Each of the 960 random jobs in the job matrix carries its precomputed `random_case_seed`, so T1 seeds the block sampler with that value and does not derive one itself.

## Freeze and job matrix (handoff to T1)

[`decisions.json`](../artifacts/t3_m2/decisions.json) was recorded before the final split was generated. It fixes:
- the prompts;
- 96 synthetic cases and 4 QA questions per final article;
- the five schedules;
- the constrained methods `sink_recent`, `k_norm`, `random` and `rl`, plus the references `full_cache` and `closed_book`;
- the decode settings;
- validation-only RL checkpoint selection;
- the bootstrap settings.

[`freeze.json`](../artifacts/t3_m2/freeze.json) records:
- the realized counts: 96 synthetic (32/32/32) and 96 QA over 24 articles (32/32/32 placements), with no shortfalls;
- zero overlap with validation, train, pilot and validation articles;
- the model and tokenizer revisions;
- source hashes and the git state: code commit `dfd23f7`, no uncommitted changes to tracked sources.

The split was first frozen at `1271d2d` and re-frozen twice after handoff tooling was added (per-job random seeds at `58ef01f`; the matrix runner, final-split materialization and matrix-exact audit at `dfd23f7`). Each re-freeze reproduced byte-identical final inputs, labels and manifests, and the job list hash is unchanged since `58ef01f`.

[`t1_job_matrix.json`](../artifacts/t3_m2/t1_job_matrix.json) and its `.jobs.jsonl.gz` list every final job keyed by `(case_id, prompt_version, method_id, schedule_id, checkpoint_id)`. Random jobs also carry `random_case_seed` (null for other methods):

| Prompt | Jobs |
|---|---:|
| Synthetic: full cache 96; sink_recent, k_norm, random 480 each; RL 4,320 (9 checkpoints × 5 schedules × 96) | 5,856 |
| QA: same layout | 5,856 |
| QA closed book | 96 |
| **Total** | **11,808** (matrix hash `sha256:c1baba68…`) |

**Runtime estimate**
- Measured means on the RTX 4060 Laptop (Windows quiet power mode, CPU-bound kernel-launch overhead) are 4.8 s per synthetic episode and 3.6 s per QA episode.
- That gives about 13.8 GPU-hours for the whole matrix: about 3.5 h for baselines and references, and about 10.3 h for RL.
- No cuts are needed. Before launch, T1 should re-time RL episodes on its own GPU.

### Running the final matrix (for T1)

T1's launcher (`t1_run.py execute`) reads its own spec format and writes T1 records. Those records lack fields the T3 scorer and audit need (`prompt_version`, `eviction_events`, `nominal_prefix_budget`, `random_case_seed`, `checkpoint_id`), use a different context-hash serialization, derive random seeds differently and feed the question in 32-token pieces. So the final matrix runs through the T3 runtime with one resumable command. T1 still owns GPU scheduling, and its resource profiling is unaffected.

```bash
PY=./.venv/Scripts/python.exe          # or python
IDX=<path to T2's checkpoint_index.json>   # e.g. artifacts/t2_v1/checkpoint_index.json on codex/t1-runtime
# 1. rebuild the git-ignored final split and verify it against freeze.json (needs data/raw/dev-v1.1.json)
$PY scripts/t3_run.py materialize-final
# 2. pre-flight: matrix hash, inputs, nine checkpoint hashes and settings, random seeds; runs no episode
$PY scripts/t3_run.py run-matrix --matrix artifacts/t3_m2/t1_job_matrix.json --checkpoint-index $IDX     --output results/t3_final/run --allow-final --verify-only
# 3. run (resumable: rerun the same command after an interruption; failed jobs are retried, never dropped)
$PY scripts/t3_run.py run-matrix --matrix artifacts/t3_m2/t1_job_matrix.json --checkpoint-index $IDX     --output results/t3_final/run --allow-final
#    several GPUs: add --shard 1/2 and --shard 2/2 with separate --output directories
# 4. score and audit against the exact job list (T3 does this, T1 may too)
$PY scripts/t3_run.py score --results results/t3_final/run/results.jsonl     --labels data/t3_final/*/labels.jsonl.gz --output results/t3_final/scored.jsonl.gz
$PY scripts/t3_run.py check --scored results/t3_final/scored.jsonl.gz --inputs data/t3_final/*/inputs.jsonl.gz     --expect-methods full_cache closed_book sink_recent k_norm random rl     --matrix artifacts/t3_m2/t1_job_matrix.json --checkpoint-index $IDX --output results/t3_final/audit.json
```

What the runner and audit guarantee:
- **Inputs.** The runner refuses inputs whose hash differs from the frozen manifest, a job list that does not match the matrix hash, the final split without `--allow-final`, and uncommitted changes to tracked sources.
- **Checkpoints.** RL slot *k* is the *k*-th `role: main` entry of the checkpoint index. The runner requires exactly nine main entries, three per training setting, checks every file against its index hash, and writes `checkpoint_id`, `training_setting`, `policy_seed` and `checkpoint_sha256` on each RL row. With the current T2 index (`codex/t1-runtime`), the pre-flight on the final matrix passes. A tampered hash or a missing checkpoint is refused.
- **Completeness.** With `--matrix`, the expected keys are exactly the 11,808 jobs. A checkpoint that never ran is reported missing, which the row-inferred audit used for validation could not detect. RL rows whose provenance differs from the index fail.
- **Seeds.** Each random row's seed must equal the matrix seed and the T3 convention.

**Smoke run.** The same commands ran on a 246-job validation matrix with the same layout: 2 synthetic, 2 QA and 2 closed-book cases, all methods, all nine checkpoints. The run was interrupted after 12 jobs and resumed. It produced 246/246 rows, the matrix-exact audit passed, and the analysis produced per-setting RL tables and seed variation. See [`smoke/`](../artifacts/t3_m2/smoke/). These are validation cases, so the numbers are a pipeline check, not results.

**RL in the analysis.** RL rows are grouped by training setting (`rl:fixed`, `rl:episode_random`, `rl:shock`). For the accuracy table and the paired bootstrap, each case's EM is first averaged over the three policy seeds of the setting. Variation across seeds is reported separately (per-checkpoint EM by schedule, and the per-seed late − early estimate with its SD), as T3.5 requires. Earlier code would have pooled the nine checkpoints and, in the timing contrast, kept only one checkpoint per case. It never ran on RL rows, and the fix leaves every validation table byte-identical.

### Interfaces with T1 and T2 (checked Dec 1)

- **T2 has two implementations.** `codex/t2-training` (on `codex/t1-runtime`) delivered nine BF16 main checkpoints plus three ablations, schema `r1-t2-policy-v1`. Branch `T2` (`02b0f0d`) holds a separate prefix-v2 study with three short pilots and 0/9 main runs. `docs/T2_BRANCH_COMPARISON.md` on the T1 branch says the team must choose one before final evaluation. T3 loads `r1-t2-policy-v1`. With both the T2 and the T1 loader, it gives identical eviction decisions on every pair checked. If the team adopts prefix-v2, T3's loader needs that schema and an interop check before its checkpoints enter the matrix. The job matrix itself does not change, because its RL slots are filled from whichever index is supplied.
- **Training data.** The delivered policies were trained on T2's own synthetic generator (`t2-synthetic-v1-nonthinking-codecue`: 44 records, then neutral padding), not on T3's training pool. The T3 final evaluation is therefore also a shift from the training construction, and the report should say so. T2's documents state that the final seed range 53000–53999 and natural-text cases were never used. T3's final split is isolated from T3's own validation, train and pilot data by context hash.
- **Precision.** All T3 evidence uses CUDA BF16. The prefix-v2 pilots used MPS FP16 and are not comparable without a new gate.

## Reproduction

```bash
# environment: Python 3.13 venv with torch 2.11.0+cu128 and transformers 4.57.6;
# model Qwen/Qwen3-1.7B at revision 70d244cc… in R1_MODEL_DIR; SQuAD dev-v1.1 at data/raw/
PY=./.venv/Scripts/python.exe   # or python
$PY -m pytest -q tests                              # 13 tests
$PY scripts/t3_run.py build                         # validation splits (byte-identical rebuild)
$PY scripts/t3_run.py build-train --prompt-version syn-v1-qwen3-nonthinking-codecue
bash scripts/t3_m2_stage1.sh                        # full cache + closed book -> prompt selection
$PY scripts/t3_run.py select-prompts --scored results/t3_m2/reference/scored.jsonl.gz --output artifacts/t3_m2/prompt_selection.json
bash scripts/t3_m2_stage2.sh syn-v1-qwen3-nonthinking-codecue qa-v1-qwen3-nonthinking-answercue
$PY scripts/t3_interop_t1.py --t1-src <extracted codex/t1-runtime> --t1-commit <sha> \
    --inputs artifacts/t3_m2/data/validation/{syn-v1-qwen3-nonthinking-codecue,qa-v1-qwen3-nonthinking-answercue}/inputs.jsonl.gz \
    --cases 2 --output results/t3_m2/interop_t1_runtime.json   # then rerun with --attribute for the query-chunk check
$PY scripts/t3_run.py analyze --scored artifacts/t3_m2/results/reference_scored.jsonl.gz \
    artifacts/t3_m2/results/matrix_scored.jsonl.gz --output artifacts/t3_m2/analysis
$PY scripts/t3_run.py freeze --decisions artifacts/t3_m2/decisions.json
$PY scripts/t3_run.py matrix --freeze artifacts/t3_m2/freeze.json --output artifacts/t3_m2/t1_job_matrix.json
```

`evaluate` is resumable: it skips completed result keys and refuses the final split unless `--allow-final` is passed. The committed scored files regenerate the tables, the timing plot and the K-norm diagnostic exactly.

## Limits of the validation evidence

- **Small samples.** The validation sample is 24 synthetic cases in 3 strata and 48 QA cases in 24 articles, so the intervals are wide. They show that the timing contrast is detectable, not how large it is. With at most 24 final articles, QA intervals will remain descriptive.
- **Not the same cache at the query.** Late drops reach the query with fewer resident tokens (384 vs 512) despite equal nominal and token-weighted budgets.
- **Closed-book answers.** 9 of the 48 validation QA cases are answerable closed-book. They stay in the denominator, and results are also reported stratified by closed-book correctness.
- **Runtime depends on this machine.** It was measured on a laptop GPU in a power-saving mode and is dominated by per-forward CPU overhead. It is an upper bound for planning.
- **RL is not in the validation matrix.** RL was validated only through the T2 and T1 interop checks. T2 selects its checkpoints on validation data and owns that evidence.
