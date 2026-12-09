# T3 v3 evaluation runner · 2026-12-06

`scripts/t3_v3_run.py` replaces the M2 launcher (`scripts/t3/matrix_run.py`) for v3, as approved in the
[12/6 T2 decision](../configs/t2/v31_decision_20261206.json) (`final_runner.extension_approved`).
The M2 launcher, `t3_run.py` and `t3_taskp.py` are bound into the T2 training freeze and the T1 gate, so they
are **not modified**; the training freeze stays valid. The new runner is bound instead into its own plan record
(`sources` = the training-freeze closure plus `t3_v3_run.py`, `t3_tasku.py`, `t3_v3_analysis.py`).

## What one plan covers

| Task | Cases | Per case | Final jobs |
|---|---:|---|---:|
| Task P `synthetic_priority` | 96 | full_cache + 5 schedules × (sink_recent, k_norm, random, position_prior, oracle† + 15 trained + 3 untrained) | 11,136 |
| Task U `synthetic_code` | 96 | full_cache + 5 schedules × (sink_recent, k_norm, random, position_prior + 3 control) | 3,456 |
| SQuAD `squad_qa` (M2 scope) | 96 | full_cache + closed_book + 5 schedules × (sink_recent, k_norm, random + 9 main) | 5,952 |

† privileged reference: the only method that reads labels; reported apart, never ranked.

The validation plan uses the published validation sets (24 / 24 / 48 cases): 6,624 jobs.

## Checkpoint slots

Slots are typed, `<stage>:<regime>:s<seed>:<best|initial>`, and resolved by the T2 index entry's
training setting and policy seed, **never by array order**:

- `main:{fixed,episode_random,shock}:s{7917,15511,29009}:best`: 9 Task P policies (P and QA);
- `ablation:shock:s*:best`: 3 content-ablated policies (P);
- `control:fixed:s*:best`: 3 Task U policies (P and U; training task recorded as `synthetic_code`);
- `main:shock:s*:initial`: 3 shared initializations, run with the RL code path and written as
  `method_id: "untrained"` (analysis label `untrained:main:shock`).

For each slot the runner checks:

- the file SHA-256 against the passing T2 index;
- T2's strict loader (it regenerates and compares the projection);
- the payload: `qwen_cuda`, no mock, the pinned revision and BF16, plus its config SHA and backend against the index;
- stage, regime, seed and training task;
- the content mask for ablation;
- the selected update for `best`, and 0 updates for `initial`;
- that the three main settings of each seed share one initialization.

An index that is incomplete, failing, of the wrong stage or with a different setting/seed coverage is refused.

## Commands

All commands run from `scripts/`, with `R1_MODEL_DIR` set to the pinned Qwen3 folder.

```bash
# 1. Plan (validation now; final after the Task P/U freezes, from committed sources)
python t3_v3_run.py plan --split validation --output ../results/v3_val/plan.json
python t3_v3_run.py plan --split final      --output ../artifacts/t3_v3/final_plan.json

# 2. Preflight (no GPU): inputs, prior/oracle, slot mapping. Without indexes the slots are "pending".
python t3_v3_run.py preflight --plan PLAN --index main=MAIN.json --index ablation=ABL.json --index control=CTL.json

# 3. Run (CUDA BF16; resumable; --shard i/n; infrastructure errors retried and logged, never dropped)
python t3_v3_run.py run --plan PLAN --index ... --output OUT [--allow-final]

# 4. Score, then strict coverage
python t3_v3_run.py score --plan PLAN --results OUT/results.jsonl --output OUT/scored.jsonl
python t3_v3_run.py check --plan PLAN --scored OUT/scored.jsonl --run-configs OUT --output OUT/check.json

# 5. Statistics (unchanged analysis spec)
python t3_v3_analysis.py --scored OUT/scored.jsonl --run-configs OUT --output OUT/analysis.json

# 6. Tables, figures and failure-example templates (scope must match the rows)
python t3_v3_report.py --scope validation|final --summary OUT/analysis.json --scored OUT/scored.jsonl \
    --labels <labels.jsonl.gz of each task> --output OUT/report
```

`t3_v3_report.py` writes:

- `tables.md`, one table per task;
- `em_by_schedule_<task>.png`, with baselines and policies in separate panels and per-seed dots;
- `contrasts.png`, with the Holm family, the secondary contrasts and the Task U ±5 pp band;
- `failure_examples.{jsonl,md}`;
- `report.json`, with input and output hashes.

It adds no test and selects nothing: every contrast, baseline and schedule comes from the analysis spec, and it refuses a summary computed under another spec.

**Failure examples:** every (declared contrast, case, schedule) is classified and counted. A policy is correct on a cell when at least half of its seeds are. The examples are a deterministic hash sample per contrast, category and stratum (or article for SQuAD), each with an empty `error_type` / `notes` template.

**Scope:**

- `--scope validation` stamps every output as a pipeline check.
- `--scope final` refuses validation rows and pilot stand-ins.
- A validation report refuses final rows.

The script sits outside the final plan's source closure, so changing it never invalidates the plan.

- `--checkpoint-root DIR` remaps index paths written on another machine to `DIR/<run_id>/<file>.pt`.
  The hashes are still checked.
- `--pilot-index` (validation plans only) lets the audited v3.1 pilots stand in for every slot so the full chain can be smoke-tested now. Those rows carry `pilot_substitute: true`, and the final plan, run and check refuse them.

`check` fails unless every planned job has exactly one scored row. Each failure type is counted:

| Failure | Meaning |
|---|---|
| `missing` | a planned job has no scored row |
| `duplicate` | a job has more than one scored row |
| `outside_plan` | a row matches no planned job |
| `unscored` | a row failed or has no score |
| `wrong_checkpoint` | the row's checkpoint ID or SHA differs from its slot in the run config |
| `run_not_bf16` | the run config is not BF16 |
| `pilot_in_final` | a pilot stand-in row is in a final plan |
| `labels_outside_oracle` | a method other than the oracle read labels |
| `policy_cells_missing_seeds` | a (task, case, role:stage:regime, schedule) cell lacks any of its three seeds |

`score` fails on any unlabeled row.

## Final plan binding

Every entry point (`preflight`, `run`, `score`, `check`) first refuses a stale plan: if the T2 decision, the analysis spec, a task's decisions file or position prior changed after the plan was written (canonical JSON content, so line endings do not matter), it stops before reading inputs, labels or the model.

Every plan carries a `plan_id`: a hash of the jobs together with everything that changes what a row means. That covers the input/label hashes, decisions, priors, analysis spec, slots, expected model assets and source closure, so two plans with the same job list but, for example, a different prior get different identities. Run configurations and rows record the `plan_id`. Resume refuses an output folder holding rows of another identity, `score` refuses such rows (`stale_plan_rows`), and `check` neither counts them nor accepts a run configuration of another identity.

The expected model assets are the `verified_model_assets` of the audited T2 training backends, whose weights equal `configs/t1_native_v2/model_assets.json`. Before the tokenizer or model is loaded, `preflight` and `run` hash `R1_MODEL_DIR` the same way (`t1_native.assets`) and refuse any difference, including a snapshot with identical weights but different config or tokenizer files. Every checkpoint's training backend must record the same assets, and `check` fails rows whose run configuration records other assets (`wrong_model_assets`).

A final plan refuses to be written unless:

- the Task P and Task U freezes exist, and the M2 QA final manifests match;
- the sources are committed.

It records:

- the input and label hashes, and the case-ID hash, for every task;
- the hashes of the T2 decision and analysis spec;
- the typed slots;
- the job matrix hash;
- the source closure.

It also states how the pending Task U decision was resolved: option (a), `rl:control:fixed` vs `sink_recent`, ±5 pp.

Running a final plan needs `--allow-final` and the same committed sources.
