# R1 Task Packages and Milestones

**T1 closeout peer review, Dec 15:** fresh authenticated raw-package review reproduces all 41,664 scores and accepted checkpoint pins with zero disagreements. Training recovery lineage and execution receipts reviewed. See [T1 review](T1_CLOSEOUT_REVIEW_20261215.md) and [submission requirements and remaining items](SUBMISSION_READINESS_20261215.md).

**T2 closeout, Dec 15:** the independent homogeneous L4 replication completed **32/32 training runs**,
**1,536 committed updates** and **41,664/41,664 final jobs**. Raw re-scoring, coverage and independent
integer paired-seed/Holm re-analysis pass. The three supplementary superiority comparisons remain
not established. The pre-final cohort amendment uses **32 exact L4 retrain pins**, separately from
the historical 12-reused/20-new plan. See [methods/claim boundaries](T2_METHOD_AND_CLOSEOUT_20261215.md)
and [training, ablation and final evidence](T2_L4_REPLICATION_RESULTS_20261215.md).
T2's closeout is ready for T1/T3 peer review; shared paper/M4/M5 completion is not claimed.
The dated pending-run statements below describe their historical versions.

**Current T1 delivery, Dec 9:** T1.1–T1.7 now have current v3.1 evidence. The 15 formal runs (23,040 rollouts), all 20,544 final predictions/scored rows, 18 real checkpoint slots and the 1,070-cell trained-cost study are complete and audited. Fresh scoring reproduces the original bytes; fresh reference inference and immutable cost-queue resume pass. See [T1 completion](T1_FINAL_DELIVERY.md) and [reproduction/handoff](T1_REPRODUCTION.md). Timing results are instrumented validation observations without guaranteed external GPU exclusivity. This marks T1 execution/systems delivery complete, not T2/T3 scientific analysis, the shared paper or submission. Older dated snapshots below are retained as history.

**T1 execution update, Dec 6:** Both canonical BF16 v3.1 pilots have now completed (384 training rollouts and 12 updates each), passed run audits, and passed all existing acceptance checks in the independent 360-row/24-case diagnosis. Selected ID validation EM is 68.75% fixed and 66.67% shock, versus the strongest ID baseline random at 54.17%. See [actual pilot results and artifacts](T1_V31_PILOT_RESULTS.md). This clears the missing-pilot execution blocker. It does not complete T1.5: the 9 main, 3 ablation and 3 control jobs remain unstarted, and final evaluation stays closed.

**T1 update, Dec 4 (v3.1 BF16):** The fresh target-precision GPU gate passes. Current-version engineering profiles, native-runtime checks, reproduction evidence and the 2-pilot/15-job handoff are documented in [T1 v3.1 handoff](T1_V31_HANDOFF.md) and [systems results](T1_V31_RESULTS.md). The controller in these measurements is explicitly untrained. T1.5 and the final trained-controller cost table remain open until T2 delivers accepted v3.1 checkpoints; no formal training job is completed by this T1 update. The v2 results below remain historical evidence for their stated version only.

**Course deadline: Wednesday, December 16, 2026.** Internal milestones and weekly summaries are due on Tuesdays. Freeze the report and code on **Tuesday, December 8**; December 9–15 is reserved for final checks and submission fixes. The three task packages are open for team members to claim.

## Research objective

Study how KV retention policies trained with a fixed budget, a budget randomized between episodes, or a budget that drops within an episode perform on unseen capacity schedules. To isolate the effect of timing, compare early and late drops with the same minimum capacity and the same cumulative budget over the context.

The current prototype verifies physical KV-cache compaction and a short RL training run. The 12-case pilot is exploratory; the final study will use a fresh test split. Success means delivering a fair, reproducible comparison. Whether RL outperforms the baselines is an experimental question.

## Task packages

| Package | Owns | Report section |
|---|---|---|
| **T1 · KV runtime, experiment execution, and profiling** | Shared environment, capacity schedules, correctness checks, GPU run coordination, and system measurements | System design, constraints, and cost measurements |
| **T2 · RL training and ablation** | Policy code, training configurations, checkpoint validation, and learning analysis | RL method, training protocol, and ablation |
| **T3 · Tasks, baselines, and evaluation** | Data, scoring, baseline definitions, and the task-quality analysis | Data, evaluation protocol, and results |

### T1 · KV runtime, experiment execution, and profiling

**Native replacement, Dec 2:** [report](T1_NATIVE_REPORT.md), [protocol](T1_NATIVE_PROTOCOL.md), [fresh evidence](../artifacts/t1_native_v2/). This supersedes the earlier T1 experiment based on withdrawn PR #1. T1.1–T1.4 and T1.6–T1.7 are verified on canonical native T2/T3: 441 profile episodes, 16 reference episodes, three integration pilots, a 189-row T3 matrix audit, and 91 passing selected tests. T1.5's pilot integration and queue estimates are delivered; execution of the official nine-policy final matrix remains pending T2's genuinely completed native main checkpoints (currently 0/9). No pilot or old checkpoint is counted toward that matrix. Overall M3 is not certified complete.

- [x] **T1.1 · Define the shared episode interface.** Accept a task case, a capacity schedule, and a policy or heuristic through the same entry point. Agree with T2 and T3 on the policy observation, episode result, and resource log fields. The policy cannot see future questions or gold answers.
- [x] **T1.2 · Implement configurable capacity schedules.** Replace the pilot's hard-coded schedule with reusable configurations for fixed capacity, drop-and-recovery, and paired early/late drops. Check that paired runs use the same chunk boundaries, minimum and maximum capacity, and token-weighted cumulative budget. Publish the schedule IDs and configurations before final testing.
- [x] **T1.3 · Verify eviction correctness.** Apply a capacity drop before the next chunk and enforce the resident-cache cap after appending. Verify logical token positions and causal masking, and confirm that evicted entries stay absent after a recovery. Document the allowed append and compaction workspace separately from the resident cap.
- [x] **T1.4 · Build the shared experiment launcher.** Take the job matrix from T2 and T3, launch jobs in isolated output directories, and record the model revision, code version, configuration, task split, schedule ID, seed, and run status. Keep a run manifest that identifies missing or failed jobs so they can be rerun without overwriting completed outputs.
- [x] **T1.5 · Coordinate shared GPU runs and integration.** Run the small end-to-end matrix first, estimate the full queue from measured runtime, and coordinate the main training, baseline, and evaluation jobs. Check that the final set of outputs joins cleanly by case, schedule, policy, and seed before analysis. Current evidence: 15/15 audited v3.1 runs and 20,544/20,544 final rows with complete checkpoint/seed coverage; see [delivery](T1_FINAL_DELIVERY.md).
- [x] **T1.6 · Measure and report system costs.** Record resident KV bytes, peak GPU allocation, and timing for policy scoring, compaction, and total execution. Use a consistent warm-up and timing protocol for matched runs. Produce the resource table or plot and explain what temporary workspace is included in each memory figure.
- [x] **T1.7 · Reproduce a small reference run.** Document the setup and commands, rerun a small case from the committed configuration, and verify the expected output files and measurements.

**Done when:** the same environment runs a heuristic and a learned policy under both paired schedules; correctness checks pass; the run manifest and system-cost output are ready for the report.

### T2 · RL training and ablation

**Dec 10 supplementary design:** [decision and evidence](T2_SUPP_DESIGN_20261210.md) fix three new
paired comparisons, 8 seeds (12 reused checkpoints + 20 new training jobs), and 192 new final cases.
A real BF16/MPS representation probe is complete; its positive decodability result is distinct from
policy EM. Power sensitivity explicitly does not guarantee detection of a 5 pp gain. New training,
target-machine acceptance and supplementary final remain pending; original T2.4/T2.5 completion is unchanged.

**Dec 9 v3.1 acceptance:** [independent B5 review](T2_B5_REVIEW_20261209.md) verifies all 9 main,
3 projection-feature ablations and 3 Task U controls, all 45 checkpoints and 18 evaluation slots.
[T2 training analysis](T2_FINAL_TRAINING_ANALYSIS.md) supplies all learning/ID-validation curves,
seed-level results and the predeclared content-feature ablation. T2.4/T2.5 are complete for this frozen
version; a nonsignificant ablation and negative Task U/QA results remain valid reported outcomes.
The shared paper/submission and dependency PR merges are separate completion gates.

**Historical Dec 3 trainer audit:** [report](T2_TRAINER_REVIEW_20261203.md) integrates T3-taskP `bcdc9b5`
and adds group-wise backward, T1-style locking/hashed commits, strict data and numerical provenance,
and prediction-derived paired validation gates. Reward/hyperparameters remain the predeclared equal-weight v1.
See [updated criteria](T2_V3_ACCEPTANCE.md). CPU engineering completion does not complete T2.4/T2.5;
real trainer-v3.1 pilot/main completion at that date was 0/2 and 0/9, superseded by the Dec 9 acceptance above.

**Dec 2 v3 delivery:** [implementation/CPU report](T2_V3_IMPLEMENTATION_20261202.md),
[predeclared acceptance and research criteria](T2_V3_ACCEPTANCE.md), [runbook](T2_V3_RUNBOOK.md).
Extends the author's canonical prefix-v2 with content features, a new policy, vectorized deletion,
and grouped leave-one-out proxy-reward training. 120 CPU tests pass; the candidate matrix is
9 Task P main + 3 content ablations + 3 Task U controls, with two short GPU pilots before freezing.
At that historical handoff, v3 GPU pilots were 0/2, main runs 0/9, content ablations 0/3. These were implementation deliverables,
not completion of T2.4/T2.5 or shared M3; prior v2 GPU gates/costs do not certify the new runtime.

T2 working materials: [experimental protocol](T2_EXPERIMENT_DESIGN.md),
[M1/M2 execution plan](T2_M1_M2_PLAN.md), and [actual execution report](T2_EXECUTION_REPORT.md).
The December 1 [T2/T3 compatibility contract](T2_T3_COMPATIBILITY.md) adopts the T3
branch's strict scoring and prefix-only policy boundary; it is a new experiment
version, not a relabeling of historical checkpoints.
See the [December 1 T2 acceptance report](T2_T3_MILESTONE_20261201.md) for the selected
Code-cue pilot, local integration checks, and remaining 0/9 main-run status.
The [Colab M2 pilot analysis](T2_COLAB_M2_RESULTS_20261115.md) records three completed
CUDA training pilots and their matched validation results. These materials do not
mark the shared milestones complete; natural-task evaluation, system profiling,
sample-size freeze, and cross-package review remain required.

- [x] **T2.1 · Define the policy and training interface.** Specify available features, valid eviction actions, reward, and checkpoint format. Adapt the pilot REINFORCE policy to the shared environment. Prefix-v2 implements the T3 input/label boundary and strict reward; see [compatibility contract](T2_T3_COMPATIBILITY.md).
- [x] **T2.2 · Configure the three training settings.** Frozen v3.1 configs in `configs/t2/v3_bf16/` cover fixed, episode_random and shock, with three policy seeds, matched cases/update budgets and separately recorded actual occupancy. The 15-job training freeze and final analysis choices were locked on Dec 6; older FP16 candidates are historical.
- [x] **T2.3 · Validate learning on a short run.** Both real CUDA/BF16 v3.1 pilots and 24-case ID diagnostics passed the predeclared go/no-go, as independently replayed in the [Dec 6 freeze](T2_V31_FREEZE_20261206.md). Historical MPS/FP16 pilots are not counted as v3.1 evidence.
- [x] **T2.4 · Define and verify the main training matrix.** All 9 real main runs pass strict current-source journal/checkpoint audit, 48 updates each; learning curves, ID-selected checkpoints and all three seeds are reported in [T2 final training analysis](T2_FINAL_TRAINING_ANALYSIS.md). No final result selected a training setting or checkpoint.
- [x] **T2.5 · Analyze the frozen focused ablation.** All 3 shock projection-feature-masked runs completed under matched seeds/budget. This is the content-feature ablation frozen before final, not the older proposed capacity/history ablation. The declared full-minus-masked contrast is -2.95 pp, CI [-9.03,+3.30], Holm p=0.3246; no benefit or equivalence established. See [analysis and limitations](T2_FINAL_TRAINING_ANALYSIS.md).

**Done when:** T1 can run the declared training configurations and T3 can load every final policy without changing the environment or scorer.

### T3 · Tasks, baselines, and evaluation

**M2 delivery (Dec 1):** [T3 M2 report](T3_M2_REPORT.md) and [artifact](../artifacts/t3_m2/). Splits, scorer, prompts and baselines are validated. Every validation-matrix check and seed replay passes. Eviction is identical to the T2 bridge and the T1 shared runtime in every pair checked. The only output difference, T1's 32-token query chunking, is explained and fixed by convention. The final split and the T1 job matrix are frozen, with a verified, resumable runner (`t3_run.py run-matrix`) and an audit against the exact job list. T3.4–T3.5 analysis code is validated on the validation split, including RL grouped by training setting with seed variation reported separately (246-job smoke run, all nine checkpoints), and waits for the final runs.

- [x] **T3.1 · Build reproducible task splits.** Expand synthetic cases across query positions and add one natural-text retrieval or QA task. Record stable case IDs, splits, and answer labels. Keep the earlier pilot cases outside the final test set.
- [x] **T3.2 · Validate the scorer and natural-text task.** Define normalization and scoring before final testing. Check sample predictions and run the full-cache reference on validation cases to confirm answerability.
- [x] **T3.3 · Define the baseline configurations.** Wire or verify sink-plus-recent, K-norm, and random eviction under the shared policy interface. Give T1 the baseline and evaluation job matrix. Use full cache as a quality reference outside the constrained ranking.
- [ ] **T3.4 · Aggregate and compare outputs.** Join policies and baselines on the same case and schedule. Check case counts and missing runs, then build the main accuracy table and matched-budget early/late timing plot.
- [ ] **T3.5 · Quantify uncertainty and inspect failures.** Report paired uncertainty over test cases separately from variation across training seeds. Analyze which tasks or schedules cause failures and write the limits of the comparison.

**Done when:** the final accuracy table and timing-comparison plot can be regenerated from saved outputs with the documented data split and scorer.

**Handoff:** T3 supplies task cases and scoring; T2 supplies the policy, checkpoints, and training job definitions; T1 integrates and executes the run matrix and returns auditable outputs. T3 owns task-quality statistics, T2 owns learning diagnostics, and T1 owns resource profiling. Scope decisions and final review remain shared.

## Milestones

| Milestone | Team deadline | Package deliverables | Completion criteria |
|---|---|---|---|
| **M1 · Agree on the protocol and interfaces** | **Tue, Nov 17** | T1 defines shared episode, schedule, and log interfaces. T2 specifies training settings, seeds, and diagnostics. T3 proposes tasks, splits, and baselines. | A short protocol specifies the research question, primary metrics, resource constraints, data splits, and tuning rules. Pilot cases are excluded from the final test set. |
| **M2 · Run an end-to-end pilot** | **Tue, Nov 24** | T1 implements schedules, correctness checks, and a small launcher. T2 validates one short training job per setting. T3 validates baselines, scoring, and a small natural-text evaluation. | One shared run produces auditable outputs for a comparison table. Eviction timing, capacity, positions, and irreversible deletion checks pass. Full cache confirms task answerability. Freeze sample sizes, configurations, and test splits based on pilot runtime. |
| **M3 · Complete the main experiments** | **Tue, Dec 1** | T1 coordinates the GPU matrix and delivers a run manifest and resource measurements. T2 verifies the nine training outputs. T3 validates matched comparisons and builds the main accuracy table. | Nine main training runs are complete. Evaluation covers unseen schedules, paired early/late drops, and at least one natural-text task. Record accuracy, resident KV bytes, peak GPU memory, and controller overhead on matched inputs and schedules. |
| **M4 · Review and freeze the report and code** | **Tue, Dec 8** | T1 delivers the system-cost table and reproduction commands. T2 summarizes training, seed variation, and any completed ablation. T3 delivers paired uncertainty estimates and failure examples. The team reviews and freezes the report and code. | The main table can be regenerated from saved outputs. The report distinguishes variation across cases from variation across training seeds, documents model and data versions, and meets the course format. |
| **M5 · Verify the submission package** | **Tue, Dec 15** | Confirm that the frozen report, repository reference, and contribution statements are ready to submit. | All required files open, the repository link works, and the package is ready before the course deadline on Dec 16. No new experiments are due. |

## Weekly plan

| Week | Target by Tuesday's check-in | Buffer |
|---|---|---|
| **Nov 11–17** | Agree on the protocol and interfaces. Record decisions about data, budgets, and baselines. | **Nov 15–16:** No new deliverables; resolve handoff questions if needed. |
| **Nov 18–24** | Complete one end-to-end pilot per training setting. Check natural-text answerability and estimate runtime for the full run. Prepare the main run configurations while the pilots run. | **Nov 22–23:** Reserve for integration fixes or pilot reruns. |
| **Nov 25–Dec 1** | Run the main training and evaluation jobs. Draft methods while jobs run. Record the first complete comparison and flag missing results. | **Nov 29–30:** No new configurations; reserve GPU time for queued jobs and retries. |
| **Dec 2–8** | Finish analysis and cross-review the report. Freeze code and report on Dec 8. | **Dec 2–4:** Reserve GPU time for failed jobs and reproduction checks only; writing can proceed in parallel. |
| **Dec 9–15** | Verify the submission package by Dec 15. | **Dec 9–15:** Protected buffer for critical fixes and submission checks. No new research tasks. |

Record actual progress in [Weekly Summaries](WEEKLY_SUMMARIES.md) every Tuesday. If a milestone slips, carry forward the blocked item and drop optional experiments before using the final submission buffer. The formal submission is due on **Wednesday, Dec 16**.

## Experiment scope

- **Training:** Use the same number of examples and policy updates in all three settings, with at least three independent policy training seeds per setting. Match average capacity during training where feasible and record the realized budget distributions.
- **Evaluation:** Compare RL, sink-plus-recent, K-norm, and random eviction on the same cases, chunk boundaries, and capacity schedules. Use the unconstrained full-cache reference to check answerability and quantify quality loss.
- **Timing comparison:** Keep context length, minimum and maximum capacity, and time spent at low capacity fixed while moving the drop earlier or later. Verify the cumulative budget weighted by processed tokens. Report fixed budgets and other unseen schedules separately.
- **Tasks:** Use synthetic retrieval for the controlled comparison and at least one natural-text retrieval or QA task for a generalization check. Vary the queried position in the synthetic task. If the full-cache model struggles on the natural-text pilot, adjust the task, context, or scoring on validation data before freezing the test split.
- **Scope cuts:** If M2 reveals a compute bottleneck or weak task signal, cut extra schedules, context lengths, or optional ablations first. Preserve the three training settings, three seeds, matched timing comparison, and one small natural-text evaluation. Do not reselect configurations after viewing final test results.
- **GPU and reproducibility:** Develop the environment and evaluation in parallel. Queue pilot and baseline runs before bulk training, then evaluate the frozen policies. Use a separate output directory for each run and keep scripts, configurations, summary results, and reproduction instructions in the repository.

The minimum project deliverable is **one training-setting-by-test-schedule table, one matched-budget timing plot, one natural-text evaluation, and reproducible code and report materials.**
