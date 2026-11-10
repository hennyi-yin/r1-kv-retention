# R1 Task Packages and Milestones

**Course deadline: December 16, 2026. Internal freeze: December 10, 2026.** December 11–15 is reserved for final checks and submission fixes. The three task packages are open for team members to claim.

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

- [ ] **T1.1 · Define the shared episode interface.** Accept a task case, a capacity schedule, and a policy or heuristic through the same entry point. Agree with T2 and T3 on the policy observation, episode result, and resource log fields. The policy cannot see future questions or gold answers.
- [ ] **T1.2 · Implement configurable capacity schedules.** Replace the pilot's hard-coded schedule with reusable configurations for fixed capacity, drop-and-recovery, and paired early/late drops. Check that paired runs use the same chunk boundaries, minimum and maximum capacity, and token-weighted cumulative budget. Publish the schedule IDs and configurations before final testing.
- [ ] **T1.3 · Verify eviction correctness.** Apply a capacity drop before the next chunk and enforce the resident-cache cap after appending. Verify logical token positions and causal masking, and confirm that evicted entries stay absent after a recovery. Document the allowed append and compaction workspace separately from the resident cap.
- [ ] **T1.4 · Build the shared experiment launcher.** Take the job matrix from T2 and T3, launch jobs in isolated output directories, and record the model revision, code version, configuration, task split, schedule ID, seed, and run status. Keep a run manifest that identifies missing or failed jobs so they can be rerun without overwriting completed outputs.
- [ ] **T1.5 · Coordinate shared GPU runs and integration.** Run the small end-to-end matrix first, estimate the full queue from measured runtime, and coordinate the main training, baseline, and evaluation jobs. Check that the final set of outputs joins cleanly by case, schedule, policy, and seed before analysis.
- [ ] **T1.6 · Measure and report system costs.** Record resident KV bytes, peak GPU allocation, and timing for policy scoring, compaction, and total execution. Use a consistent warm-up and timing protocol for matched runs. Produce the resource table or plot and explain what temporary workspace is included in each memory figure.
- [ ] **T1.7 · Reproduce a small reference run.** Document the setup and commands, rerun a small case from the committed configuration, and verify the expected output files and measurements.

**Done when:** the same environment runs a heuristic and a learned policy under both paired schedules; correctness checks pass; the run manifest and system-cost output are ready for the report.

### T2 · RL training and ablation

- [ ] **T2.1 · Define the policy and training interface.** Specify available features, valid eviction actions, reward, and checkpoint format. Adapt the pilot REINFORCE policy to the shared environment.
- [ ] **T2.2 · Configure the three training settings.** Define fixed, per-episode randomized, and within-episode shock schedules. Match case counts and update budgets, and record the realized capacities. Use separate, recorded seeds for policy training and task sampling.
- [ ] **T2.3 · Validate learning on a short run.** Check finite gradients, controller parameter updates, frozen LLM weights, and checkpoint loading. Inspect reward frequency and action distributions so that a failed training setup is distinguishable from a valid negative result.
- [ ] **T2.4 · Define and verify the main training matrix.** Give T1 the nine job configurations, track completed checkpoints against that matrix, and summarize learning curves and variation across three policy seeds. Select settings on validation data before opening the final test split.
- [ ] **T2.5 · Analyze one focused ablation if the schedule permits.** Compare the same controller with and without capacity-change or history features under the same training budget. Report the result and any learning limitations.

**Done when:** T1 can run the declared training configurations and T3 can load every final policy without changing the environment or scorer.

### T3 · Tasks, baselines, and evaluation

- [ ] **T3.1 · Build reproducible task splits.** Expand synthetic cases across query positions and add one natural-text retrieval or QA task. Record stable case IDs, splits, and answer labels. Keep the earlier pilot cases outside the final test set.
- [ ] **T3.2 · Validate the scorer and natural-text task.** Define normalization and scoring before final testing. Check sample predictions and run the full-cache reference on validation cases to confirm answerability.
- [ ] **T3.3 · Define the baseline configurations.** Wire or verify sink-plus-recent, K-norm, and random eviction under the shared policy interface. Give T1 the baseline and evaluation job matrix. Use full cache as a quality reference outside the constrained ranking.
- [ ] **T3.4 · Aggregate and compare outputs.** Join policies and baselines on the same case and schedule. Check case counts and missing runs, then build the main accuracy table and matched-budget early/late timing plot.
- [ ] **T3.5 · Quantify uncertainty and inspect failures.** Report paired uncertainty over test cases separately from variation across training seeds. Analyze which tasks or schedules cause failures and write the limits of the comparison.

**Done when:** the final accuracy table and timing-comparison plot can be regenerated from saved outputs with the documented data split and scorer.

**Handoff:** T3 supplies task cases and scoring; T2 supplies the policy, checkpoints, and training job definitions; T1 integrates and executes the run matrix and returns auditable outputs. T3 owns task-quality statistics, T2 owns learning diagnostics, and T1 owns resource profiling. Scope decisions and final review remain shared.

## Milestones

| Milestone | Team deadline | Package deliverables | Completion criteria |
|---|---|---|---|
| **M1 · Agree on the protocol and interfaces** | **Nov 13** | T1 defines shared episode, schedule, and log interfaces. T2 specifies training settings, seeds, and diagnostics. T3 proposes tasks, splits, and baselines. | A short protocol specifies the research question, primary metrics, resource constraints, data splits, and tuning rules. Pilot cases are excluded from the final test set. |
| **M2 · Run an end-to-end pilot** | **Nov 20** | T1 implements schedules, correctness checks, and a small launcher. T2 validates one short training job per setting. T3 validates baselines, scoring, and a small natural-text evaluation. | One shared run produces auditable outputs for a comparison table. Eviction timing, capacity, positions, and irreversible deletion checks pass. Full cache confirms task answerability. Freeze sample sizes, configurations, and test splits based on pilot runtime. |
| **M3 · Complete the main experiments** | **Dec 2** | T1 coordinates the GPU matrix and delivers a run manifest and resource measurements. T2 verifies the nine training outputs. T3 validates matched comparisons and builds the main accuracy table. | Nine main training runs are complete. Evaluation covers unseen schedules, paired early/late drops, and at least one natural-text task. Record accuracy, resident KV bytes, peak GPU memory, and controller overhead on matched inputs and schedules. |
| **M4 · Finish the report draft** | **Dec 7** | T1 documents reproduction commands and delivers the system-cost table or plot. T2 summarizes training and seed analysis, including the planned ablation if it fits the budget. T3 produces paired uncertainty estimates and failure examples. | The main table can be regenerated from saved outputs. The draft distinguishes variation across test cases from variation across training seeds and documents model, data, and code versions. |
| **M5 · Freeze the report and code** | **Dec 10** | Cross-review the code, methods, results, figures, and contribution statements. | The report meets the course format, key numbers are traceable, and reproduction commands work. No new experiments are scheduled after the freeze. |

## Weekly plan

| Week | Target by the weekly check-in | Buffer |
|---|---|---|
| **Nov 10–15** | Agree on the protocol and interfaces by Nov 13. Record open decisions about data, budgets, and baselines. | **Nov 14–15:** No new deliverables; resolve handoff questions if needed. |
| **Nov 16–22** | Complete one end-to-end pilot per training setting by Nov 20. Check natural-text answerability and estimate runtime for the full run. | **Nov 21–22:** Reserve for integration fixes or a pilot rerun. |
| **Nov 23–29** | Start the main training queue and run shared baselines. Draft methods and set up results tables while jobs run. | **Nov 26–29:** No additional deliverables; queued runs can continue and the window can absorb delays. |
| **Nov 30–Dec 6** | Finish the main runs and evaluations by Dec 2. Record the first complete comparison and any missing results. | **Dec 3–6:** Reserve for failed jobs and reproduction checks. Do not add new experiment conditions. |
| **Dec 7–13** | Finish the draft on Dec 7, review it, and freeze the report and code on Dec 10. | **Dec 11–13:** No planned research tasks; reserve for critical fixes. |
| **Dec 14–16** | Verify the submission package and submit by **Dec 16**. | **Dec 14–15:** Reserved for packaging, format, or submission issues. |

Record actual progress in [Weekly Summaries](WEEKLY_SUMMARIES.md) at each weekly check-in. If a milestone slips, carry forward the blocked item and drop optional experiments before using the final submission buffer.

## Experiment scope

- **Training:** Use the same number of examples and policy updates in all three settings, with at least three independent policy training seeds per setting. Match average capacity during training where feasible and record the realized budget distributions.
- **Evaluation:** Compare RL, sink-plus-recent, K-norm, and random eviction on the same cases, chunk boundaries, and capacity schedules. Use the unconstrained full-cache reference to check answerability and quantify quality loss.
- **Timing comparison:** Keep context length, minimum and maximum capacity, and time spent at low capacity fixed while moving the drop earlier or later. Verify the cumulative budget weighted by processed tokens. Report fixed budgets and other unseen schedules separately.
- **Tasks:** Use synthetic retrieval for the controlled comparison and at least one natural-text retrieval or QA task for a generalization check. Vary the queried position in the synthetic task. If the full-cache model struggles on the natural-text pilot, adjust the task, context, or scoring on validation data before freezing the test split.
- **Scope cuts:** If M2 reveals a compute bottleneck or weak task signal, cut extra schedules, context lengths, or optional ablations first. Preserve the three training settings, three seeds, matched timing comparison, and one small natural-text evaluation. Do not reselect configurations after viewing final test results.
- **GPU and reproducibility:** Develop the environment and evaluation in parallel. Queue pilot and baseline runs before bulk training, then evaluate the frozen policies. Use a separate output directory for each run and keep scripts, configurations, summary results, and reproduction instructions in the repository.

The minimum project deliverable is **one training-setting-by-test-schedule table, one matched-budget timing plot, one natural-text evaluation, and reproducible code and report materials.**
