# R1 Task Packages and Milestones

**Course deadline: December 16, 2026. Internal freeze: December 10, 2026.** December 11–15 is reserved for final checks and submission fixes. The three task packages are open for team members to claim.

## Research objective

Study how KV retention policies trained with a fixed budget, a budget randomized between episodes, or a budget that drops within an episode perform on unseen capacity schedules. To isolate the effect of timing, compare early and late drops with the same minimum capacity and the same cumulative budget over the context.

The current prototype verifies physical KV-cache compaction and a short RL training run. The 12-case pilot is exploratory; the final study will use a fresh test split. Success means delivering a fair, reproducible comparison. Whether RL outperforms the baselines is an experimental question.

## Task packages

| Package | Main work | Deliverables | Report section |
|---|---|---|---|
| **T1 · KV environment and system measurements** | Extend the cache prototype with configurable capacity schedules, consistent eviction timing, and resource logging. | Shared training/evaluation interface; paired early/late schedules; checks for cache capacity, original token positions, and irreversible eviction; scripts for peak GPU memory and eviction overhead. | System design, constraints, and cost measurements |
| **T2 · RL training and ablation** | Set up fixed, per-episode randomized, and within-episode shock training. Match the number of training examples and updates; diagnose sparse rewards and policy behavior. | Multi-seed runner; configurations and checkpoints for nine main runs; learning curves; one ablation of a capacity-change or history feature. | RL method, training protocol, and ablation |
| **T3 · Tasks, baselines, and evaluation** | Build synthetic and natural-text evaluations. Run heuristic baselines under identical capacity schedules and score all methods consistently. | Reproducible data splits and scorer; baseline configurations; main results table; shock-timing plot; failure analysis and paired uncertainty estimates. | Data, evaluation protocol, and results |

Once the interfaces are agreed, the packages can proceed in parallel. T2 validates the environment with a short training run. T3 runs saved policies and baselines through the same evaluation entry point. T1 reviews the capacity and memory measurements used in the final comparison. The team shares responsibility for the protocol, GPU queue, interpretation, and final review.

## Milestones

| Milestone | Team deadline | Package deliverables | Completion criteria |
|---|---|---|---|
| **M1 · Agree on the protocol and interfaces** | **Nov 13** | T1 defines schedule and log interfaces. T2 specifies the three training settings, seeds, and diagnostics. T3 proposes tasks, splits, and baselines. | A short protocol specifies the research question, primary metrics, resource constraints, data splits, and tuning rules. Pilot cases are excluded from the final test set. |
| **M2 · Run an end-to-end pilot** | **Nov 20** | T1 adds fixed, drop-and-recovery, and matched early/late schedules. T2 runs one short training job per setting. T3 runs baselines and a small natural-text evaluation. | One entry point produces a comparison table. Eviction on a capacity drop occurs before the next chunk; capacity, positions, and irreversible deletion checks pass. The full-cache reference confirms that the tasks are answerable. Freeze sample sizes, configurations, and test splits based on pilot runtime. |
| **M3 · Complete the main experiments** | **Dec 2** | T1 supplies resource measurements and logs. T2 delivers policies from three training settings and three seeds each. T3 evaluates policies and baselines and builds the main table. | Nine main training runs are complete. Evaluation covers unseen schedules, paired early/late drops, and at least one natural-text task. Record accuracy, resident KV bytes, peak GPU memory, and controller overhead on matched inputs and schedules. |
| **M4 · Finish the report draft** | **Dec 7** | T1 documents reproduction commands. T2 summarizes the training and seed analysis, including the planned ablation if it fits the budget. T3 produces paired uncertainty estimates and failure examples. | The main table can be regenerated from saved outputs. The draft distinguishes variation across test cases from variation across training seeds and documents model, data, and code versions. |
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
