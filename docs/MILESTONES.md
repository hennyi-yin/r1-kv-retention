# R1 Task Packages and Milestones

**Course deadline: December 16, 2026. Team freeze: December 14, 2026.** The three task packages are open for team members to claim. Agree on scope and interfaces before assigning owners.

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
| **M2 · Run an end-to-end pilot** | **Nov 23** | T1 adds fixed, drop-and-recovery, and matched early/late schedules. T2 runs one short training job per setting. T3 runs baselines and a small natural-text evaluation. | One entry point produces a comparison table. Eviction on a capacity drop occurs before the next chunk; capacity, positions, and irreversible deletion checks pass. The full-cache reference confirms that the tasks are answerable. Freeze sample sizes, configurations, and test splits based on pilot runtime. |
| **M3 · Complete the main experiments** | **Dec 4** | T1 supplies resource measurements and logs. T2 delivers policies from three training settings and three seeds each. T3 evaluates policies and baselines and builds the main table. | Nine main training runs are complete. Evaluation covers unseen schedules, paired early/late drops, and at least one natural-text task. Record accuracy, resident KV bytes, peak GPU memory, and controller overhead on matched inputs and schedules. |
| **M4 · Analyze results and draft the report** | **Dec 11** | T1 documents reproduction commands and reruns a small configuration. T2 completes the planned ablation and seed analysis. T3 produces paired uncertainty estimates and failure examples. | The main table can be regenerated from saved outputs. Report variation across test cases separately from variation across training seeds. Document the model, data, and code versions. |
| **M5 · Freeze and review the submission** | **Dec 14** | Cross-review the code, methods, results, figures, and contribution statements. | The report meets the course format, key numbers are traceable, and reproduction commands work. Keep the final two days for submission fixes. |

## Experiment scope

- **Training:** Use the same number of examples and policy updates in all three settings, with at least three independent policy training seeds per setting. Match average capacity during training where feasible and record the realized budget distributions.
- **Evaluation:** Compare RL, sink-plus-recent, K-norm, and random eviction on the same cases, chunk boundaries, and capacity schedules. Use the unconstrained full-cache reference to check answerability and quantify quality loss.
- **Timing comparison:** Keep context length, minimum and maximum capacity, and time spent at low capacity fixed while moving the drop earlier or later. Verify the cumulative budget weighted by processed tokens. Report fixed budgets and other unseen schedules separately.
- **Tasks:** Use synthetic retrieval for the controlled comparison and at least one natural-text retrieval or QA task for a generalization check. Vary the queried position in the synthetic task. If the full-cache model struggles on the natural-text pilot, adjust the task, context, or scoring on validation data before freezing the test split.
- **Scope cuts:** If M2 reveals a compute bottleneck or weak task signal, cut extra schedules, context lengths, or optional ablations first. Preserve the three training settings, three seeds, matched timing comparison, and one small natural-text evaluation. Do not reselect configurations after viewing final test results.
- **GPU and reproducibility:** Develop the environment and evaluation in parallel. Queue pilot and baseline runs before bulk training, then evaluate the frozen policies. Use a separate output directory for each run and keep scripts, configurations, summary results, and reproduction instructions in the repository.

The minimum project deliverable is **one training-setting-by-test-schedule table, one matched-budget timing plot, one natural-text evaluation, and reproducible code and report materials.**
