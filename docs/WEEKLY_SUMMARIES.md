# R1 Weekly Summaries

Use this log at each **Tuesday check-in** to record what was completed, what the evidence shows, and what changes next week. The planned targets and buffer windows are in [Task Packages and Milestones](MILESTONES.md).

## Nov 10 · Kickoff snapshot

- **Completed:** The repository and prototype are in place. Earlier checks verified physical KV-cache compaction and a short RL training run. Three task packages are available for the team to claim.
- **Evidence:** The [README](../README.md#initial-pilot) records the feasibility pilot. Its 12 cases are exploratory; the final comparison will use a fresh test split.
- **Open decisions:** Agree on task ownership, capacity and logging interfaces, the natural-text task, and the data split.
- **Next checkpoint:** Confirm the protocol and interfaces on Tuesday, Nov 17. The Nov 15–16 buffer is available for handoff questions.

## Dec 1 · T2 training and ablation delivery

- **Completed:** T2.1–T2.5 implemented and exercised. Nine main runs and three capacity-delta ablations completed 3,072 real-model trajectories. All 199 training integrity checks and six CPU contract tests passed. The handoff includes 12 safely loadable checkpoints, configurations, compressed raw records, learning curves, and a [completion report](T2_REPORT.md).
- **Results and limitations:** Validation covered 24 fresh cases and two held-out schedules, with 888 successful run records and no final-test exposure. The current comparison does not establish a shock-training gain. Shock-minus-fixed is -2.78 pp on both schedules, with paired intervals spanning zero. Formatting failures remain in the denominator. Runtime/data follow the versioned T2 bridge and the T3 M1 proposal; they are not a completed natural-text or final-test study.
- **Blockers or decisions:** T1/T3 need to verify the feature definitions, policy eligibility, prompt/scorer version, manifests, and prefix freeze before integrating the checkpoints into their final evaluation. T2's synthetic IDs follow the proposed seed ranges; join using version and context hash as well as ID.
- **Next week:** Complete the shared integration check and independent final evaluation, then incorporate the method and limitations into the Dec 8 report freeze. The full T3 five-schedule and natural-text evaluations are separate from this T2 delivery.
- **Schedule:** T2 delivery is complete. This entry does not certify completion of all T1/T3 work or the overall M3 milestone.
- **Final-fetch update:** A separate T2 prefix-v2 branch appeared after these runs began. Its candidate matrix is not the same experiment. A two-case inference interoperability smoke passed, but dataset, precision, seeds, rollout budgets and checkpoint-selection rules remain distinct. See the [comparison](T2_BRANCH_COMPARISON.md) before merging results or adopting a canonical configuration.

## Dec 1 · T1 runtime, integration, and profiling delivery

- **Completed:** T1.1–T1.7 delivered under the versioned BF16 systems protocol. The main profile completed 427 episodes, the separate native T3-format integration queue completed 36, and reference reproduction completed eight. All 471 records passed audit. Thirteen CPU tests, a real training-gradient check, an external repeated-drop plan, and completed-queue resume passed. See the [T1 report](T1_REPORT.md) and [protocol](T1_PROTOCOL.md).
- **Evidence:** All nine released BF16 main checkpoints run through the team's shared physical eviction implementation. Four measured reference cells reproduce predictions and retained/deleted positions. Resume preserves all 447 queue files. The portable artifact verifies 58 file hashes and reconstructs the original per-cell result hashes.
- **Results and limitations:** Early-drop prefix KV is 56 MiB versus 112 MiB for full cache, but the instrumented retention implementation is slower on this short workload. Early/late budgets are nominally matched; irreversible deletion leaves median final prefix occupancy of 512/384 positions. Initial BF16 numerical equivalence failed the argmax criterion; FP32 cache/mask equivalence and BF16 episode invariants pass separately, with the failure preserved.
- **Next checkpoint:** T3 supplies the frozen natural-text and independent final JSONL/specs for the same launcher. The native FP16 candidate matrix remains a separate study until its own completed checkpoints and precision-specific gate are available. Integrate the systems section into the Dec 8 report freeze.
- **Schedule:** T1 systems delivery is complete. Overall M3 is not certified complete: natural-text and final task-quality evaluation remain open. Tuesday checkpoints and the Dec 9–15 submission buffer are unchanged.

## Template for the next weekly check-in

```markdown
## [Tuesday date] · [Milestone]

- Completed: [T1/T2/T3 updates and links to commits, PRs, or run records]
- Results and limitations: [What the evidence supports; what is still unknown]
- Blockers or decisions: [What is blocked, and what the team decided]
- Next week: [Deliverables and target dates]
- Schedule: [On track / at risk; any buffer used or optional work dropped]
```
