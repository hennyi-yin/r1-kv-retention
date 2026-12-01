# R1 Weekly Summaries

Use this log at each **Tuesday check-in** to record what was completed, what the evidence shows, and what changes next week. The planned targets and buffer windows are in [Task Packages and Milestones](MILESTONES.md).

## Nov 10 · Kickoff snapshot

- **Completed:** The repository and prototype are in place. Earlier checks verified physical KV-cache compaction and a short RL training run. Three task packages are available for the team to claim.
- **Evidence:** The [README](../README.md#initial-pilot) records the feasibility pilot. Its 12 cases are exploratory; the final comparison will use a fresh test split.
- **Open decisions:** Agree on task ownership, capacity and logging interfaces, the natural-text task, and the data split.
- **Next checkpoint:** Confirm the protocol and interfaces on Tuesday, Nov 17. The Nov 15–16 buffer is available for handoff questions.

## Template for the next weekly check-in

```markdown
## [Tuesday date] · [Milestone]

- Completed: [T1/T2/T3 updates and links to commits, PRs, or run records]
- Results and limitations: [What the evidence supports; what is still unknown]
- Blockers or decisions: [What is blocked, and what the team decided]
- Next week: [Deliverables and target dates]
- Schedule: [On track / at risk; any buffer used or optional work dropped]
```

## Tuesday, December 1, 2026 · T2 compatibility update

- **Completed:** Adopted the T3 branch protocol in versioned prefix-v2 code; strict scoring, non-thinking Code cue, prefix freeze, shared capacity/protection rules, checkpoint index and atomic update recovery. Three real Qwen/MPS/FP16 short runs passed; selected-prompt format failures were zero. See [acceptance report](T2_T3_MILESTONE_20261201.md).
- **Learning result:** Each selected-prompt run used 16 episodes and two updates. ID validation remained 7/12 executions on six matched cases. This validates the pipeline, not RL superiority.
- **Integration:** Local candidate branch `codex/t2-t3-prefix-v2` starts from T3 commit `9a0e721`; independent source checks, regression tests and a real T3-schema external-case run passed.
- **Outstanding:** Nine main checkpoints remain 0/9; optional ablation deferred. Target-environment resource budget, natural-task/closed-book/final evaluator and full profiling must be integrated before project-wide M2/M3 completion. Final data remain closed.
