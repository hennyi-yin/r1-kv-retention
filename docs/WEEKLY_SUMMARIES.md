# R1 Weekly Summaries

Use this log at each **Tuesday check-in** to record what was completed, what the evidence shows, and what changes next week. The planned targets and buffer windows are in [Task Packages and Milestones](MILESTONES.md).

## Nov 10 · Kickoff snapshot

- **Completed:** The repository and prototype are in place. Earlier checks verified physical KV-cache compaction and a short RL training run. Three task packages are available for the team to claim.
- **Evidence:** The [README](../README.md#initial-pilot) records the feasibility pilot. Its 12 cases are exploratory; the final comparison will use a fresh test split.
- **Open decisions:** Agree on task ownership, capacity and logging interfaces, the natural-text task, and the data split.
- **Next checkpoint:** Confirm the protocol and interfaces on Tuesday, Nov 17. The Nov 15–16 buffer is available for handoff questions.

## Dec 1 · T3 M2: validated tasks, baselines, and frozen final split

- **Completed:** T3.1–T3.3 ([report](T3_M2_REPORT.md)).
  - Splits: synthetic retrieval with 24 validation and 96 final cases, and SQuAD v1.1 QA split by article with 48 validation and 96 final questions, each from 24 articles. A 256-case training pool is also built.
  - Scorers and prompts are selected on validation under a pre-registered rule.
  - Four heuristics ran on all five schedules for every validation case.
  - The final split, decisions and a T1 job matrix of 11,808 jobs are frozen.
- **Evidence:**
  - Full cache reaches 100% EM on synthetic and 77.1% on QA (closed book 18.8%), clearing both answerability gates.
  - Audits pass: 240/240 reference rows and 1,440/1,440 matrix rows, with 0 invariant failures.
  - Seed replay reproduces 48/48 episodes.
  - Cross-runtime checks show identical retained positions and outputs against the T2 bridge (96/96).
  - Against the T1 shared runtime, eviction and occupancy are identical in 160/160 pairs, including all nine main checkpoints. Five predictions differ only because T1 feeds the question in 32-token pieces. The frozen protocol feeds the whole question in one pass.
  - Two rebuilds of the final split are byte-identical, with zero overlap against validation, train or the pilot.
- **Results and limitations:**
  - On validation, a late drop costs 12.5–29.2 pp of synthetic EM relative to an early drop at the same nominal budget, for every heuristic. The QA contrasts point the same way but are less precise.
  - Early and late drops have the same token-weighted occupancy, but irreversible deletion leaves 512 vs 384 resident prefix tokens at the query.
  - Last-layer key-RMS scores barely vary between blocks (median relative range 3–12%). Neither K-norm direction is distinguishable, so the declared direction stands.
- **Blockers or decisions:**
  - Two conventions are fixed for the final runs: the T3 random case seed (the algorithms are identical; only the seed derivation differs), and feeding the whole question in one forward pass.
  - T1's launcher output cannot be scored or audited by T3: its fields, context-hash format, seed and query feeding differ. The final matrix therefore runs through `t3_run.py run-matrix`. This command verifies inputs, checkpoints and seeds, and resumes after an interruption. A 246-job validation smoke run with all nine checkpoints passed the matrix-exact audit.
  - Team decision needed: T2 exists as two implementations, the delivered BF16 `r1-t2-policy-v1` checkpoints and the prefix-v2 branch with 0/9 main runs. T3 is ready for the former. The latter would need loader support and an interop check.
  - M2 was due Nov 24, so this delivery is a week late.
- **Next week:** T1 runs the frozen final matrix, with baselines first (about 3.5 GPU-hours on the reference laptop). T3 then scores, audits and builds the main table, the timing plot and paired uncertainty (T3.4–T3.5) for the Dec 8 freeze.
- **Schedule:** At risk by one week. The final matrix fits in the remaining time without cuts.

## Dec 2 · Native T1 integration supplement

- **Replacement:** The active T1 delivery now uses the team's prefix-v2 T2 implementation and latest T3 data/runtime. The earlier withdrawn-T2-based T1 results are superseded; none of those checkpoints, rows or completion counts is reused. Historical team artifacts remain historical. See the [native report](T1_NATIVE_REPORT.md).
- **Completed:** Three fresh CUDA FP16 integration pilots (48 training trajectories, 72 ID-validation executions); 441 profiling episodes; 16 reference episodes; 12 T1/direct-T3 pairs and 18 native-T2/T3 pairs. All paired prefix selections match, and all paired predictions match on these checked cases. All eight measured references reproduce. Completed-queue resume preserves all 477 files. T3's explicit validation-matrix audit passes 189/189 rows.
- **Verification:** 91 selected CPU tests pass, with no skips. Two inherited tests that generate final cases are deliberately deselected. Tokenizer replay and validation QA construction use the local tokenizer and SHA-verified official SQuAD dev source. No final cases are materialized or scored. Published evidence verifies 89 inventory hashes and safely loads three native pilot checkpoints.
- **Remaining:** Native main training is still 0/9. Integration pilots cannot fill those slots. T1's measured 11,808-job final evaluation forecast is about 4.09 episode-hours on the current GPU/FP16 workload, excluding orchestration/retry/loading; it is a provisional pilot-based estimate. The candidate training budget remains a separate freeze decision.
- **Schedule:** Tuesday milestones remain unchanged. Incorporate the native system section by Dec 8; formal final evaluation still waits for nine audited native policies. T1.5 remains open for that execution, and full-project M3 is not marked complete.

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
