# T2 branch · 2026-12-01

**Dec 3 update:** [current trainer review](T2_TRAINER_REVIEW_20261203.md) supersedes the development
training/recovery procedure below. T3 Task P strict validation and published data are now integrated.
The author’s objective and hyperparameters stay fixed; group-wise backward, durable update journals,
run/diagnostic audits and explicit CPU scope are verified. Real v3.1 pilots/main remain 0/2 and 0/9.

**Dec 2 update:** [v3 implementation and CPU acceptance](T2_V3_IMPLEMENTATION_20261202.md),
[experiment/claim criteria](T2_V3_ACCEPTANCE.md), [commands](T2_V3_RUNBOOK.md).
The canonical code described below is now an ancestor of main. The new work extends it with content-aware
grouped training; no withdrawn implementation replaces it. v3 GPU pilot/main completion is still 0/2 and 0/9.
The remainder of this page records the Dec 1 delivery and is historical.

This branch starts from `main` at `a44dc3d7a0353b7ce4ff0636f26a0df3251907b3` and imports the T3 protocol from `9a0e7217057c539b28e2a3965692fbbe8433c0cf`. The T3 protocol is included unchanged so that the interface agreement is reviewable without merging the T3 branch first.

## Implemented and verified

- T2.1: policy/action/reward/checkpoint interface compatible with T3's strict synthetic scoring and prefix-only eviction boundary.
- T2.2: three pilot configurations and nine candidate main configurations, separate RNGs, balanced nominal capacities, and explicit reused training pool.
- T2.3: real Qwen3-1.7B/MPS/FP16 short training under all three settings, selected Code-cue prompt, frozen model integrity, finite gradients, checkpoint reload, and validation/action diagnostics. There are no claims of RL superiority.
- Versioned inputs/labels, a T3 result exporter, resumable update commits, a checkpoint index/auditor, and a self-contained Colab notebook.

See the [acceptance report](T2_T3_MILESTONE_20261201.md) and [compatibility contract](T2_T3_COMPATIBILITY.md). Recorded validation: 62 tests passed in the original checkout; isolated integration regression and a real external-case handoff passed. The new notebook has not been executed on Colab.

## T2.4 and T2.5

**T2.4 is partly implemented, not experimentally complete.** The nine-job matrix, resumable launcher and checkpoint audit exist; completed main checkpoints remain **0/9**. Main execution needs a frozen, tested minimum T1 runtime plus T3 cases/scoring/selection contract and a measured resource budget. It does not require every optional T1/T3 feature to be finished. Full project M2/M3 acceptance additionally needs the natural-text evaluation and profiling deliverables.

**T2.5 is optional and not yet run.** `history_features=false` is supported during both training and evaluation, with matching controller structure. A meaningful ablation requires new trained policies under matched cases, budgets and seeds; changing a test-time feature alone is insufficient. It can be scheduled once the core configuration and budget are fixed, rather than waiting for every T1/T3 task.

## Published materials and experiment artifacts

This branch includes code, configurations, tests, source/provenance snapshots, compact logs, figures and reports. Large model files, result ZIPs and binary checkpoints remain outside Git under the existing ignore rules. Source SHA256 values and checkpoint SHA256 values are recorded; absolute paths in historical evidence describe the machine on which those experiments ran.

Historical reports and verification manifests retain their original execution-time state, including references to the earlier local integration candidate. They are not a live remote-publication status. The research evidence and original experiment outputs were not rewritten to imply later main runs or final-test access.
