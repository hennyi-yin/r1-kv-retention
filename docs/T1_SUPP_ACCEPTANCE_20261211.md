# T1 supplementary execution-machine acceptance — December 11, 2026

**Closeout update, December 15.** PR #21/#22 and #24/#25 are merged. The independent L4 replication has completed all 32 trainings and 41,664 final jobs. The original 20-job RTX launch below is a dated engineering record. Current T1 peer review, recovery lineage, final audit and submission status are in [T1 closeout review](T1_CLOSEOUT_REVIEW_20261215.md). Follow that review for the submission reference.

The RTX 5070 execution machine passes a fresh target-precision gate and the corrected supplementary runner's development smoke. This supplies T1 engineering acceptance; it is not supplementary final evidence and does not complete any of the twenty new trainings.

**Launch update:** #21's correction was re-reviewed and accepted; #21 and #22 are merged in main `dbaf831`. The new training freeze and merged-main launch receipt are archived in [`artifacts/t1_supp_launch_20261211/`](../artifacts/t1_supp_launch_20261211/), with 70 passing targeted integration tests and a fresh queue plan. The blocked status below describes the earlier readiness snapshot. Actual queue progress is recorded separately in `results/t1_supp_formal_20261211/execution.json`; a launch receipt alone is not evidence of an optimizer update. The Windows queue prevents idle system sleep while running without changing global power settings.

## Verified execution

| Check | Evidence |
|---|---|
| Reviewed runner | PR #22 head `13b87bec6e06f75ac6c98fb347b9e279f6dae51e`; both previous findings fixed and threads resolved |
| Target environment | RTX 5070, CUDA 12.8, torch 2.11.0+cu128, transformers 4.57.6; pinned Qwen3-1.7B revision and BF16 |
| Fresh gate | Target-precision numerics, prefix-only boundary, and T2/T3 prefix/answer agreement pass |
| Development preflight | Eight real checkpoints, two original seeds, paired initializations, zero pending slots, matching model assets and sources |
| Real development smoke | 219/219 successful rows across three selected development cases and all six trajectories; no mock or relabelled checkpoint |
| Resume | Stopped after 31 completed jobs; resumed the other 188; the first rows remain byte-identical |
| Scoring/coverage | 219 scored rows; no missing, duplicate, seed, trajectory, residency, checkpoint or split failures |
| Tests | 61 supplementary runner/design/index tests; six T1 queue refusal tests; all pass |
| Formal training | 0/20 new runs started; 960 updates and 30,720 rollouts remain pending |
| Supplementary final | Not generated, opened or evaluated by this work |

The preflight's `cases: 96` is the size of the entire available development input set. The job matrix selects three cases, as confirmed by the 219 raw/scored rows and receipt. The smoke is a correctness/integration check, not a comparison of policy accuracy or uncontended performance. No final hypotheses, sample counts, trajectories or training settings were changed.

The byte inventory and small compressed raw development records are in [`artifacts/t1_supp_acceptance_20261211/`](../artifacts/t1_supp_acceptance_20261211/). `gate/target_precision/engineering.json` retains the actual numerical checks. The exact executed smoke driver is archived as evidence; it retains machine-specific paths. Use the standard CLI with remapped paths to reproduce elsewhere.

## Prepared T1 queue

[`tools/t1_supp_queue.py`](../tools/t1_supp_queue.py) serializes the declared jobs in complete seed blocks, with fixed, episode-random, shock and projection-masked groups within each new seed. It delegates training and auditing to the unchanged T2 commands, saves atomic status/process/log records, resumes committed journals without overwriting completed outputs, and writes passing cohort indexes only after all twenty runs complete. A stale training lock requires checking the original process before recovery; the queue never silently removes a run's lock.

`prepare` was executed successfully on the target machine: twenty jobs, 960 updates, 30,720 rollouts, training not started. The prepared plan is evidence of readiness, not a launch receipt.

```powershell
python tools/t1_supp_queue.py prepare --gate artifacts/t1_supp_acceptance_20261211/gate/gate.json --model-dir PINNED_MODEL_DIR --acceptance artifacts/t1_supp_acceptance_20261211/acceptance.json --output results/supp_queue_plan.json
```

## Remaining dependency and launch sequence

PR #20 is merged. PR #22 is re-approved and ready; its base still tracks #21. **PR #21 remains blocked by the requested probe-null interpretation correction.** T1 notified T2 that the minimal correction needs no new experiment. The agreed T2 handoff starts new training only after #20/#21 are merged and the target environment is accepted. This work therefore does not bypass #21's outstanding review or mislabel a prepared queue as running.

After #21's correction is independently confirmed:

1. Accept and merge #21, retarget #22 to main and merge it in order. Recheck changed bindings; the current T1 draft depends on those exact source changes.
2. Fetch and integrate accepted main. Re-run `prepare` and bind the supplementary training freeze with T2's guarded `bind-gate` command. Retain the separate historical freeze unchanged.
3. Record an actual launch acceptance JSON with scope `T1 supplementary launch after merged dependency acceptance`, `pass: true`, exact `accepted_main`, `dependency_heads` for PRs 21 and 22, and the matrix/gate/development-acceptance file SHA256 values. This file is intentionally absent while #21 is unresolved. The queue checks ancestry against fetched main and rejects empty/unmerged dependencies, stale bindings and mismatched receipts before training.
4. Start the queue using a separate hidden Windows process so the jobs survive the chat command session. Capture stdout/stderr and the process ID. Check `execution.json` and the first committed optimizer update to confirm actual execution.

```powershell
python tools/t1_supp_queue.py run --gate MATCHING_GATE --model-dir PINNED_MODEL_DIR --acceptance artifacts/t1_supp_acceptance_20261211/acceptance.json --freeze SUPPLEMENTARY_TRAINING_FREEZE --launch-receipt VERIFIED_LAUNCH_RECEIPT --output results/t1_supp_formal_20261211
# An interrupted, verified queue uses the same identity plus --resume.
```

T3 retains ownership of the one-time final-data freeze. This training queue never executes that command, opens final inputs or launches final evaluation. Once all new runs finish, T1 hands off the strict 15-row main / 5-row ablation indexes and raw runs. The original twelve checkpoints remain separately indexed.
