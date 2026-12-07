# T1 real v3.1 pilot execution — 2026-12-06

The canonical fixed and shock pilots have completed on RTX 5070 using the pinned Qwen3-1.7B model in BF16. Both configurations retain the T2 learning method, reward, hyperparameters, 12 updates, 8 cases/update and 4 rollouts/case. Training core bytes match T2 `10657d4`; no method tuning or final-set access occurred.

## Execution and integrity

- Two pilots, 384 prefix-only training episodes each (768 total), with 12 optimizer updates each.
- Canonical run verification passes for both outputs. Frozen-model hashes, finite gradients, unchanged projection, prefix-only training and checkpoint reload checks pass.
- Independent canonical diagnosis: 360 prediction-bearing rows on 24 validation cases. Baselines are shared, not duplicated into independent samples. Selection and pilot diagnosis use fixed_448/id_shock only, not final early/late schedules.
- T1 trained-checkpoint smoke: four native T2/T3 pairs (two selected policies, early/late, one published validation case) match in retained prefix positions and generated answer. This is engineering only: no EM scoring, checkpoint selection or OOD tuning.
- The raw archive was independently extracted to a temporary directory and both restored runs passed canonical current-source verification.
- Complete raw outputs (including all update checkpoints and diagnosis rows) are archived in `artifacts/t1_v31_pilots_20261206/raw_runs.zip`; `raw_inventory.json` records each uncompressed hash. The archive has been read back and checked file by file.
- Historical T1 untrained profiles and historical v2 pilots are not counted as these runs. Formal training remains unstarted.

## Existing acceptance outcome

| Pilot | Initial EM | Selected EM | Best ID baseline | Gain vs initial | Gain vs baseline | Reward-varying groups | Proxy/EM correlation | Decision |
|---|---:|---:|---|---:|---:|---:|---:|---|
| v3-pilot-fixed-s7917 | 0.2917 | 0.6875 | random | +0.3958 | +0.1458 | 0.9688 | 0.35123631512392794 | proceed_to_frozen_main |
| v3-pilot-shock-s7917 | 0.2917 | 0.6667 | random | +0.3750 | +0.1250 | 0.9167 | 0.32808373260588225 | proceed_to_frozen_main |

Acceptance thresholds are unchanged: full-cache EM >= 0.90, reward-varying groups >= 0.20, at least +5 percentage points against both initialization and the strongest ID baseline, proxy/EM correlation >= 0.20, and all engineering/boundary checks. Engineering integrity alone does not authorize formal training.

Both pilots pass all existing criteria.

The strongest pilot ID baseline is random at 54.17% on fixed_448/id_shock. This differs from the 50% Task P early/late validation average used to select the final primary baseline; the two distributions must not be conflated.

This is one shared policy seed and 24 repeatedly evaluated validation cases. It is not a final-test result or a measure of training-seed uncertainty. Proxy/EM correlations are descriptive across pooled methods on repeated cases.

## Measured elapsed time

| Stage | Minutes |
|---|---:|
| v3-pilot-fixed-s7917 | 8.38 |
| v3-pilot-fixed-s7917-audit | 0.08 |
| v3-pilot-shock-s7917 | 8.16 |
| v3-pilot-shock-s7917-audit | 0.08 |
| paired-diagnosis | 6.21 |

![Pilot training curves](../artifacts/t1_v31_pilots_20261206/pilot_curves.png)

## Reproduction and handoff

Extract the raw archive to a fresh directory. The original output files and absolute provenance paths are retained byte-for-byte; do not edit them to relocate a diagnosis. `python scripts/t2v3_run.py verify-run --run <restored-run>` verifies the committed bytes and training semantics. The packaging check additionally required current source/data identity with `verify_run(..., require_current=True)`. For a new diagnosis, supply both restored `best.pt` paths and a matching local BF16 gate to `t2v3_run.py diagnose` with a fresh output directory. The archived driver records the original sequence and exact commands in `execution.json`.

T2 owns the learning diagnosis and acceptance decision. T1 supplies execution and artifacts. Formal training and T3 final evaluation require their predeclared freeze and are not started by this pilot batch.
