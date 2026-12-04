# T2 v3.1 review evidence · 2026-12-03

Current review: T1/main `3f51d7c`, canonical T2 `dc31523`, T3-taskP `bcdc9b5` merged as the base.
No new Qwen/GPU training or final evaluation was executed in this review.

- `source_review.json`: inspected source revisions and the T3 historical BF16 calibration; its five reported source hashes match bcdc9b5.
- `calibration_analysis.json` / `analyze_calibration.py`: re-score all240 saved T3 predictions; position-stratified paired case-cluster bootstrap for the difference of proxy correlations. No model inference.
- `pytest.xml` / `verification.json`:152 passed, one missing-raw-SQuAD skip, two deliberately deselected inherited final-case generators.
- `cpu_run/`: one actual non-LLM32-rollout CPU run, paused after update1 and resumed to update4, with source/execution provenance and journal.
- `diagnosis/`:22 non-LLM paired validation rows and a recomputed summary; research decision correctly stays pending.
- `main_checkpoint_index.json`:0/9 real main checkpoints, never replaced with CPU fixtures.

The reference CPU run has another32 trajectories on the same8 contexts, used only for exact resume-weight comparison.
The8-case×4-rollout single-update structure is also covered by the test suite; all these are engineering fixtures, not additional independent research cases.

The original run manifest and journal are preserved. Their hashes reference local binary checkpoints/update journals,
which remain in ignored `results/t2v3_cpu_20261203_final/`. They are not shipped as real main policies.
Compressed episode/case-bank files decompress to the original bytes and match original manifest hashes.
The diagnostic checkpoint path is redacted to a portable local-results label; predictions/positions and their original SHA are retained.
To run `verify-run`, use the complete local output directory or reproduce it with the [runbook](../../docs/T2_V3_RUNBOOK.md).

No original PDF/model weights or repeated result ZIPs are included. See the [review](../../docs/T2_TRAINER_REVIEW_20261203.md)
and [current acceptance criteria](../../docs/T2_V3_ACCEPTANCE.md) for scope and remaining GPU gates.
