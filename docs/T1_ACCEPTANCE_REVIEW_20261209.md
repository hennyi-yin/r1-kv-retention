# T1 acceptance and T3 cross-review — December 9, 2026

T1 delivery PR #17 is ready for independent cross-review. Its release assets remain unchanged. T3 final analysis PR #18 was audited against `69a7f33ec22d6e4d5225924e440a08b8c04009fc`, based on main `efdf909`. The integration check combined that tree with T1 head `97543db` without changing either experiment's frozen sources or settings.

## Verified

- All 13 T3 provenance-listed output hashes, all 12 run-config hashes and all three analysis-label hashes match.
- All 20,544 scored rows match the T1 scored-file SHA256, and strict final coverage passes.
- The complete frozen 10,000-resample analysis reproduces exactly, including seed-averaged cells, intervals, Holm decisions, secondary contrasts and the Task U verdict.
- Main tables and all 1,152 contrast/case/schedule classifications reproduce byte-for-byte; all 89 sampled annotations and the evidence decomposition reproduce exactly.
- All four T3 figures were visually checked.
- The combined #17/#18 tree passes 72 targeted tests. The duplicate-ZIP fixture emits its expected warning.
- The canonical training-freeze verifier passes: 24 outer artifacts, 57 raw files, two pilot audits, 360 diagnostic predictions, 15 formal configurations and matching current source. Its `final_evaluation_authorized: false` refers to the scope of the historical training freeze; final authorization is separately bound by the committed final plan.
- T1's 43-file delivery inventory and all 60 frozen source hashes verify against the combined tree.

The audit driver, receipt and full command logs are under [`evidence/t1_acceptance_20261209/`](../evidence/t1_acceptance_20261209/). The driver takes `--root <review-checkout>` and `--source <checkout-with-restored-T1-results>`; it does not execute the model or change analysis choices. Repeating the complete analysis is CPU work and can take several minutes.

## Review disposition

PR #18 has two requested wording corrections: report zero bootstrap tail counts without asserting an unsupported numerical p-value bound; and distinguish Task U's failure to establish equivalence from an interval entirely outside the equivalence band. Its interval crosses the -5 pp boundary. Neither correction requires new experiments or changes to the frozen analysis.

PR #17 is marked ready for review, with cross-review requested from Huiyu17 and kaffy811. Reviewers should confirm the report and timing qualifications, frozen source identities, release restore/inventory checks, and usability of the checkpoint and scored-row handoff. This record does not substitute for a teammate's review of the author's own PR or certify the shared report/submission as complete.
