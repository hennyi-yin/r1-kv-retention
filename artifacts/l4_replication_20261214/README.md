# Independent L4 replication evidence

This directory distinguishes the owner-approved execution contract from the subsequent T2 closeout.
The original three-seed study remains in `artifacts/t2_final_20261209` and `artifacts/t3_v3/final`.

| Location | Purpose |
|---|---|
| `authorization.json`, `PROTOCOL_AMENDMENT.txt` | Pre-final approval of32 homogeneous L4 retrains instead of12 exact original files+20 new runs |
| `final_plan.json`, `.jobs.jsonl.gz` | Distinct exact32-pin/41664-job plan; parent T3 plan is preserved |
| `cpu_acceptance.json` | The pre-execution binding tests; a historical record, not the closeout regression count |
| `training/` | Exact config/manifest/integrity/learning/validation files for32 completed runs;160 byte-hashed files |
| `report/` | CPU-rebuilt learning diagnostics, per-seed final table and three primary comparisons |
| `closeout/final_analysis.json` | Unmodified native final statistics |
| `closeout/independent_review.json` | Independent raw-answer re-score and integer seed-level exact-test check |
| `closeout/publication_manifest.json` | Scientific review asset size/SHA, per-file inventory and collaborator download entry |
| `closeout/training_*audit.json` | Light summaries of the prior full training audit, with original receipt hashes |
| `closeout/execution_summary.json` | Recorded shutdown and runtime summary; account/network identifiers excluded |

The light logs do not contain optimizer/update checkpoint tensors. The previously completed strict
journal/checkpoint audit is not re-created by reading these logs. Full training recovery provenance is
retained separately for T1; this PR adds portable scientific-result checks for T1/T3 peer review.
The training receipt predates final authorization: its `final_evaluation_run: false` and
`final_release_authorized: false` describe that earlier checkpoint. The later `release.json` and
`final_acceptance.json` record authorization and completion of the distinct L4 final.

The prepared scientific review package contains all final inputs/labels, raw/scored predictions,
run config, exact plans/indexes and execution-source reconstruction material. Upload to a companion
draft release is **pending explicit owner approval** after automatic review rejected raw-data sharing
under the documentation/PR authorization alone. Until then, the package remains local; peer reviewers
need an authorized handoff for row-level replication. No scientific row or full-cache failure was excluded.
Cloud account/network/session metadata and authentication logs are not included.

```bash
python tools/t2_l4_review.py --fetch --output results/l4_peer_review/review.json
python tools/t2_l4_report.py --output results/l4_peer_review/report
```

`--fetch` is enabled only after an approved asset API URL is recorded in the manifest. Otherwise
use `--archive` with an authorized copy; no download or credential lookup occurs for an unshared asset.

Reviewers should check `docs/T2_L4_REPLICATION_RESULTS_20261215.md` and
`docs/T2_METHOD_AND_CLOSEOUT_20261215.md`. All three primary claims remain not established;
per-trajectory plots or positive auxiliary interval bounds do not override the declared primary tests.
