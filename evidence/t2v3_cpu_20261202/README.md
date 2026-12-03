# T2 v3 CPU evidence only · 2026-12-02

No Qwen inference, real GPU training or final-test evaluation is represented here.
`branch_audit.json` records the two remote heads inspected before publication and the user's canonical T2 ancestry.
`verification.json` and `pytest.xml` record 120 passes, one missing-raw-SQuAD skip and two deliberately deselected inherited final-case generators.

`cpu_run/` contains the actual 4-update / 8-group / 32-rollout tensor-fixture smoke run, including source hashes,
strict prefix-only invariants and per-episode traces. `diagnosis_CPU_NOT_LLM.json` records the additional 22 fixture
validation episodes and correctly leaves research authorization pending. `main_checkpoint_index.json` records 0/9 real main completions.

The execution manifest is preserved. Its hashes describe the original local output directory, including checkpoints
and update journals that are intentionally not published. `episodes.jsonl.gz` and `case_bank.json.gz` decompress to
those original files; their decompressed bytes match the manifest SHA256. Other copied CPU sidecars also match.
The diagnosis checkpoint path is redacted to a portable local-results label; its recorded file SHA256 is unchanged.

Reproduce with `scripts/t2v3_run.py cpu-smoke` and a local pinned tokenizer, using the [runbook](../../docs/T2_V3_RUNBOOK.md).
CPU binary checkpoints remain in local ignored results. Do not supply them as T1/T3 real main policies.
