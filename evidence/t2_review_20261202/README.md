# T2 review evidence

- `baseline_windows_utf8.log`: unmodified PR #4 tests, UTF-8 mode enabled; 52 passed, one skipped, nine Windows-path failures.
- `patched_windows_locale.log`: patched full suite, `python -X utf8=0`, local pinned-tokenizer fixture supplied; 68 passed, no skips.
- `summary.json`: review scope and test counts; fixtures are not LLM experiments.
- `source_snapshot.json`: reviewed runtime/exporter/notebook source hashes.
- `artifact_hashes.json`: SHA-256 inventory of this evidence directory, excluding itself.

The logs are byte-preserved. No model weights, checkpoints, training rollouts or final-test outputs are included.
