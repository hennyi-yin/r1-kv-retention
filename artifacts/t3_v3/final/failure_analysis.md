# Final failure analysis (descriptive)

Not part of the declared tests: no p values, no multiplicity claims. Early and late drop pooled; policy rows pool their three seeds.

## Evidence retention and exact match

| Task | Method | episodes | evidence retained | EM \| retained | EM \| evicted | EM |
|---|---|---:|---:|---:|---:|---:|
| squad_qa | `k_norm` | 192 | 54.7 | 84.8 | 13.8 | 52.6 |
| squad_qa | `random` | 192 | 41.7 | 76.2 | 8.9 | 37.0 |
| squad_qa | `rl:main:episode_random` | 576 | 33.9 | 71.8 | 11.0 | 31.6 |
| squad_qa | `rl:main:fixed` | 576 | 31.1 | 73.7 | 12.8 | 31.8 |
| squad_qa | `rl:main:shock` | 576 | 31.9 | 73.9 | 11.2 | 31.2 |
| squad_qa | `sink_recent` | 192 | 43.2 | 73.5 | 8.3 | 36.5 |
| synthetic_code | `k_norm` | 192 | 46.4 | 89.9 | 0.0 | 41.7 |
| synthetic_code | `position_prior` | 192 | 72.4 | 69.1 | 0.0 | 50.0 |
| synthetic_code | `random` | 192 | 60.9 | 82.9 | 0.0 | 50.5 |
| synthetic_code | `rl:control:fixed` | 576 | 68.1 | 80.6 | 0.0 | 54.9 |
| synthetic_code | `sink_recent` | 192 | 69.3 | 92.5 | 0.0 | 64.1 |
| synthetic_priority | `k_norm` | 192 | 34.9 | 100.0 | 0.0 | 34.9 |
| synthetic_priority | `oracle` | 192 | 100.0 | 99.5 | — | 99.5 |
| synthetic_priority | `position_prior` | 192 | 42.7 | 100.0 | 0.0 | 42.7 |
| synthetic_priority | `random` | 192 | 34.4 | 100.0 | 0.0 | 34.4 |
| synthetic_priority | `rl:ablation:shock` | 576 | 85.9 | 100.0 | 0.0 | 85.9 |
| synthetic_priority | `rl:control:fixed` | 576 | 26.0 | 99.3 | 0.0 | 25.9 |
| synthetic_priority | `rl:main:episode_random` | 576 | 86.1 | 99.0 | 0.0 | 85.2 |
| synthetic_priority | `rl:main:fixed` | 576 | 84.0 | 98.8 | 0.0 | 83.0 |
| synthetic_priority | `rl:main:shock` | 576 | 83.3 | 99.6 | 0.0 | 83.0 |
| synthetic_priority | `sink_recent` | 192 | 40.6 | 100.0 | 0.0 | 40.6 |
| synthetic_priority | `untrained:main:shock` | 576 | 45.3 | 98.5 | 0.0 | 44.6 |

## Error types of the sampled failure examples

Rule (recorded fields only): `evidence_evicted` if the gold evidence span was not resident; otherwise `format_or_truncation` if the answer failed the format check, else `evidence_kept_wrong_answer`; `full_cache_also_wrong` if even the full cache missed the case.

| Contrast | Category | examples | error types |
|---|---|---:|---|
| Task U: Task U control policy vs Task U validation-selected sink_recent | a_only_correct | 4 | evidence_evicted 2, evidence_kept_wrong_answer 1, format_or_truncation 1 |
| Task U: Task U control policy vs Task U validation-selected sink_recent | b_only_correct | 6 | evidence_evicted 5, evidence_kept_wrong_answer 1 |
| Task U: Task U control policy vs Task U validation-selected sink_recent | both_wrong_full_cache_right | 4 | evidence_evicted 4 |
| content features: shock policy vs content-ablated shock policy | a_only_correct | 4 | evidence_evicted 4 |
| content features: shock policy vs content-ablated shock policy | b_only_correct | 6 | evidence_evicted 6 |
| content features: shock policy vs content-ablated shock policy | both_wrong_full_cache_right | 2 | evidence_evicted 2 |
| episode_random policy vs baseline | a_only_correct | 6 | evidence_evicted 6 |
| episode_random policy vs baseline | b_only_correct | 4 | evidence_evicted 4 |
| episode_random policy vs baseline | both_wrong_full_cache_right | 6 | evidence_evicted 6 |
| episode_random policy vs baseline | both_wrong_full_cache_wrong | 1 | full_cache_also_wrong 1 |
| fixed-regime policy vs baseline | a_only_correct | 6 | evidence_evicted 6 |
| fixed-regime policy vs baseline | b_only_correct | 3 | evidence_evicted 3 |
| fixed-regime policy vs baseline | both_wrong_full_cache_right | 5 | evidence_evicted 5 |
| fixed-regime policy vs baseline | both_wrong_full_cache_wrong | 1 | full_cache_also_wrong 1 |
| learning: shock policy vs its untrained initialization | a_only_correct | 6 | evidence_evicted 6 |
| learning: shock policy vs its untrained initialization | b_only_correct | 3 | evidence_evicted 2, full_cache_also_wrong 1 |
| learning: shock policy vs its untrained initialization | both_wrong_full_cache_right | 6 | evidence_evicted 6 |
| primary: Task P shock policy vs validation-selected baseline | a_only_correct | 6 | evidence_evicted 6 |
| primary: Task P shock policy vs validation-selected baseline | b_only_correct | 4 | evidence_evicted 4 |
| primary: Task P shock policy vs validation-selected baseline | both_wrong_full_cache_right | 6 | evidence_evicted 6 |

All sampled examples: evidence_evicted 83, full_cache_also_wrong 3, evidence_kept_wrong_answer 2, format_or_truncation 1.
