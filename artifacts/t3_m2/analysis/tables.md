# T3 M2 validation tables

## Reference runs by prompt

| Task | Prompt | Method | n | EM % | Format OK % | Stop % | Pilot-rule % / F1 |
|---|---|---|---:|---:|---:|---:|---:|
| squad_qa | `qa-closedbook-v1-qwen3-nonthinking-answercue` | closed_book | 48 | 18.8 | 100.0 | 100.0 | 0.337 |
| squad_qa | `qa-closedbook-v1-qwen3-nonthinking-plain` | closed_book | 48 | 12.5 | 100.0 | 100.0 | 0.275 |
| squad_qa | `qa-v1-qwen3-nonthinking-answercue` | full_cache | 48 | 77.1 | 100.0 | 100.0 | 0.853 |
| squad_qa | `qa-v1-qwen3-nonthinking-plain` | full_cache | 48 | 58.3 | 100.0 | 100.0 | 0.709 |
| synthetic_code | `syn-v1-qwen3-nonthinking-codecue` | full_cache | 24 | 100.0 | 100.0 | 100.0 | 100.0 |
| synthetic_code | `syn-v1-qwen3-nonthinking-plain` | full_cache | 24 | 100.0 | 100.0 | 100.0 | 100.0 |

## Constrained methods (validation)

| Task | Method | Schedule | n | EM % | Evidence kept % | Format OK % | Resident at query |
|---|---|---|---:|---:|---:|---:|---:|
| squad_qa | k_norm | early_drop | 48 | 50.0 | 37.5 | 100.0 | 512 |
| squad_qa | k_norm | fixed_256 | 48 | 29.2 | 14.6 | 100.0 | 256 |
| squad_qa | k_norm | fixed_448 | 48 | 45.8 | 31.2 | 100.0 | 448 |
| squad_qa | k_norm | fixed_512 | 48 | 47.9 | 33.3 | 100.0 | 512 |
| squad_qa | k_norm | late_drop | 48 | 43.8 | 39.6 | 100.0 | 384 |
| squad_qa | k_norm_min_diag | early_drop | 48 | 45.8 | 47.9 | 100.0 | 512 |
| squad_qa | k_norm_min_diag | fixed_256 | 48 | 33.3 | 16.7 | 100.0 | 256 |
| squad_qa | k_norm_min_diag | fixed_448 | 48 | 43.8 | 45.8 | 100.0 | 448 |
| squad_qa | k_norm_min_diag | fixed_512 | 48 | 41.7 | 52.1 | 100.0 | 512 |
| squad_qa | k_norm_min_diag | late_drop | 48 | 45.8 | 45.8 | 100.0 | 384 |
| squad_qa | random | early_drop | 48 | 47.9 | 43.8 | 100.0 | 512 |
| squad_qa | random | fixed_256 | 48 | 35.4 | 22.9 | 100.0 | 256 |
| squad_qa | random | fixed_448 | 48 | 50.0 | 41.7 | 100.0 | 448 |
| squad_qa | random | fixed_512 | 48 | 41.7 | 31.2 | 100.0 | 512 |
| squad_qa | random | late_drop | 48 | 33.3 | 39.6 | 100.0 | 384 |
| squad_qa | sink_recent | early_drop | 48 | 45.8 | 50.0 | 100.0 | 512 |
| squad_qa | sink_recent | fixed_256 | 48 | 35.4 | 31.2 | 100.0 | 256 |
| squad_qa | sink_recent | fixed_448 | 48 | 43.8 | 35.4 | 100.0 | 448 |
| squad_qa | sink_recent | fixed_512 | 48 | 47.9 | 50.0 | 100.0 | 512 |
| squad_qa | sink_recent | late_drop | 48 | 35.4 | 33.3 | 100.0 | 384 |
| synthetic_code | k_norm | early_drop | 24 | 50.0 | 50.0 | 95.8 | 512 |
| synthetic_code | k_norm | fixed_256 | 24 | 25.0 | 25.0 | 87.5 | 256 |
| synthetic_code | k_norm | fixed_448 | 24 | 45.8 | 45.8 | 95.8 | 448 |
| synthetic_code | k_norm | fixed_512 | 24 | 45.8 | 45.8 | 95.8 | 512 |
| synthetic_code | k_norm | late_drop | 24 | 33.3 | 33.3 | 95.8 | 384 |
| synthetic_code | k_norm_min_diag | early_drop | 24 | 50.0 | 50.0 | 95.8 | 512 |
| synthetic_code | k_norm_min_diag | fixed_256 | 24 | 37.5 | 37.5 | 91.7 | 256 |
| synthetic_code | k_norm_min_diag | fixed_448 | 24 | 45.8 | 45.8 | 95.8 | 448 |
| synthetic_code | k_norm_min_diag | fixed_512 | 24 | 50.0 | 54.2 | 95.8 | 512 |
| synthetic_code | k_norm_min_diag | late_drop | 24 | 37.5 | 37.5 | 95.8 | 384 |
| synthetic_code | random | early_drop | 24 | 54.2 | 58.3 | 95.8 | 512 |
| synthetic_code | random | fixed_256 | 24 | 20.8 | 25.0 | 95.8 | 256 |
| synthetic_code | random | fixed_448 | 24 | 33.3 | 41.7 | 91.7 | 448 |
| synthetic_code | random | fixed_512 | 24 | 45.8 | 50.0 | 95.8 | 512 |
| synthetic_code | random | late_drop | 24 | 25.0 | 29.2 | 100.0 | 384 |
| synthetic_code | sink_recent | early_drop | 24 | 62.5 | 62.5 | 100.0 | 512 |
| synthetic_code | sink_recent | fixed_256 | 24 | 25.0 | 25.0 | 87.5 | 256 |
| synthetic_code | sink_recent | fixed_448 | 24 | 54.2 | 58.3 | 95.8 | 448 |
| synthetic_code | sink_recent | fixed_512 | 24 | 62.5 | 62.5 | 100.0 | 512 |
| synthetic_code | sink_recent | late_drop | 24 | 37.5 | 41.7 | 91.7 | 384 |

## Late minus early (percentage points, paired bootstrap 95% CI)

| Task | Method | n cases | groups | Late − early | 95% CI | late-only / early-only |
|---|---|---:|---:|---:|---|---|
| squad_qa | k_norm | 48 | 24 | -6.2 | [-16.7, +4.2] | 2 / 5 |
| squad_qa | k_norm_min_diag | 48 | 24 | +0.0 | [-10.4, +8.3] | 2 / 2 |
| squad_qa | random | 48 | 24 | -14.6 | [-31.2, +0.0] | 3 / 10 |
| squad_qa | sink_recent | 48 | 24 | -10.4 | [-20.8, +0.0] | 1 / 6 |
| synthetic_code | k_norm | 24 | 3 | -16.7 | [-29.2, -4.2] | 1 / 5 |
| synthetic_code | k_norm_min_diag | 24 | 3 | -12.5 | [-25.0, +0.0] | 0 / 3 |
| synthetic_code | random | 24 | 3 | -29.2 | [-50.0, -8.3] | 1 / 8 |
| synthetic_code | sink_recent | 24 | 3 | -25.0 | [-33.3, -12.5] | 0 / 6 |

## K-norm direction (min-diag − declared max-evict; schedule-averaged EM, pp)

| Task | n cases | groups | Difference | 95% CI |
|---|---:|---:|---:|---|
| squad_qa | 48 | 24 | -1.2 | [-15.0, +14.2] |
| synthetic_code | 24 | 3 | +4.2 | [-14.2, +23.3] |

## Full-cache-correct subset

| Task | Method | Schedule | Denominator | EM % | Lost % |
|---|---|---|---:|---:|---:|
| squad_qa | k_norm | early_drop | 37 | 62.2 | 37.8 |
| squad_qa | k_norm | fixed_256 | 37 | 35.1 | 64.9 |
| squad_qa | k_norm | fixed_448 | 37 | 54.1 | 45.9 |
| squad_qa | k_norm | fixed_512 | 37 | 56.8 | 43.2 |
| squad_qa | k_norm | late_drop | 37 | 54.1 | 45.9 |
| squad_qa | k_norm_min_diag | early_drop | 37 | 51.4 | 48.6 |
| squad_qa | k_norm_min_diag | fixed_256 | 37 | 43.2 | 56.8 |
| squad_qa | k_norm_min_diag | fixed_448 | 37 | 51.4 | 48.6 |
| squad_qa | k_norm_min_diag | fixed_512 | 37 | 48.6 | 51.4 |
| squad_qa | k_norm_min_diag | late_drop | 37 | 51.4 | 48.6 |
| squad_qa | random | early_drop | 37 | 56.8 | 43.2 |
| squad_qa | random | fixed_256 | 37 | 43.2 | 56.8 |
| squad_qa | random | fixed_448 | 37 | 54.1 | 45.9 |
| squad_qa | random | fixed_512 | 37 | 48.6 | 51.4 |
| squad_qa | random | late_drop | 37 | 37.8 | 62.2 |
| squad_qa | sink_recent | early_drop | 37 | 54.1 | 45.9 |
| squad_qa | sink_recent | fixed_256 | 37 | 40.5 | 59.5 |
| squad_qa | sink_recent | fixed_448 | 37 | 48.6 | 51.4 |
| squad_qa | sink_recent | fixed_512 | 37 | 56.8 | 43.2 |
| squad_qa | sink_recent | late_drop | 37 | 37.8 | 62.2 |
| synthetic_code | k_norm | early_drop | 24 | 50.0 | 50.0 |
| synthetic_code | k_norm | fixed_256 | 24 | 25.0 | 75.0 |
| synthetic_code | k_norm | fixed_448 | 24 | 45.8 | 54.2 |
| synthetic_code | k_norm | fixed_512 | 24 | 45.8 | 54.2 |
| synthetic_code | k_norm | late_drop | 24 | 33.3 | 66.7 |
| synthetic_code | k_norm_min_diag | early_drop | 24 | 50.0 | 50.0 |
| synthetic_code | k_norm_min_diag | fixed_256 | 24 | 37.5 | 62.5 |
| synthetic_code | k_norm_min_diag | fixed_448 | 24 | 45.8 | 54.2 |
| synthetic_code | k_norm_min_diag | fixed_512 | 24 | 50.0 | 50.0 |
| synthetic_code | k_norm_min_diag | late_drop | 24 | 37.5 | 62.5 |
| synthetic_code | random | early_drop | 24 | 54.2 | 45.8 |
| synthetic_code | random | fixed_256 | 24 | 20.8 | 79.2 |
| synthetic_code | random | fixed_448 | 24 | 33.3 | 66.7 |
| synthetic_code | random | fixed_512 | 24 | 45.8 | 54.2 |
| synthetic_code | random | late_drop | 24 | 25.0 | 75.0 |
| synthetic_code | sink_recent | early_drop | 24 | 62.5 | 37.5 |
| synthetic_code | sink_recent | fixed_256 | 24 | 25.0 | 75.0 |
| synthetic_code | sink_recent | fixed_448 | 24 | 54.2 | 45.8 |
| synthetic_code | sink_recent | fixed_512 | 24 | 62.5 | 37.5 |
| synthetic_code | sink_recent | late_drop | 24 | 37.5 | 62.5 |

## Natural QA by closed-book correctness

| Prompt | Method | Schedule | Closed-book correct | n | EM % |
|---|---|---|---|---:|---:|
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm | early_drop | 0 | 39 | 38.5 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm | early_drop | 1 | 9 | 100.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm | fixed_256 | 0 | 39 | 17.9 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm | fixed_256 | 1 | 9 | 77.8 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm | fixed_448 | 0 | 39 | 38.5 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm | fixed_448 | 1 | 9 | 77.8 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm | fixed_512 | 0 | 39 | 41.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm | fixed_512 | 1 | 9 | 77.8 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm | late_drop | 0 | 39 | 30.8 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm | late_drop | 1 | 9 | 100.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm_min_diag | early_drop | 0 | 39 | 35.9 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm_min_diag | early_drop | 1 | 9 | 88.9 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm_min_diag | fixed_256 | 0 | 39 | 20.5 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm_min_diag | fixed_256 | 1 | 9 | 88.9 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm_min_diag | fixed_448 | 0 | 39 | 33.3 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm_min_diag | fixed_448 | 1 | 9 | 88.9 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm_min_diag | fixed_512 | 0 | 39 | 30.8 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm_min_diag | fixed_512 | 1 | 9 | 88.9 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm_min_diag | late_drop | 0 | 39 | 35.9 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm_min_diag | late_drop | 1 | 9 | 88.9 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | random | early_drop | 0 | 39 | 38.5 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | random | early_drop | 1 | 9 | 88.9 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | random | fixed_256 | 0 | 39 | 23.1 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | random | fixed_256 | 1 | 9 | 88.9 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | random | fixed_448 | 0 | 39 | 38.5 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | random | fixed_448 | 1 | 9 | 100.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | random | fixed_512 | 0 | 39 | 28.2 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | random | fixed_512 | 1 | 9 | 100.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | random | late_drop | 0 | 39 | 20.5 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | random | late_drop | 1 | 9 | 88.9 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | sink_recent | early_drop | 0 | 39 | 35.9 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | sink_recent | early_drop | 1 | 9 | 88.9 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | sink_recent | fixed_256 | 0 | 39 | 25.6 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | sink_recent | fixed_256 | 1 | 9 | 77.8 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | sink_recent | fixed_448 | 0 | 39 | 33.3 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | sink_recent | fixed_448 | 1 | 9 | 88.9 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | sink_recent | fixed_512 | 0 | 39 | 35.9 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | sink_recent | fixed_512 | 1 | 9 | 100.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | sink_recent | late_drop | 0 | 39 | 23.1 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | sink_recent | late_drop | 1 | 9 | 88.9 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | full_cache | - | 0 | 39 | 74.4 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | full_cache | - | 1 | 9 | 88.9 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | k_norm | early_drop | 0 | 42 | 42.9 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | k_norm | early_drop | 1 | 6 | 100.0 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | k_norm | fixed_256 | 0 | 42 | 21.4 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | k_norm | fixed_256 | 1 | 6 | 83.3 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | k_norm | fixed_448 | 0 | 42 | 40.5 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | k_norm | fixed_448 | 1 | 6 | 83.3 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | k_norm | fixed_512 | 0 | 42 | 42.9 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | k_norm | fixed_512 | 1 | 6 | 83.3 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | k_norm | late_drop | 0 | 42 | 35.7 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | k_norm | late_drop | 1 | 6 | 100.0 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | k_norm_min_diag | early_drop | 0 | 42 | 38.1 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | k_norm_min_diag | early_drop | 1 | 6 | 100.0 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | k_norm_min_diag | fixed_256 | 0 | 42 | 26.2 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | k_norm_min_diag | fixed_256 | 1 | 6 | 83.3 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | k_norm_min_diag | fixed_448 | 0 | 42 | 38.1 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | k_norm_min_diag | fixed_448 | 1 | 6 | 83.3 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | k_norm_min_diag | fixed_512 | 0 | 42 | 35.7 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | k_norm_min_diag | fixed_512 | 1 | 6 | 83.3 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | k_norm_min_diag | late_drop | 0 | 42 | 40.5 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | k_norm_min_diag | late_drop | 1 | 6 | 83.3 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | random | early_drop | 0 | 42 | 42.9 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | random | early_drop | 1 | 6 | 83.3 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | random | fixed_256 | 0 | 42 | 31.0 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | random | fixed_256 | 1 | 6 | 66.7 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | random | fixed_448 | 0 | 42 | 42.9 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | random | fixed_448 | 1 | 6 | 100.0 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | random | fixed_512 | 0 | 42 | 35.7 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | random | fixed_512 | 1 | 6 | 83.3 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | random | late_drop | 0 | 42 | 26.2 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | random | late_drop | 1 | 6 | 83.3 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | sink_recent | early_drop | 0 | 42 | 38.1 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | sink_recent | early_drop | 1 | 6 | 100.0 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | sink_recent | fixed_256 | 0 | 42 | 28.6 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | sink_recent | fixed_256 | 1 | 6 | 83.3 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | sink_recent | fixed_448 | 0 | 42 | 35.7 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | sink_recent | fixed_448 | 1 | 6 | 100.0 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | sink_recent | fixed_512 | 0 | 42 | 40.5 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | sink_recent | fixed_512 | 1 | 6 | 100.0 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | sink_recent | late_drop | 0 | 42 | 28.6 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | sink_recent | late_drop | 1 | 6 | 83.3 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | full_cache | - | 0 | 42 | 76.2 |
| `qa-closedbook-v1-qwen3-nonthinking-plain` | full_cache | - | 1 | 6 | 83.3 |

## Strict vs pilot synthetic scorer

| Prompt | Cell | Rows |
|---|---|---:|
| `syn-v1-qwen3-nonthinking-codecue` | strict=0,pilot=0 | 278 |
| `syn-v1-qwen3-nonthinking-codecue` | strict=1,pilot=1 | 226 |
| `syn-v1-qwen3-nonthinking-plain` | strict=1,pilot=1 | 24 |

## K-norm score spread within eviction steps (last-layer key RMS)

| Task | Method | Steps | Median range | Median std | Median score | Median range / score |
|---|---|---:|---:|---:|---:|---:|
| squad_qa | k_norm | 9024 | 0.2053 | 0.0537 | 3.1075 | 0.0661 |
| squad_qa | k_norm_min_diag | 9024 | 0.1971 | 0.0512 | 3.0377 | 0.0651 |
| squad_qa | random | 9024 | 0.2838 | 0.0730 | 3.0681 | 0.0924 |
| squad_qa | sink_recent | 9024 | 0.2509 | 0.0653 | 3.0637 | 0.0824 |
| synthetic_code | k_norm | 4512 | 0.3532 | 0.0999 | 3.2986 | 0.1071 |
| synthetic_code | k_norm_min_diag | 4512 | 0.1120 | 0.0301 | 3.2481 | 0.0344 |
| synthetic_code | random | 4512 | 0.3952 | 0.0952 | 3.2716 | 0.1217 |
| synthetic_code | sink_recent | 4512 | 0.1410 | 0.0377 | 3.2608 | 0.0431 |

## Runtime per episode (ms)

| Task | Method | Episodes | Mean total | p95 total | Mean selection | Mean compaction |
|---|---|---:|---:|---:|---:|---:|
| squad_qa | closed_book | 96 | 776 | 1896 | 0.0 | 0.0 |
| squad_qa | full_cache | 96 | 3275 | 5553 | 0.0 | 0.0 |
| squad_qa | k_norm | 240 | 3573 | 5726 | 49.6 | 55.4 |
| squad_qa | k_norm_min_diag | 240 | 3563 | 5807 | 50.3 | 55.9 |
| squad_qa | random | 240 | 3552 | 5935 | 50.1 | 55.4 |
| squad_qa | sink_recent | 240 | 3639 | 6161 | 52.4 | 56.0 |
| synthetic_code | full_cache | 48 | 4490 | 5158 | 0.0 | 0.0 |
| synthetic_code | k_norm | 120 | 4791 | 5236 | 62.2 | 70.7 |
| synthetic_code | k_norm_min_diag | 120 | 4911 | 5568 | 61.7 | 69.7 |
| synthetic_code | random | 120 | 4884 | 5519 | 61.4 | 70.2 |
| synthetic_code | sink_recent | 120 | 4867 | 5913 | 67.7 | 69.6 |
