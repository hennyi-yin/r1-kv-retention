# T3 M2 validation tables

## Reference runs by prompt

| Task | Prompt | Method | n | EM % | Format OK % | Stop % | Pilot-rule % / F1 |
|---|---|---|---:|---:|---:|---:|---:|
| squad_qa | `qa-closedbook-v1-qwen3-nonthinking-answercue` | closed_book | 2 | 0.0 | 100.0 | 100.0 | 0.208 |
| squad_qa | `qa-v1-qwen3-nonthinking-answercue` | full_cache | 2 | 100.0 | 100.0 | 100.0 | 1.000 |
| synthetic_code | `syn-v1-qwen3-nonthinking-codecue` | full_cache | 2 | 100.0 | 100.0 | 100.0 | 100.0 |

## Constrained methods (validation)

| Task | Method | Schedule | n | EM % | Evidence kept % | Format OK % | Resident at query |
|---|---|---|---:|---:|---:|---:|---:|
| squad_qa | k_norm | early_drop | 2 | 50.0 | 50.0 | 100.0 | 512 |
| squad_qa | k_norm | fixed_256 | 2 | 0.0 | 0.0 | 100.0 | 256 |
| squad_qa | k_norm | fixed_448 | 2 | 50.0 | 50.0 | 100.0 | 448 |
| squad_qa | k_norm | fixed_512 | 2 | 50.0 | 50.0 | 100.0 | 512 |
| squad_qa | k_norm | late_drop | 2 | 0.0 | 0.0 | 100.0 | 384 |
| squad_qa | random | early_drop | 2 | 0.0 | 0.0 | 100.0 | 512 |
| squad_qa | random | fixed_256 | 2 | 0.0 | 0.0 | 100.0 | 256 |
| squad_qa | random | fixed_448 | 2 | 0.0 | 0.0 | 100.0 | 448 |
| squad_qa | random | fixed_512 | 2 | 50.0 | 50.0 | 100.0 | 512 |
| squad_qa | random | late_drop | 2 | 0.0 | 0.0 | 100.0 | 384 |
| squad_qa | rl:episode_random | early_drop | 2 | 33.3 | 33.3 | 100.0 | 512 |
| squad_qa | rl:episode_random | fixed_256 | 2 | 33.3 | 33.3 | 100.0 | 256 |
| squad_qa | rl:episode_random | fixed_448 | 2 | 50.0 | 33.3 | 100.0 | 448 |
| squad_qa | rl:episode_random | fixed_512 | 2 | 50.0 | 33.3 | 100.0 | 512 |
| squad_qa | rl:episode_random | late_drop | 2 | 33.3 | 33.3 | 100.0 | 384 |
| squad_qa | rl:fixed | early_drop | 2 | 33.3 | 33.3 | 100.0 | 512 |
| squad_qa | rl:fixed | fixed_256 | 2 | 33.3 | 33.3 | 100.0 | 256 |
| squad_qa | rl:fixed | fixed_448 | 2 | 66.7 | 33.3 | 100.0 | 448 |
| squad_qa | rl:fixed | fixed_512 | 2 | 66.7 | 33.3 | 100.0 | 512 |
| squad_qa | rl:fixed | late_drop | 2 | 33.3 | 33.3 | 100.0 | 384 |
| squad_qa | rl:shock | early_drop | 2 | 0.0 | 0.0 | 100.0 | 512 |
| squad_qa | rl:shock | fixed_256 | 2 | 0.0 | 0.0 | 100.0 | 256 |
| squad_qa | rl:shock | fixed_448 | 2 | 0.0 | 0.0 | 100.0 | 448 |
| squad_qa | rl:shock | fixed_512 | 2 | 16.7 | 0.0 | 100.0 | 512 |
| squad_qa | rl:shock | late_drop | 2 | 0.0 | 0.0 | 100.0 | 384 |
| squad_qa | sink_recent | early_drop | 2 | 0.0 | 0.0 | 100.0 | 512 |
| squad_qa | sink_recent | fixed_256 | 2 | 0.0 | 0.0 | 100.0 | 256 |
| squad_qa | sink_recent | fixed_448 | 2 | 0.0 | 0.0 | 100.0 | 448 |
| squad_qa | sink_recent | fixed_512 | 2 | 0.0 | 0.0 | 100.0 | 512 |
| squad_qa | sink_recent | late_drop | 2 | 0.0 | 0.0 | 100.0 | 384 |
| synthetic_code | k_norm | early_drop | 2 | 50.0 | 50.0 | 100.0 | 512 |
| synthetic_code | k_norm | fixed_256 | 2 | 50.0 | 50.0 | 100.0 | 256 |
| synthetic_code | k_norm | fixed_448 | 2 | 50.0 | 50.0 | 100.0 | 448 |
| synthetic_code | k_norm | fixed_512 | 2 | 50.0 | 50.0 | 100.0 | 512 |
| synthetic_code | k_norm | late_drop | 2 | 50.0 | 50.0 | 100.0 | 384 |
| synthetic_code | random | early_drop | 2 | 0.0 | 50.0 | 100.0 | 512 |
| synthetic_code | random | fixed_256 | 2 | 0.0 | 0.0 | 100.0 | 256 |
| synthetic_code | random | fixed_448 | 2 | 50.0 | 50.0 | 100.0 | 448 |
| synthetic_code | random | fixed_512 | 2 | 50.0 | 50.0 | 100.0 | 512 |
| synthetic_code | random | late_drop | 2 | 0.0 | 50.0 | 100.0 | 384 |
| synthetic_code | rl:episode_random | early_drop | 2 | 33.3 | 33.3 | 100.0 | 512 |
| synthetic_code | rl:episode_random | fixed_256 | 2 | 33.3 | 33.3 | 100.0 | 256 |
| synthetic_code | rl:episode_random | fixed_448 | 2 | 33.3 | 33.3 | 100.0 | 448 |
| synthetic_code | rl:episode_random | fixed_512 | 2 | 50.0 | 50.0 | 100.0 | 512 |
| synthetic_code | rl:episode_random | late_drop | 2 | 33.3 | 33.3 | 83.3 | 384 |
| synthetic_code | rl:fixed | early_drop | 2 | 50.0 | 50.0 | 100.0 | 512 |
| synthetic_code | rl:fixed | fixed_256 | 2 | 33.3 | 33.3 | 100.0 | 256 |
| synthetic_code | rl:fixed | fixed_448 | 2 | 33.3 | 33.3 | 100.0 | 448 |
| synthetic_code | rl:fixed | fixed_512 | 2 | 50.0 | 50.0 | 100.0 | 512 |
| synthetic_code | rl:fixed | late_drop | 2 | 33.3 | 33.3 | 100.0 | 384 |
| synthetic_code | rl:shock | early_drop | 2 | 50.0 | 50.0 | 100.0 | 512 |
| synthetic_code | rl:shock | fixed_256 | 2 | 16.7 | 16.7 | 100.0 | 256 |
| synthetic_code | rl:shock | fixed_448 | 2 | 16.7 | 16.7 | 100.0 | 448 |
| synthetic_code | rl:shock | fixed_512 | 2 | 50.0 | 50.0 | 100.0 | 512 |
| synthetic_code | rl:shock | late_drop | 2 | 16.7 | 16.7 | 100.0 | 384 |
| synthetic_code | sink_recent | early_drop | 2 | 50.0 | 50.0 | 100.0 | 512 |
| synthetic_code | sink_recent | fixed_256 | 2 | 0.0 | 0.0 | 100.0 | 256 |
| synthetic_code | sink_recent | fixed_448 | 2 | 0.0 | 0.0 | 100.0 | 448 |
| synthetic_code | sink_recent | fixed_512 | 2 | 50.0 | 50.0 | 100.0 | 512 |
| synthetic_code | sink_recent | late_drop | 2 | 0.0 | 0.0 | 100.0 | 384 |

## Late minus early (percentage points, paired bootstrap 95% CI)

| Task | Method | n cases | groups | Late − early | 95% CI | late-only / early-only |
|---|---|---:|---:|---:|---|---|
| squad_qa | k_norm | 2 | 1 | -50.0 | [-50.0, -50.0] | 0 / 1 |
| squad_qa | random | 2 | 1 | +0.0 | [+0.0, +0.0] | 0 / 0 |
| squad_qa | rl:episode_random | 2 | 1 | +0.0 | [+0.0, +0.0] | 0 / 0 |
| squad_qa | rl:fixed | 2 | 1 | +0.0 | [+0.0, +0.0] | 0 / 0 |
| squad_qa | rl:shock | 2 | 1 | +0.0 | [+0.0, +0.0] | 0 / 0 |
| squad_qa | sink_recent | 2 | 1 | +0.0 | [+0.0, +0.0] | 0 / 0 |
| synthetic_code | k_norm | 2 | 2 | +0.0 | [+0.0, +0.0] | 0 / 0 |
| synthetic_code | random | 2 | 2 | +0.0 | [+0.0, +0.0] | 0 / 0 |
| synthetic_code | rl:episode_random | 2 | 2 | +0.0 | [+0.0, +0.0] | 0 / 0 |
| synthetic_code | rl:fixed | 2 | 2 | -16.7 | [-16.7, -16.7] | 0 / 1 |
| synthetic_code | rl:shock | 2 | 2 | -33.3 | [-33.3, -33.3] | 0 / 1 |
| synthetic_code | sink_recent | 2 | 2 | -50.0 | [-50.0, -50.0] | 0 / 1 |

## K-norm direction (min-diag − declared max-evict; schedule-averaged EM, pp)

| Task | n cases | groups | Difference | 95% CI |
|---|---:|---:|---:|---|

## Full-cache-correct subset

| Task | Method | Schedule | Denominator | EM % | Lost % |
|---|---|---|---:|---:|---:|
| squad_qa | k_norm | early_drop | 2 | 50.0 | 50.0 |
| squad_qa | k_norm | fixed_256 | 2 | 0.0 | 100.0 |
| squad_qa | k_norm | fixed_448 | 2 | 50.0 | 50.0 |
| squad_qa | k_norm | fixed_512 | 2 | 50.0 | 50.0 |
| squad_qa | k_norm | late_drop | 2 | 0.0 | 100.0 |
| squad_qa | random | early_drop | 2 | 0.0 | 100.0 |
| squad_qa | random | fixed_256 | 2 | 0.0 | 100.0 |
| squad_qa | random | fixed_448 | 2 | 0.0 | 100.0 |
| squad_qa | random | fixed_512 | 2 | 50.0 | 50.0 |
| squad_qa | random | late_drop | 2 | 0.0 | 100.0 |
| squad_qa | rl:episode_random | early_drop | 2 | 33.3 | 66.7 |
| squad_qa | rl:episode_random | fixed_256 | 2 | 33.3 | 66.7 |
| squad_qa | rl:episode_random | fixed_448 | 2 | 50.0 | 50.0 |
| squad_qa | rl:episode_random | fixed_512 | 2 | 50.0 | 50.0 |
| squad_qa | rl:episode_random | late_drop | 2 | 33.3 | 66.7 |
| squad_qa | rl:fixed | early_drop | 2 | 33.3 | 66.7 |
| squad_qa | rl:fixed | fixed_256 | 2 | 33.3 | 66.7 |
| squad_qa | rl:fixed | fixed_448 | 2 | 66.7 | 33.3 |
| squad_qa | rl:fixed | fixed_512 | 2 | 66.7 | 33.3 |
| squad_qa | rl:fixed | late_drop | 2 | 33.3 | 66.7 |
| squad_qa | rl:shock | early_drop | 2 | 0.0 | 100.0 |
| squad_qa | rl:shock | fixed_256 | 2 | 0.0 | 100.0 |
| squad_qa | rl:shock | fixed_448 | 2 | 0.0 | 100.0 |
| squad_qa | rl:shock | fixed_512 | 2 | 16.7 | 83.3 |
| squad_qa | rl:shock | late_drop | 2 | 0.0 | 100.0 |
| squad_qa | sink_recent | early_drop | 2 | 0.0 | 100.0 |
| squad_qa | sink_recent | fixed_256 | 2 | 0.0 | 100.0 |
| squad_qa | sink_recent | fixed_448 | 2 | 0.0 | 100.0 |
| squad_qa | sink_recent | fixed_512 | 2 | 0.0 | 100.0 |
| squad_qa | sink_recent | late_drop | 2 | 0.0 | 100.0 |
| synthetic_code | k_norm | early_drop | 2 | 50.0 | 50.0 |
| synthetic_code | k_norm | fixed_256 | 2 | 50.0 | 50.0 |
| synthetic_code | k_norm | fixed_448 | 2 | 50.0 | 50.0 |
| synthetic_code | k_norm | fixed_512 | 2 | 50.0 | 50.0 |
| synthetic_code | k_norm | late_drop | 2 | 50.0 | 50.0 |
| synthetic_code | random | early_drop | 2 | 0.0 | 100.0 |
| synthetic_code | random | fixed_256 | 2 | 0.0 | 100.0 |
| synthetic_code | random | fixed_448 | 2 | 50.0 | 50.0 |
| synthetic_code | random | fixed_512 | 2 | 50.0 | 50.0 |
| synthetic_code | random | late_drop | 2 | 0.0 | 100.0 |
| synthetic_code | rl:episode_random | early_drop | 2 | 33.3 | 66.7 |
| synthetic_code | rl:episode_random | fixed_256 | 2 | 33.3 | 66.7 |
| synthetic_code | rl:episode_random | fixed_448 | 2 | 33.3 | 66.7 |
| synthetic_code | rl:episode_random | fixed_512 | 2 | 50.0 | 50.0 |
| synthetic_code | rl:episode_random | late_drop | 2 | 33.3 | 66.7 |
| synthetic_code | rl:fixed | early_drop | 2 | 50.0 | 50.0 |
| synthetic_code | rl:fixed | fixed_256 | 2 | 33.3 | 66.7 |
| synthetic_code | rl:fixed | fixed_448 | 2 | 33.3 | 66.7 |
| synthetic_code | rl:fixed | fixed_512 | 2 | 50.0 | 50.0 |
| synthetic_code | rl:fixed | late_drop | 2 | 33.3 | 66.7 |
| synthetic_code | rl:shock | early_drop | 2 | 50.0 | 50.0 |
| synthetic_code | rl:shock | fixed_256 | 2 | 16.7 | 83.3 |
| synthetic_code | rl:shock | fixed_448 | 2 | 16.7 | 83.3 |
| synthetic_code | rl:shock | fixed_512 | 2 | 50.0 | 50.0 |
| synthetic_code | rl:shock | late_drop | 2 | 16.7 | 83.3 |
| synthetic_code | sink_recent | early_drop | 2 | 50.0 | 50.0 |
| synthetic_code | sink_recent | fixed_256 | 2 | 0.0 | 100.0 |
| synthetic_code | sink_recent | fixed_448 | 2 | 0.0 | 100.0 |
| synthetic_code | sink_recent | fixed_512 | 2 | 50.0 | 50.0 |
| synthetic_code | sink_recent | late_drop | 2 | 0.0 | 100.0 |

## Natural QA by closed-book correctness

| Prompt | Method | Schedule | Closed-book correct | n | EM % |
|---|---|---|---|---:|---:|
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm | early_drop | 0 | 2 | 50.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm | early_drop | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm | fixed_256 | 0 | 2 | 0.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm | fixed_256 | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm | fixed_448 | 0 | 2 | 50.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm | fixed_448 | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm | fixed_512 | 0 | 2 | 50.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm | fixed_512 | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm | late_drop | 0 | 2 | 0.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | k_norm | late_drop | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | random | early_drop | 0 | 2 | 0.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | random | early_drop | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | random | fixed_256 | 0 | 2 | 0.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | random | fixed_256 | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | random | fixed_448 | 0 | 2 | 0.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | random | fixed_448 | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | random | fixed_512 | 0 | 2 | 50.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | random | fixed_512 | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | random | late_drop | 0 | 2 | 0.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | random | late_drop | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:episode_random | early_drop | 0 | 2 | 33.3 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:episode_random | early_drop | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:episode_random | fixed_256 | 0 | 2 | 33.3 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:episode_random | fixed_256 | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:episode_random | fixed_448 | 0 | 2 | 50.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:episode_random | fixed_448 | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:episode_random | fixed_512 | 0 | 2 | 50.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:episode_random | fixed_512 | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:episode_random | late_drop | 0 | 2 | 33.3 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:episode_random | late_drop | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:fixed | early_drop | 0 | 2 | 33.3 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:fixed | early_drop | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:fixed | fixed_256 | 0 | 2 | 33.3 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:fixed | fixed_256 | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:fixed | fixed_448 | 0 | 2 | 66.7 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:fixed | fixed_448 | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:fixed | fixed_512 | 0 | 2 | 66.7 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:fixed | fixed_512 | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:fixed | late_drop | 0 | 2 | 33.3 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:fixed | late_drop | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:shock | early_drop | 0 | 2 | 0.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:shock | early_drop | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:shock | fixed_256 | 0 | 2 | 0.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:shock | fixed_256 | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:shock | fixed_448 | 0 | 2 | 0.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:shock | fixed_448 | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:shock | fixed_512 | 0 | 2 | 16.7 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:shock | fixed_512 | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:shock | late_drop | 0 | 2 | 0.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | rl:shock | late_drop | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | sink_recent | early_drop | 0 | 2 | 0.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | sink_recent | early_drop | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | sink_recent | fixed_256 | 0 | 2 | 0.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | sink_recent | fixed_256 | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | sink_recent | fixed_448 | 0 | 2 | 0.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | sink_recent | fixed_448 | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | sink_recent | fixed_512 | 0 | 2 | 0.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | sink_recent | fixed_512 | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | sink_recent | late_drop | 0 | 2 | 0.0 |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | sink_recent | late_drop | 1 | 0 | – |
| `qa-closedbook-v1-qwen3-nonthinking-answercue` | full_cache | - | 0 | 2 | 100.0 |

## Strict vs pilot synthetic scorer

| Prompt | Cell | Rows |
|---|---|---:|
| `syn-v1-qwen3-nonthinking-codecue` | strict=0,pilot=0 | 79 |
| `syn-v1-qwen3-nonthinking-codecue` | strict=1,pilot=1 | 43 |

## K-norm score spread within eviction steps (last-layer key RMS)

| Task | Method | Steps | Median range | Median std | Median score | Median range / score |
|---|---|---:|---:|---:|---:|---:|
| squad_qa | k_norm | 376 | 0.1587 | 0.0442 | 3.1271 | 0.0507 |
| squad_qa | random | 376 | 0.3369 | 0.0965 | 3.0867 | 0.1069 |
| squad_qa | sink_recent | 376 | 0.3274 | 0.0930 | 3.0991 | 0.1069 |
| synthetic_code | k_norm | 376 | 0.3508 | 0.1007 | 3.2963 | 0.1064 |
| synthetic_code | random | 376 | 0.4037 | 0.0975 | 3.2748 | 0.1240 |
| synthetic_code | sink_recent | 376 | 0.1400 | 0.0376 | 3.2648 | 0.0425 |

## RL variation across policy seeds (per training setting)

Case-level intervals above use EM averaged over the seeds of a setting. This table shows the spread between seeds.

| Task | Setting | Schedule | Seeds | Mean EM % | SD (pp) | Min-max % |
|---|---|---|---:|---:|---:|---|
| squad_qa | rl:episode_random | early_drop | 3 | 33.3 | 28.9 | 0.0-50.0 |
| squad_qa | rl:episode_random | fixed_256 | 3 | 33.3 | 28.9 | 0.0-50.0 |
| squad_qa | rl:episode_random | fixed_448 | 3 | 50.0 | 50.0 | 0.0-100.0 |
| squad_qa | rl:episode_random | fixed_512 | 3 | 50.0 | 50.0 | 0.0-100.0 |
| squad_qa | rl:episode_random | late_drop | 3 | 33.3 | 28.9 | 0.0-50.0 |
| squad_qa | rl:fixed | early_drop | 3 | 33.3 | 28.9 | 0.0-50.0 |
| squad_qa | rl:fixed | fixed_256 | 3 | 33.3 | 28.9 | 0.0-50.0 |
| squad_qa | rl:fixed | fixed_448 | 3 | 66.7 | 57.7 | 0.0-100.0 |
| squad_qa | rl:fixed | fixed_512 | 3 | 66.7 | 57.7 | 0.0-100.0 |
| squad_qa | rl:fixed | late_drop | 3 | 33.3 | 28.9 | 0.0-50.0 |
| squad_qa | rl:shock | early_drop | 3 | 0.0 | 0.0 | 0.0-0.0 |
| squad_qa | rl:shock | fixed_256 | 3 | 0.0 | 0.0 | 0.0-0.0 |
| squad_qa | rl:shock | fixed_448 | 3 | 0.0 | 0.0 | 0.0-0.0 |
| squad_qa | rl:shock | fixed_512 | 3 | 16.7 | 28.9 | 0.0-50.0 |
| squad_qa | rl:shock | late_drop | 3 | 0.0 | 0.0 | 0.0-0.0 |
| synthetic_code | rl:episode_random | early_drop | 3 | 33.3 | 28.9 | 0.0-50.0 |
| synthetic_code | rl:episode_random | fixed_256 | 3 | 33.3 | 28.9 | 0.0-50.0 |
| synthetic_code | rl:episode_random | fixed_448 | 3 | 33.3 | 28.9 | 0.0-50.0 |
| synthetic_code | rl:episode_random | fixed_512 | 3 | 50.0 | 0.0 | 50.0-50.0 |
| synthetic_code | rl:episode_random | late_drop | 3 | 33.3 | 28.9 | 0.0-50.0 |
| synthetic_code | rl:fixed | early_drop | 3 | 50.0 | 0.0 | 50.0-50.0 |
| synthetic_code | rl:fixed | fixed_256 | 3 | 33.3 | 28.9 | 0.0-50.0 |
| synthetic_code | rl:fixed | fixed_448 | 3 | 33.3 | 28.9 | 0.0-50.0 |
| synthetic_code | rl:fixed | fixed_512 | 3 | 50.0 | 0.0 | 50.0-50.0 |
| synthetic_code | rl:fixed | late_drop | 3 | 33.3 | 28.9 | 0.0-50.0 |
| synthetic_code | rl:shock | early_drop | 3 | 50.0 | 0.0 | 50.0-50.0 |
| synthetic_code | rl:shock | fixed_256 | 3 | 16.7 | 28.9 | 0.0-50.0 |
| synthetic_code | rl:shock | fixed_448 | 3 | 16.7 | 28.9 | 0.0-50.0 |
| synthetic_code | rl:shock | fixed_512 | 3 | 50.0 | 0.0 | 50.0-50.0 |
| synthetic_code | rl:shock | late_drop | 3 | 16.7 | 28.9 | 0.0-50.0 |

| Task | Setting | Late - early per seed (pp) | Mean | SD |
|---|---|---|---:|---:|
| squad_qa | rl:episode_random | episode_random_seed7917 +0.0, episode_random_seed7918 +0.0, episode_random_seed7919 +0.0 | +0.0 | 0.0 |
| squad_qa | rl:fixed | fixed_seed7917 +0.0, fixed_seed7918 +0.0, fixed_seed7919 +0.0 | +0.0 | 0.0 |
| squad_qa | rl:shock | shock_seed7917 +0.0, shock_seed7918 +0.0, shock_seed7919 +0.0 | +0.0 | 0.0 |
| synthetic_code | rl:episode_random | episode_random_seed7917 +0.0, episode_random_seed7918 +0.0, episode_random_seed7919 +0.0 | +0.0 | 0.0 |
| synthetic_code | rl:fixed | fixed_seed7917 +0.0, fixed_seed7918 +0.0, fixed_seed7919 -50.0 | -16.7 | 28.9 |
| synthetic_code | rl:shock | shock_seed7917 -50.0, shock_seed7918 -50.0, shock_seed7919 +0.0 | -33.3 | 28.9 |

## Runtime per episode (ms)

| Task | Method | Episodes | Mean total | p95 total | Mean selection | Mean compaction |
|---|---|---:|---:|---:|---:|---:|
| squad_qa | closed_book | 2 | 288 | 434 | 0.0 | 0.0 |
| squad_qa | full_cache | 2 | 587 | 632 | 0.0 | 0.0 |
| squad_qa | k_norm | 10 | 678 | 796 | 12.1 | 9.8 |
| squad_qa | random | 10 | 689 | 888 | 11.8 | 9.5 |
| squad_qa | rl:episode_random | 30 | 708 | 942 | 23.5 | 9.6 |
| squad_qa | rl:fixed | 30 | 692 | 853 | 24.5 | 10.1 |
| squad_qa | rl:shock | 30 | 700 | 844 | 23.6 | 10.1 |
| squad_qa | sink_recent | 10 | 636 | 708 | 12.0 | 10.0 |
| synthetic_code | full_cache | 2 | 2087 | 3301 | 0.0 | 0.0 |
| synthetic_code | k_norm | 10 | 767 | 859 | 13.2 | 11.2 |
| synthetic_code | random | 10 | 745 | 818 | 13.0 | 10.3 |
| synthetic_code | rl:episode_random | 30 | 778 | 857 | 24.9 | 10.3 |
| synthetic_code | rl:fixed | 30 | 774 | 877 | 25.9 | 10.5 |
| synthetic_code | rl:shock | 30 | 814 | 904 | 32.6 | 11.3 |
| synthetic_code | sink_recent | 10 | 932 | 1695 | 65.7 | 17.4 |
