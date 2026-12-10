# T3 v3 report (final)

Analysis spec `sha256:47a168f6ca3dfb30be340161244b0ac5d4ce8d90421d641d98193ec442931883`; 20544 rows, audit: complete, unique, scored, BF16 runs and checkpoints.

Exact match in %, seed-averaged within each case; `±` is the SD across policy seeds. References are listed apart and never ranked.

## Task P (`synthetic_priority`)

| Method | fixed_256 | fixed_448 | fixed_512 | early_drop | late_drop | cases |
|---|---:|---:|---:|---:|---:|---:|
| `k_norm` | 17.7 | 40.6 | 43.8 | 40.6 | 29.2 | 96 |
| `position_prior` | 27.1 | 46.9 | 53.1 | 49.0 | 36.5 | 96 |
| `random` (baseline) | 25.0 | 43.8 | 49.0 | 39.6 | 29.2 | 96 |
| `sink_recent` | 22.9 | 38.5 | 44.8 | 44.8 | 36.5 | 96 |
| `rl:ablation:shock` | 76.7 ±4.8 | 92.7 ±1.0 | 94.8 ±1.0 | 93.8 ±1.0 | 78.1 ±3.6 | 96 |
| `rl:control:fixed` | 10.4 ±4.2 | 19.4 ±2.4 | 27.4 ±2.2 | 27.1 ±5.8 | 24.7 ±4.8 | 96 |
| `rl:main:episode_random` | 73.3 ±9.9 | 88.9 ±5.7 | 91.3 ±8.9 | 88.2 ±6.8 | 82.3 ±6.3 | 96 |
| `rl:main:fixed` | 72.2 ±9.6 | 87.5 ±8.9 | 89.6 ±9.9 | 88.5 ±9.5 | 77.4 ±8.1 | 96 |
| `rl:main:shock` | 73.3 ±6.9 | 87.2 ±8.5 | 86.8 ±9.7 | 86.5 ±8.3 | 79.5 ±2.6 | 96 |
| `untrained:main:shock` | 28.8 ±12.6 | 45.1 ±22.1 | 50.0 ±21.7 | 48.6 ±20.5 | 40.6 ±11.8 | 96 |

References: `full_cache` 97.9; `oracle` fixed_256 99.0, fixed_448 100.0, fixed_512 100.0, early_drop 100.0, late_drop 99.0

## Task U (`synthetic_code`)

| Method | fixed_256 | fixed_448 | fixed_512 | early_drop | late_drop | cases |
|---|---:|---:|---:|---:|---:|---:|
| `k_norm` | 13.5 | 24.0 | 28.1 | 45.8 | 37.5 | 96 |
| `position_prior` | 28.1 | 43.8 | 55.2 | 55.2 | 44.8 | 96 |
| `random` | 18.8 | 36.5 | 54.2 | 56.2 | 44.8 | 96 |
| `sink_recent` (baseline) | 33.3 | 64.6 | 74.0 | 75.0 | 53.1 | 96 |
| `rl:control:fixed` | 28.5 ±1.6 | 49.3 ±1.6 | 58.3 ±3.1 | 62.5 ±5.4 | 47.2 ±2.6 | 96 |

References: `full_cache` 100.0

## SQuAD (`squad_qa`)

| Method | fixed_256 | fixed_448 | fixed_512 | early_drop | late_drop | cases |
|---|---:|---:|---:|---:|---:|---:|
| `k_norm` | 27.1 | 41.7 | 47.9 | 53.1 | 52.1 | 96 |
| `random` | 25.0 | 41.7 | 42.7 | 37.5 | 36.5 | 96 |
| `sink_recent` | 28.1 | 35.4 | 42.7 | 40.6 | 32.3 | 96 |
| `rl:main:episode_random` | 12.8 ±3.2 | 22.2 ±4.7 | 26.7 ±4.3 | 31.2 ±7.5 | 31.9 ±0.6 | 96 |
| `rl:main:fixed` | 14.6 ±1.0 | 21.2 ±4.2 | 25.3 ±6.4 | 31.2 ±5.5 | 32.3 ±3.1 | 96 |
| `rl:main:shock` | 10.4 ±1.8 | 22.2 ±6.8 | 28.1 ±6.3 | 30.9 ±7.4 | 31.6 ±0.6 | 96 |

References: `full_cache` 80.2; `closed_book` 13.5

## Mechanistic family (Holm-corrected, α = 0.05)

| Contrast | a − b, pp [95% CI] | p | p (Holm) | reject |
|---|---:|---:|---:|---|
| primary: Task P shock policy vs validation-selected baseline<br>`rl:main:shock` − `random` | +48.6 [+41.0, +55.9] | 0.0000 | 0.0000 | yes |
| learning: shock policy vs its untrained initialization<br>`rl:main:shock` − `untrained:main:shock` | +38.4 [+33.7, +42.9] | 0.0000 | 0.0000 | yes |
| content features: shock policy vs content-ablated shock policy<br>`rl:main:shock` − `rl:ablation:shock` | -3.0 [-9.0, +3.3] | 0.3246 | 0.3246 | no |

## Secondary contrasts (descriptive, not corrected)

| Contrast | a − b, pp [95% CI] | p |
|---|---:|---:|
| fixed-regime policy vs baseline<br>`rl:main:fixed` − `random` | +48.6 [+41.5, +55.6] | 0.0000 |
| episode_random policy vs baseline<br>`rl:main:episode_random` − `random` | +50.9 [+43.1, +58.3] | 0.0000 |

## Task U equivalence (±5 pp)

| Contrast | a − b, pp [95% CI] | verdict |
|---|---:|---|
| `rl:control:fixed` − `sink_recent` | -9.2 [-15.5, -3.3] | different |

## Budget-matched schedule contrasts

| Task | Method | Comparison | pp [95% CI] | p |
|---|---|---|---:|---:|
| SQuAD | `k_norm` | early_drop - late_drop | +1.0 [-8.3, +10.4] | 0.9076 |
| SQuAD | `k_norm` | early_drop - fixed_448 | +11.5 [+4.2, +18.8] | 0.0010 |
| SQuAD | `k_norm` | late_drop - fixed_448 | +10.4 [+0.0, +19.8] | 0.0572 |
| SQuAD | `random` | early_drop - late_drop | +1.0 [-8.3, +9.4] | 0.9178 |
| SQuAD | `random` | early_drop - fixed_448 | -4.2 [-13.5, +4.2] | 0.4188 |
| SQuAD | `random` | late_drop - fixed_448 | -5.2 [-14.6, +5.2] | 0.3564 |
| SQuAD | `rl:main:episode_random` | early_drop - late_drop | -0.7 [-8.7, +7.3] | 0.8214 |
| SQuAD | `rl:main:episode_random` | early_drop - fixed_448 | +9.0 [+2.4, +15.6] | 0.0062 |
| SQuAD | `rl:main:episode_random` | late_drop - fixed_448 | +9.7 [+3.1, +16.3] | 0.0026 |
| SQuAD | `rl:main:fixed` | early_drop - late_drop | -1.0 [-7.3, +4.9] | 0.7164 |
| SQuAD | `rl:main:fixed` | early_drop - fixed_448 | +10.1 [+4.9, +15.3] | 0.0002 |
| SQuAD | `rl:main:fixed` | late_drop - fixed_448 | +11.1 [+4.2, +18.1] | 0.0008 |
| SQuAD | `rl:main:shock` | early_drop - late_drop | -0.7 [-6.3, +4.9] | 0.7484 |
| SQuAD | `rl:main:shock` | early_drop - fixed_448 | +8.7 [+2.4, +15.6] | 0.0052 |
| SQuAD | `rl:main:shock` | late_drop - fixed_448 | +9.4 [+2.8, +16.0] | 0.0034 |
| SQuAD | `sink_recent` | early_drop - late_drop | +8.3 [+2.1, +14.6] | 0.0106 |
| SQuAD | `sink_recent` | early_drop - fixed_448 | +5.2 [+0.0, +11.5] | 0.0870 |
| SQuAD | `sink_recent` | late_drop - fixed_448 | -3.1 [-8.3, +2.1] | 0.3112 |
| Task U | `k_norm` | early_drop - late_drop | +8.3 [-1.0, +18.8] | 0.1168 |
| Task U | `k_norm` | early_drop - fixed_448 | +21.9 [+12.5, +30.2] | 0.0000 |
| Task U | `k_norm` | late_drop - fixed_448 | +13.5 [+6.2, +20.8] | 0.0006 |
| Task U | `position_prior` | early_drop - late_drop | +10.4 [+1.0, +19.8] | 0.0430 |
| Task U | `position_prior` | early_drop - fixed_448 | +11.5 [+6.2, +16.7] | 0.0000 |
| Task U | `position_prior` | late_drop - fixed_448 | +1.0 [-7.3, +9.4] | 0.9050 |
| Task U | `random` | early_drop - late_drop | +11.5 [+1.0, +21.9] | 0.0454 |
| Task U | `random` | early_drop - fixed_448 | +19.8 [+9.4, +30.2] | 0.0002 |
| Task U | `random` | late_drop - fixed_448 | +8.3 [-1.0, +17.7] | 0.1094 |
| Task U | `rl:control:fixed` | early_drop - late_drop | +15.3 [+9.4, +21.2] | 0.0000 |
| Task U | `rl:control:fixed` | early_drop - fixed_448 | +13.2 [+8.3, +18.4] | 0.0000 |
| Task U | `rl:control:fixed` | late_drop - fixed_448 | -2.1 [-6.9, +2.8] | 0.4510 |
| Task U | `sink_recent` | early_drop - late_drop | +21.9 [+14.6, +30.2] | 0.0000 |
| Task U | `sink_recent` | early_drop - fixed_448 | +10.4 [+5.2, +16.7] | 0.0000 |
| Task U | `sink_recent` | late_drop - fixed_448 | -11.5 [-16.7, -6.2] | 0.0000 |
| Task P | `k_norm` | early_drop - late_drop | +11.5 [+1.0, +21.9] | 0.0436 |
| Task P | `k_norm` | early_drop - fixed_448 | +0.0 [-9.4, +9.4] | 1.0000 |
| Task P | `k_norm` | late_drop - fixed_448 | -11.5 [-19.8, -2.1] | 0.0162 |
| Task P | `oracle` | early_drop - late_drop | +1.0 [+0.0, +3.1] | 0.7240 |
| Task P | `oracle` | early_drop - fixed_448 | +0.0 [+0.0, +0.0] | 1.0000 |
| Task P | `oracle` | late_drop - fixed_448 | -1.0 [-3.1, +0.0] | 0.7240 |
| Task P | `position_prior` | early_drop - late_drop | +12.5 [+4.2, +20.8] | 0.0058 |
| Task P | `position_prior` | early_drop - fixed_448 | +2.1 [-4.2, +8.3] | 0.6292 |
| Task P | `position_prior` | late_drop - fixed_448 | -10.4 [-19.8, -1.0] | 0.0398 |
| Task P | `random` | early_drop - late_drop | +10.4 [+1.0, +19.8] | 0.0336 |
| Task P | `random` | early_drop - fixed_448 | -4.2 [-15.6, +7.3] | 0.5498 |
| Task P | `random` | late_drop - fixed_448 | -14.6 [-26.0, -3.1] | 0.0142 |
| Task P | `rl:ablation:shock` | early_drop - late_drop | +15.6 [+10.4, +21.2] | 0.0000 |
| Task P | `rl:ablation:shock` | early_drop - fixed_448 | +1.0 [-3.5, +5.6] | 0.6682 |
| Task P | `rl:ablation:shock` | late_drop - fixed_448 | -14.6 [-20.1, -9.0] | 0.0000 |
| Task P | `rl:control:fixed` | early_drop - late_drop | +2.4 [-4.2, +9.0] | 0.5156 |
| Task P | `rl:control:fixed` | early_drop - fixed_448 | +7.6 [+1.4, +13.9] | 0.0178 |
| Task P | `rl:control:fixed` | late_drop - fixed_448 | +5.2 [-1.7, +12.2] | 0.1206 |
| Task P | `rl:main:episode_random` | early_drop - late_drop | +5.9 [+0.7, +11.1] | 0.0268 |
| Task P | `rl:main:episode_random` | early_drop - fixed_448 | -0.7 [-4.9, +3.1] | 0.7988 |
| Task P | `rl:main:episode_random` | late_drop - fixed_448 | -6.6 [-11.5, -2.1] | 0.0052 |
| Task P | `rl:main:fixed` | early_drop - late_drop | +11.1 [+6.6, +16.0] | 0.0000 |
| Task P | `rl:main:fixed` | early_drop - fixed_448 | +1.0 [-3.1, +5.2] | 0.6644 |
| Task P | `rl:main:fixed` | late_drop - fixed_448 | -10.1 [-15.6, -4.5] | 0.0004 |
| Task P | `rl:main:shock` | early_drop - late_drop | +6.9 [+2.8, +11.5] | 0.0014 |
| Task P | `rl:main:shock` | early_drop - fixed_448 | -0.7 [-4.5, +3.1] | 0.7850 |
| Task P | `rl:main:shock` | late_drop - fixed_448 | -7.6 [-12.2, -3.5] | 0.0004 |
| Task P | `sink_recent` | early_drop - late_drop | +8.3 [+4.2, +13.5] | 0.0000 |
| Task P | `sink_recent` | early_drop - fixed_448 | +6.2 [+2.1, +11.5] | 0.0028 |
| Task P | `sink_recent` | late_drop - fixed_448 | -2.1 [-5.2, +0.0] | 0.2618 |
| Task P | `untrained:main:shock` | early_drop - late_drop | +8.0 [+3.1, +12.8] | 0.0016 |
| Task P | `untrained:main:shock` | early_drop - fixed_448 | +3.5 [-2.1, +9.4] | 0.2158 |
| Task P | `untrained:main:shock` | late_drop - fixed_448 | -4.5 [-11.5, +2.4] | 0.2268 |

## Residency

Nominal prefix budget and actual residency are reported separately.

| Task | Method | Schedule | nominal budget | resident prefix tokens | resident tokens at query |
|---|---|---|---|---:|---:|
| SQuAD | `k_norm` | early_drop | 458752 | 316.0 | 512.0 |
| SQuAD | `k_norm` | fixed_256 | 262144 | 232.0 | 256.0 |
| SQuAD | `k_norm` | fixed_448 | 458752 | 364.0 | 448.0 |
| SQuAD | `k_norm` | fixed_512 | 524288 | 400.0 | 512.0 |
| SQuAD | `k_norm` | late_drop | 458752 | 316.0 | 384.0 |
| SQuAD | `random` | early_drop | 458752 | 316.0 | 512.0 |
| SQuAD | `random` | fixed_256 | 262144 | 232.0 | 256.0 |
| SQuAD | `random` | fixed_448 | 458752 | 364.0 | 448.0 |
| SQuAD | `random` | fixed_512 | 524288 | 400.0 | 512.0 |
| SQuAD | `random` | late_drop | 458752 | 316.0 | 384.0 |
| SQuAD | `rl:main:episode_random` | early_drop | 458752 | 316.0 | 512.0 |
| SQuAD | `rl:main:episode_random` | fixed_256 | 262144 | 232.0 | 256.0 |
| SQuAD | `rl:main:episode_random` | fixed_448 | 458752 | 364.0 | 448.0 |
| SQuAD | `rl:main:episode_random` | fixed_512 | 524288 | 400.0 | 512.0 |
| SQuAD | `rl:main:episode_random` | late_drop | 458752 | 316.0 | 384.0 |
| SQuAD | `rl:main:fixed` | early_drop | 458752 | 316.0 | 512.0 |
| SQuAD | `rl:main:fixed` | fixed_256 | 262144 | 232.0 | 256.0 |
| SQuAD | `rl:main:fixed` | fixed_448 | 458752 | 364.0 | 448.0 |
| SQuAD | `rl:main:fixed` | fixed_512 | 524288 | 400.0 | 512.0 |
| SQuAD | `rl:main:fixed` | late_drop | 458752 | 316.0 | 384.0 |
| SQuAD | `rl:main:shock` | early_drop | 458752 | 316.0 | 512.0 |
| SQuAD | `rl:main:shock` | fixed_256 | 262144 | 232.0 | 256.0 |
| SQuAD | `rl:main:shock` | fixed_448 | 458752 | 364.0 | 448.0 |
| SQuAD | `rl:main:shock` | fixed_512 | 524288 | 400.0 | 512.0 |
| SQuAD | `rl:main:shock` | late_drop | 458752 | 316.0 | 384.0 |
| SQuAD | `sink_recent` | early_drop | 458752 | 316.0 | 512.0 |
| SQuAD | `sink_recent` | fixed_256 | 262144 | 232.0 | 256.0 |
| SQuAD | `sink_recent` | fixed_448 | 458752 | 364.0 | 448.0 |
| SQuAD | `sink_recent` | fixed_512 | 524288 | 400.0 | 512.0 |
| SQuAD | `sink_recent` | late_drop | 458752 | 316.0 | 384.0 |
| Task U | `k_norm` | early_drop | 458752 | 316.0 | 512.0 |
| Task U | `k_norm` | fixed_256 | 262144 | 232.0 | 256.0 |
| Task U | `k_norm` | fixed_448 | 458752 | 364.0 | 448.0 |
| Task U | `k_norm` | fixed_512 | 524288 | 400.0 | 512.0 |
| Task U | `k_norm` | late_drop | 458752 | 316.0 | 384.0 |
| Task U | `position_prior` | early_drop | 458752 | 316.0 | 512.0 |
| Task U | `position_prior` | fixed_256 | 262144 | 232.0 | 256.0 |
| Task U | `position_prior` | fixed_448 | 458752 | 364.0 | 448.0 |
| Task U | `position_prior` | fixed_512 | 524288 | 400.0 | 512.0 |
| Task U | `position_prior` | late_drop | 458752 | 316.0 | 384.0 |
| Task U | `random` | early_drop | 458752 | 316.0 | 512.0 |
| Task U | `random` | fixed_256 | 262144 | 232.0 | 256.0 |
| Task U | `random` | fixed_448 | 458752 | 364.0 | 448.0 |
| Task U | `random` | fixed_512 | 524288 | 400.0 | 512.0 |
| Task U | `random` | late_drop | 458752 | 316.0 | 384.0 |
| Task U | `rl:control:fixed` | early_drop | 458752 | 316.0 | 512.0 |
| Task U | `rl:control:fixed` | fixed_256 | 262144 | 232.0 | 256.0 |
| Task U | `rl:control:fixed` | fixed_448 | 458752 | 364.0 | 448.0 |
| Task U | `rl:control:fixed` | fixed_512 | 524288 | 400.0 | 512.0 |
| Task U | `rl:control:fixed` | late_drop | 458752 | 316.0 | 384.0 |
| Task U | `sink_recent` | early_drop | 458752 | 316.0 | 512.0 |
| Task U | `sink_recent` | fixed_256 | 262144 | 232.0 | 256.0 |
| Task U | `sink_recent` | fixed_448 | 458752 | 364.0 | 448.0 |
| Task U | `sink_recent` | fixed_512 | 524288 | 400.0 | 512.0 |
| Task U | `sink_recent` | late_drop | 458752 | 316.0 | 384.0 |
| Task P | `k_norm` | early_drop | 458752 | 316.0 | 512.0 |
| Task P | `k_norm` | fixed_256 | 262144 | 232.0 | 256.0 |
| Task P | `k_norm` | fixed_448 | 458752 | 364.0 | 448.0 |
| Task P | `k_norm` | fixed_512 | 524288 | 400.0 | 512.0 |
| Task P | `k_norm` | late_drop | 458752 | 316.0 | 384.0 |
| Task P | `oracle` | early_drop | 458752 | 316.0 | 512.0 |
| Task P | `oracle` | fixed_256 | 262144 | 232.0 | 256.0 |
| Task P | `oracle` | fixed_448 | 458752 | 364.0 | 448.0 |
| Task P | `oracle` | fixed_512 | 524288 | 400.0 | 512.0 |
| Task P | `oracle` | late_drop | 458752 | 316.0 | 384.0 |
| Task P | `position_prior` | early_drop | 458752 | 316.0 | 512.0 |
| Task P | `position_prior` | fixed_256 | 262144 | 232.0 | 256.0 |
| Task P | `position_prior` | fixed_448 | 458752 | 364.0 | 448.0 |
| Task P | `position_prior` | fixed_512 | 524288 | 400.0 | 512.0 |
| Task P | `position_prior` | late_drop | 458752 | 316.0 | 384.0 |
| Task P | `random` | early_drop | 458752 | 316.0 | 512.0 |
| Task P | `random` | fixed_256 | 262144 | 232.0 | 256.0 |
| Task P | `random` | fixed_448 | 458752 | 364.0 | 448.0 |
| Task P | `random` | fixed_512 | 524288 | 400.0 | 512.0 |
| Task P | `random` | late_drop | 458752 | 316.0 | 384.0 |
| Task P | `rl:ablation:shock` | early_drop | 458752 | 316.0 | 512.0 |
| Task P | `rl:ablation:shock` | fixed_256 | 262144 | 232.0 | 256.0 |
| Task P | `rl:ablation:shock` | fixed_448 | 458752 | 364.0 | 448.0 |
| Task P | `rl:ablation:shock` | fixed_512 | 524288 | 400.0 | 512.0 |
| Task P | `rl:ablation:shock` | late_drop | 458752 | 316.0 | 384.0 |
| Task P | `rl:control:fixed` | early_drop | 458752 | 316.0 | 512.0 |
| Task P | `rl:control:fixed` | fixed_256 | 262144 | 232.0 | 256.0 |
| Task P | `rl:control:fixed` | fixed_448 | 458752 | 364.0 | 448.0 |
| Task P | `rl:control:fixed` | fixed_512 | 524288 | 400.0 | 512.0 |
| Task P | `rl:control:fixed` | late_drop | 458752 | 316.0 | 384.0 |
| Task P | `rl:main:episode_random` | early_drop | 458752 | 316.0 | 512.0 |
| Task P | `rl:main:episode_random` | fixed_256 | 262144 | 232.0 | 256.0 |
| Task P | `rl:main:episode_random` | fixed_448 | 458752 | 364.0 | 448.0 |
| Task P | `rl:main:episode_random` | fixed_512 | 524288 | 400.0 | 512.0 |
| Task P | `rl:main:episode_random` | late_drop | 458752 | 316.0 | 384.0 |
| Task P | `rl:main:fixed` | early_drop | 458752 | 316.0 | 512.0 |
| Task P | `rl:main:fixed` | fixed_256 | 262144 | 232.0 | 256.0 |
| Task P | `rl:main:fixed` | fixed_448 | 458752 | 364.0 | 448.0 |
| Task P | `rl:main:fixed` | fixed_512 | 524288 | 400.0 | 512.0 |
| Task P | `rl:main:fixed` | late_drop | 458752 | 316.0 | 384.0 |
| Task P | `rl:main:shock` | early_drop | 458752 | 316.0 | 512.0 |
| Task P | `rl:main:shock` | fixed_256 | 262144 | 232.0 | 256.0 |
| Task P | `rl:main:shock` | fixed_448 | 458752 | 364.0 | 448.0 |
| Task P | `rl:main:shock` | fixed_512 | 524288 | 400.0 | 512.0 |
| Task P | `rl:main:shock` | late_drop | 458752 | 316.0 | 384.0 |
| Task P | `sink_recent` | early_drop | 458752 | 316.0 | 512.0 |
| Task P | `sink_recent` | fixed_256 | 262144 | 232.0 | 256.0 |
| Task P | `sink_recent` | fixed_448 | 458752 | 364.0 | 448.0 |
| Task P | `sink_recent` | fixed_512 | 524288 | 400.0 | 512.0 |
| Task P | `sink_recent` | late_drop | 458752 | 316.0 | 384.0 |
| Task P | `untrained:main:shock` | early_drop | 458752 | 316.0 | 512.0 |
| Task P | `untrained:main:shock` | fixed_256 | 262144 | 232.0 | 256.0 |
| Task P | `untrained:main:shock` | fixed_448 | 458752 | 364.0 | 448.0 |
| Task P | `untrained:main:shock` | fixed_512 | 524288 | 400.0 | 512.0 |
| Task P | `untrained:main:shock` | late_drop | 458752 | 316.0 | 384.0 |

Seeds are averaged within each case before resampling; intervals are conditional on these seeds. Secondary contrasts are descriptive and not multiplicity-corrected.
