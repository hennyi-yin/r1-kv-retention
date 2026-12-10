# T3 final evaluation results · 2026-12-09

This document covers B3 (integrity re-audit) and B4a (T3 analysis) of the three-day plan. It analyses the final evaluation that T1 executed and delivered in #17.

- **Code:** merged `main` `efdf909`, which contains the runner (#13), the final plan (#15) and the report (#16).
- **Spec:** every test, baseline and schedule comes from the frozen `artifacts/t3_v3/analysis_spec.json`, locked by T2 on 2026-12-06 before final.
- **Choices:** nothing was selected after the final split was opened.
- **Evidence:** `artifacts/t3_v3/final/`, with every hash in `provenance.json`.

## 1. Integrity (B3)

| Check | Result |
|---|---|
| Plan | `plan_id` `sha256:df0337f7…`, `matrix_hash` `sha256:3e403efd…`: 20,544 jobs, the committed #15 plan, unchanged |
| Re-scoring | T1's raw predictions (`final-raw.zip`, 12 shards) re-scored from merged main give 20,544 scored rows, **byte-identical** to T1's `scored.jsonl` (`sha256:a679ed69…`) |
| Strict coverage (`t3_v3_run.py check`) | pass: missing 0, duplicate 0, policy cells missing seeds 0. Every other failure type is also 0, including unscored, stale plan, outside plan, wrong checkpoint, wrong model assets, non-BF16 and pilot in final |
| Analysis audit | complete, unique, scored, BF16 runs and checkpoints; 12 shard run configs, all BF16 |
| Rows | all `split: final`, all with this `plan_id`, no pilot stand-ins; every policy cell has its 3 seeds |
| Scope | 96 cases per task. P/U strata are first/middle/last 32 each; SQuAD has 24 article clusters |

## 2. Main results

Exact match (%), seed-averaged within each case. `±` is the SD across the three policy seeds. The full tables (all schedules, residency, budget-matched contrasts) are in [`report/tables.md`](../artifacts/t3_v3/final/report/tables.md).

| Task | Method | early_drop | late_drop | fixed_448 |
|---|---|---:|---:|---:|
| Task P | `rl:main:shock` | 86.5 ±8.3 | 79.5 ±2.6 | 87.2 ±8.5 |
| Task P | `rl:main:fixed` | 88.5 ±9.5 | 77.4 ±8.1 | 87.5 ±8.9 |
| Task P | `rl:main:episode_random` | 88.2 ±6.8 | 82.3 ±6.3 | 88.9 ±5.7 |
| Task P | `rl:ablation:shock` | 93.8 ±1.0 | 78.1 ±3.6 | 92.7 ±1.0 |
| Task P | `untrained:main:shock` | 48.6 ±20.5 | 40.6 ±11.8 | 45.1 ±22.1 |
| Task P | `random` (validation-selected baseline) | 39.6 | 29.2 | 43.8 |
| Task P | best other heuristic (`position_prior`) | 49.0 | 36.5 | 46.9 |
| Task P | full cache (reference) | 97.9 | | |
| Task U | `rl:control:fixed` | 62.5 ±5.4 | 47.2 ±2.6 | 49.3 ±1.6 |
| Task U | `sink_recent` (validation-selected baseline) | 75.0 | 53.1 | 64.6 |
| Task U | full cache (reference) | 100.0 | | |
| SQuAD | `rl:main:shock` | 30.9 ±7.4 | 31.6 ±0.6 | 22.2 ±6.8 |
| SQuAD | `k_norm` | 53.1 | 52.1 | 41.7 |
| SQuAD | `random` | 37.5 | 36.5 | 41.7 |
| SQuAD | full cache / closed book (references) | 80.2 / 13.5 | | |

![Task P](../artifacts/t3_v3/final/report/em_by_schedule_synthetic_priority.png)

## 3. Declared tests

Each test is a paired 95% bootstrap over cases (10,000 resamples, seed 20261124). Each case's difference is the mean of its early_drop and late_drop differences. Synthetic tasks resample within position strata. p is the declared two-sided empirical bootstrap estimate, 2 × min(tail counts) / 10,000, then Holm-adjusted. **An estimate of 0** means that 0 of 10,000 resamples fell in the opposite tail (difference ≤ 0). This is the finite Monte Carlo resolution (the smallest positive unadjusted estimate is 0.0002): it is neither an exact zero nor an upper bound on p. The generated tables and figure print it as 0.0000 or 0.000.

| Family | Contrast | a − b, pp [95% CI] | p (Holm) | Outcome |
|---|---|---:|---:|---|
| Holm (primary) | `rl:main:shock` − `random`, Task P | +48.6 [+41.0, +55.9] | estimate 0 (0/10,000 opposite-tail) | **reject H0**: the trained shock policy beats the validation-selected baseline |
| Holm (learning) | `rl:main:shock` − `untrained:main:shock`, Task P | +38.4 [+33.7, +42.9] | estimate 0 (0/10,000 opposite-tail) | **reject H0**: training, not the architecture or initialization, produces the gain |
| Holm (content features) | `rl:main:shock` − `rl:ablation:shock`, Task P | −3.0 [−9.0, +3.3] | 0.325 | **not rejected**: no evidence that the projection (content) features help |
| Secondary | `rl:main:fixed` − `random` | +48.6 [+41.5, +55.6] | descriptive | |
| Secondary | `rl:main:episode_random` − `random` | +50.9 [+43.1, +58.3] | descriptive | |
| Task U equivalence (±5 pp) | `rl:control:fixed` − `sink_recent` | −9.2 [−15.5, −3.3] | — | **worse; equivalence not established**: the interval lies below 0 but is not wholly within ±5 pp. It crosses −5 pp, so a deficit larger than 5 pp is not established either. The generated verdict `different` means only that the interval excludes 0 |

![Declared contrasts](../artifacts/t3_v3/final/report/contrasts.png)

## 4. Mechanism: evidence retention (descriptive)

Source: [`failure_analysis.md`](../artifacts/t3_v3/final/failure_analysis.md). These numbers are descriptive, not tests. Early and late drop are pooled, and policy rows pool their seeds.

**Synthetic tasks.** Correctness is almost entirely a question of whether the gold evidence span stays resident.
- When the evidence is evicted, exact match is 0 for every method.
- When it is retained, exact match is 99–100% on Task P and 69–93% on Task U.

**Task P.** The trained policies keep the evidence in 83–86% of episodes (`rl:ablation:shock` 85.9%). The heuristics keep it in 34–43%, and the untrained initialization in 45%. That retention gap is the primary effect.

**Task U.** The control policy retains the evidence about as often as `sink_recent` (68.1% vs 69.3%) but answers less often when it does (80.6% vs 92.5%). Its deficit is therefore not only eviction: in the sampled examples, it returns a neighbouring record's code while the gold span is still resident.

**SQuAD.** The Task P policies keep the answer span in only 31–34% of episodes, against `k_norm` 54.7% and `random` 41.7%. When the span is kept, they answer at a similar but slightly lower rate (72–74% vs 73–85%). The policies do not transfer from Task P's record structure to natural QA.

**Sampled failure examples.** There are 89 examples: a seeded hash sample per contrast, category and stratum. Each is classified from recorded fields only:

| Type | Examples |
|---|---:|
| `evidence_evicted` | 83 |
| `full_cache_also_wrong` | 3 (one hard case, `synp-v3-53052`) |
| `evidence_kept_wrong_answer` | 2 (Task U) |
| `format_or_truncation` | 1 (Task U) |

## 5. Interpretation and limits

- **Supported:**
  - On Task P, RL-trained retention policies beat the strongest validation-selected non-learned baseline by about 49 pp under budget-matched early and late drops.
  - The gain comes from training (+38 pp over the identical untrained initialization).
  - All three training regimes reach similar accuracy.
- **Not supported:**
  - A benefit of the projection (content) features. No difference from the content-ablated policy was detected (−3.0 pp [−9.0, +3.3]).
  - The ablation only masks the projection features: it is not a content-free control, and the policies may rely on positional or structural cues. A negative result here does not show that content is irrelevant.
- **Task U:**
  - The Task-U-trained control policy is worse than `sink_recent` (−9.2 pp), and the pre-registered "similar" claim is not established.
  - This is reported as a negative result.
- **Transfer:**
  - On SQuAD the Task P policies fall below every heuristic and, at the tightest schedule (fixed_256), to about the closed-book level.
  - The Task-U-trained control policy evaluated on Task P is also weak (10–27%).
  - The learned policies are task-specific.
- **Late drop:**
  - It is harder than early drop for almost every method (budget-matched contrasts in `tables.md`).
  - The shock policy's early-minus-late gap (+6.9 pp) is smaller than the fixed-regime policy's (+11.1 pp). This is descriptive and not tested.
- **Uncertainty:**
  - Intervals are conditional on the three training seeds; seeds are averaged within each case before resampling.
  - The untrained initializations vary widely across seeds (SD up to 22 pp).
  - Secondary and budget-matched contrasts are not multiplicity-corrected.

## 6. Reproduce

From merged main, with T1's release `t1-v31-delivery-20261209` and the final split materialized:

```bash
python scripts/t3_taskp.py materialize-final; python scripts/t3_tasku.py materialize-final; python scripts/t3_run.py materialize-final
# B3: re-score the raw shards, then strict coverage
python scripts/t3_v3_run.py score --plan artifacts/t3_v3/final_plan.json \
    --results <final-raw>/results/t1_final_v31_20261208/shard_*/results.jsonl --output scored.jsonl
python scripts/t3_v3_run.py check --plan artifacts/t3_v3/final_plan.json --scored scored.jsonl \
    --run-configs <final-scored>/results/t1_final_v31_20261208/shard_*
# B4a
python scripts/t3_v3_analysis.py --scored scored.jsonl \
    --run-configs <final-scored>/results/t1_final_v31_20261208/shard_* --output artifacts/t3_v3/final/analysis.json
python scripts/t3_v3_report.py --scope final --summary artifacts/t3_v3/final/analysis.json --scored scored.jsonl \
    --labels data/t3_final/{synp-v3-qwen3-nonthinking-code-cue,qwen3-nonthinking-prefix-v2-code-cue,qa-v1-qwen3-nonthinking-answercue}/labels.jsonl.gz \
    --output artifacts/t3_v3/final/report
python artifacts/t3_v3/final/drivers/failure_analysis.py --scored scored.jsonl \
    --report artifacts/t3_v3/final/report --output artifacts/t3_v3/final
```

The scored rows themselves (303 MB) are not committed. They are byte-identical to `scored.jsonl` in T1's `final-scored.zip`.
