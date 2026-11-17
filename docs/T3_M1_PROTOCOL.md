# T3 M1 evaluation protocol

**For the November 17, 2026 check-in · Proposed for team agreement**

The primary question is whether training under a fixed budget, an episode-randomized budget, or a within-episode shock changes retrieval accuracy on held-out capacity schedules. The primary timing comparison moves an otherwise identical low-capacity window earlier or later. Synthetic retrieval provides the controlled comparison. Natural-text QA checks whether the behavior extends to a second task.

## TL;DR

- Compare nine RL checkpoints and three constrained baselines on the same held-out cases and schedules.
- Use stratified synthetic retrieval and article-disjoint SQuAD v1.1 QA. Target 72–96 final QA cases.
- Match the early and late schedules on nominal prefix budget. Log actual occupancy at each chunk and before the question.
- **Primary endpoints** are synthetic all-case exact match on held-out schedules and the paired synthetic late-minus-early accuracy difference per method. Natural-text, full-cache-subset and closed-book analyses are secondary.
- Confirm interfaces and rules at M1. Use M2 validation and measured runtime to freeze the experiment.

| Owner | What T3 needs for M1 |
|---|---|
| T1 | Confirm schemas, model and tokenizer revisions, non-thinking prompt rendering, schedule and budget checks, shared action eligibility, and occupancy logging before and after the prefix freeze. |
| T2 | Confirm prefix-only decisions during training, shared action eligibility, the non-thinking synthetic reward and positive-reward diagnostics, validation-only checkpoint selection, and the nine-checkpoint index format. |

## Tasks and split construction

| Task | Construction | Proposed counts for planning |
|---|---|---|
| Synthetic code retrieval | Extend the pilot's uniformly formatted records with distinct identifiers and four-digit codes. Render the prefix first, then choose a target from the first, middle, or last third of eligible record positions. Balance these strata and log the target's actual token span. Use one independently generated context per case and the same target for all methods and schedules. | 256 training candidates, 24 validation cases and 96 final cases, plus the historical diagnostic split. T2 confirms the training count and updates. |
| Natural-text short-answer QA | Use SQuAD v1.1 public dev articles to build project-local validation and final splits. Stream a passage containing the answer together with unrelated paragraphs from the same split, then reveal the question. Retain source paragraph order internally, vary passage placement, and log the answer span and any additional normalized answer occurrences. | Target 24–48 validation cases (1–2 per article) and 72–96 final cases (3–4 per article). Confirm eligibility and runtime at M2. |

- **Synthetic identity and isolation.** Use the versioned ID format `syn-v1-<seed>`. Reserve seeds 51000–51999 for training, 52000–52999 for validation and 53000–53999 for final testing. Select cases deterministically in seed order under the stratum quotas. Check exact prefix hashes across splits and exclude the historical pilot cases, including the default diagnostic seeds 31000–31011. Record historical IDs from available logs separately. Use the same training case pool across the three training regimes.
- **Natural-text identity and isolation.** Group by source article title. Order the 48 articles by SHA-256 of UTF-8 `r1-squad-v1:<title>`, breaking hash ties by title. Assign 24 articles to validation and 24 to final testing. Draw answer and distractor paragraphs only from the assigned split. Within each article, take eligible questions in source-ID order up to the frozen quota, using distinct answer paragraphs where available. Prefer a lower per-article quota across all eligible articles if runtime requires a smaller sample. Record eligibility shortfalls and article counts. Use `squad11-v1-<question_id>` as the case ID. Eligibility uses source metadata and tokenized length. Require at least one annotated answer in the retained passage and one gold alias that fits the answer length limit. Exclude cases with a normalized gold alias in the distractors to keep the evidence location interpretable. Preserve the full eligible gold alias list for scoring.
- **Model and data provenance.** T1 pins the frozen model and tokenizer revisions. The pilot uses `Qwen/Qwen3-1.7B` at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. T3 references the confirmed revisions and records the dataset checksum, prompt version and selected IDs in the split manifest. SQuAD v1.1 is distributed under CC BY-SA 4.0. [Official dataset and license](https://rajpurkar.github.io/SQuAD-explorer/) · [Original dev-v1.1.json](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json)
- **Context length.** At M2, aim for a common 1,024-token streamed prefix including instructions, with 64-token chunks. Choose record count and neutral padding or distractor length accordingly. Validate after tokenization that the full target span survives and remains at the recorded position. Resolve length and sampling rules on validation and freeze them before generating final cases. If variable lengths are needed, T1's schedule validator must check matching budgets on every case.
- **Holdout.** Version the manifests and include case ID, source ID or generator seed, split, context hash, evidence span and prompt version. Keep final IDs and labels out of the training and tuning pipeline. Choose prompts, parsing rules, checkpoints and any task adjustments on validation. Final cases remain in the denominator regardless of full-cache or closed-book correctness. The natural-text results describe this constructed QA task using public source data.
- **Closed-book control.** Run one question-only evaluation per natural-text case on validation and final splits with the same model, answer format, decoding settings and scorer. Omit the source and distractor passages and use a fixed question-only prompt. Report closed-book exact match and open-context results by closed-book correctness, with counts per stratum. Retain all cases in the all-case natural-text analysis. Question-only success can reflect prior knowledge, memorization or guessing.

## Scoring and decoding

Use Qwen3 non-thinking mode via `enable_thinking=False` in the pinned chat template for training reward generation, all evaluation methods, full cache and closed book. Record the template revision and thinking setting in the prompt version. Verify that the assembled prefix and question token IDs reproduce the intended template-rendered prompt, and score only the generated continuation. [Qwen3 model card](https://huggingface.co/Qwen/Qwen3-1.7B#switching-between-thinking-and-non-thinking-mode)

Use greedy decoding and a shared prompt, stop-token set and answer-length limit per task. Suggested limits are 12 generated tokens for synthetic and 32 for natural QA, subject to validation. Save the raw decoded answer and binary exact match for every completed case.

| Task | Primary scoring rule | Examples |
|---|---|---|
| Synthetic | Trim surrounding whitespace. Require exactly four ASCII digits and exact equality to the gold code. Use this same binary rule for T2's synthetic reward after team agreement. | Gold `0427`: ` 0427\n` scores 1. `427`, `Code: 0427` and `0427 or 9031` score 0. |
| Natural QA | Normalize prediction and each gold alias by lowercasing, removing ASCII punctuation, removing English articles (a, an, the), then collapsing whitespace. Score 1 if the nonempty normalized prediction matches a nonempty normalized alias. Optionally report maximum token F1 across aliases as a secondary measure. | Gold aliases `the Pacific Ocean` and `Pacific`: `Pacific Ocean.` and `Pacific` score 1. `Atlantic Ocean` scores 0. |

The pilot extracts the first four-digit number from a response. At M2, try a synthetic prompt ending with an assistant-side `Code:` cue and score only the generated continuation. Compare the strict and pilot rules on validation outputs. T2 logs the positive-reward rate and format failures in short training runs before the team freezes the scorer and reward. Empty, malformed and truncated responses that fail the scoring rule count as incorrect. Infrastructure failures remain missing until retried or explicitly reported.

## Baselines and capacity controls

| Method ID | Proposed behavior |
|---|---|
| `sink_recent` | Use the pilot's `recent` rule. Repeatedly evict the oldest eligible block. |
| `k_norm` | **K-norm (block-level, last-layer variant).** Evict the eligible block with the largest mean per-token key RMS, computed across the last layer's KV heads and head dimensions for each token. Break ties by lowest original block index. The paper ranks individual keys within layers and heads. Here a last-layer block score determines a shared eviction across all layers and heads. [Devoto et al.](https://arxiv.org/html/2406.11430v4) |
| `k_norm_min_diag` | Reproduce the pilot's minimum-score direction with the same candidates and tie-break. Run both directions at M2. Reserve this ID for validation only and exclude it from the final matrix. |
| `random` | Sample uniformly from currently eligible blocks at each eviction step using a case-level evaluation seed. Reuse the same case seed across schedules and log it independently of policy training and case generation seeds. |
| `rl` | Evaluate all frozen checkpoints using greedy action selection and the same eligible block set. |
| `full_cache` | Run once per case with identical input, chunking and decoding. Reuse the reference score across schedules. Keep it outside the constrained ranking. |

For every constrained method, use the same 16-token groups in original positions. Protect any group containing a resident token with original position less than 8 or within the 48-position window ending at the latest resident token. During prefix processing, apply the new cap before processing the next chunk on a drop and enforce the active cap after each prefix append. T1 validates candidate feasibility and eviction correctness. Show the exact protection semantics and policy overhead in the report.

**Proposed test schedule matrix.** Use `fixed_256`, `fixed_448`, `fixed_512`, `early_drop` and `late_drop`. All five describe prefix capacity schedules. Use `fixed_448` as a constant-capacity reference matched on mean nominal prefix budget. T1 and T2 verify training schedule support and label seen and unseen conditions accordingly. Confirm the primary pair is held out and freeze the final IDs at M2.

**Worked schedule for T1 review.** For a 1,024-token prefix in sixteen equal chunks, use 512 except for four consecutive chunks at 256. With zero-based indexing use chunks 6–9 for early and 10–13 for late. The nominal prefix budget `sum(chunk_tokens * capacity)` is 458,752 in both runs, equivalent to mean capacity 448. In the aligned-block example, the post-append resident counts sum to 5,056 in both runs, giving a token-weighted sum of 323,584. Immediately before the first question token, early has 512 resident tokens and late has 384 because only two chunks follow its recovery. This difference is part of the timing intervention. T1 should verify the nominal budget per case and record actual per-chunk occupancy and `resident_tokens_at_query` before the first question token.

In the same example, `fixed_448` has a nominal budget of 458,752 and a token-weighted post-append occupancy of 372,736. Interpret comparisons with the drop pair in light of the actual occupancy difference.

**Question and decoding.** After enforcing the cap on the last prefix chunk, stop eviction and policy calls. Each method answers from its own frozen prefix selection. Append the question tokens and any generated tokens written to KV without eviction. Those writes may take resident occupancy above the prefix cap. Use this boundary for training and evaluation. Log resident tokens and KV bytes just before the first question token and peak resident tokens and KV bytes over the whole episode, including question and generated tokens written to KV. Track temporary append/compaction workspace and peak GPU allocation separately. Full cache and closed book are unconstrained reference runs.

## Handoff to T1 and T2

| Artifact | Minimum contract |
|---|---|
| T3 case input | `case_id`, `task_id`, `split`, `prefix_ids`, `query_ids`, and per-task decoding settings. Reveal `query_ids` to the runner after streamed prefill and the eviction freeze. |
| T3 scoring labels | Join versioned labels by case ID, task and split. Keep labels and evidence metadata accessible only to scoring and offline analysis. |
| T1 episode result | Record join keys, `training_setting`, code and model revisions, run status, prediction, stop reason, generated token counts, prefix trace, resident tokens and bytes at query and at peak, peak GPU allocation, and policy/compaction/total timings. Use `fixed`, `episode_random` or `shock` for RL, and null for baselines and reference runs. Verify the RL value against the checkpoint index. Link the versioned case manifest and run configuration. |
| T2 checkpoint index | Map the three training settings and three independent policy seeds to checkpoint IDs and configs. Supply all nine checkpoints using validation-only selection. Confirm the synthetic reward scorer and use the same eligible 16-token blocks and prefix-only decision boundary as the baselines during training and evaluation. |
| T3 evaluation matrix for T1 | Cross final cases with the declared schedules and all nine checkpoints plus the three constrained baselines. Add one full-cache result per case and one closed-book result per natural-text case. Freeze case and schedule IDs after M2 measures runtime. |

Illustrative case input. Token IDs are placeholders.

```json
{
  "case_id": "syn-v1-52000",
  "task_id": "synthetic_code",
  "split": "validation",
  "prefix_ids": [101, 102, 103],
  "query_ids": [201, 202],
  "decode": {"strategy": "greedy", "max_new_tokens": 12, "stop_token_ids": [999]}
}
```

Illustrative episode result for that case. Measurements are placeholders.

```json
{
  "run_id": "m2-validation-001",
  "case_id": "syn-v1-52000",
  "schedule_id": "fixed_448",
  "method_id": "random",
  "checkpoint_id": null,
  "training_setting": null,
  "policy_seed": null,
  "baseline_seed": 814,
  "status": "ok",
  "prediction_raw": "0427",
  "stop_reason": "stop_token",
  "generated_tokens": 5,
  "generated_tokens_written_to_kv": 4,
  "prefix_trace": [{"chunk_index": 0, "chunk_tokens": 3, "capacity": 448, "resident_tokens_after_append": 3}],
  "resident_tokens_at_query": 3,
  "resident_kv_bytes_at_query": 344064,
  "peak_resident_tokens": 9,
  "peak_resident_kv_bytes": 1032192,
  "peak_gpu_allocated_bytes": 4000000000,
  "timings_ms": {"policy": 0.0, "compaction": 0.0, "total": 10.0},
  "code_commit": "<git-commit>",
  "model_revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
  "case_manifest_id": "syn-v1-validation",
  "run_config_id": "m2-validation-config-v1"
}
```

`generated_tokens` counts emitted token IDs, including any emitted stop token. `generated_tokens_written_to_kv` counts only generated tokens forwarded into the cache. Here the stop token is emitted but never forwarded.

Illustrative scoring label. The evidence span uses zero-based, half-open indices into `prefix_ids`.

```json
{
  "case_id": "squad11-v1-<question_id>",
  "task_id": "squad_qa",
  "split": "final",
  "gold_aliases": ["the Pacific Ocean", "Pacific"],
  "evidence_token_span": [412, 418],
  "position_stratum": null,
  "article_id": "<title>",
  "context_hash": "sha256:<hex-digest>",
  "prompt_version": "qa-v1"
}
```

For synthetic labels, store the four-digit code as a string in a one-element `gold_aliases` array, set `position_stratum` to `first`, `middle` or `last`, and set `article_id` to null. Keep the future question, gold aliases, target position and case identifiers out of the policy observation. T1 and T3 should check the three artifacts together at integration before bulk runs.

## Reporting and M2 acceptance

- **Primary table.** Show exact-match accuracy and case counts by training setting and test schedule, including the constrained baselines and a full-cache reference. For RL, average the three policy-seed accuracies with equal weight and show individual seed values. Report synthetic and natural-text results separately.
- **Secondary diagnostics.** Report exact match on the shared subset answered correctly by full cache, with its denominator and the fraction of those cases lost under each constraint. For natural QA, report closed-book exact match and stratify open-context accuracy and early/late differences by closed-book correctness. Include stratum counts and treat small strata as descriptive.
- **Training-setting contrasts.** On each held-out synthetic schedule, report `shock − fixed` and `episode_random − fixed` in percentage points. Average the three seed outcomes per case within each setting, then subtract on matched cases and use the same position-stratified paired bootstrap as for the timing plot. These intervals reflect case variability conditional on the fitted checkpoints. Show individual seed accuracies and, if the training design explicitly pairs runs across settings, show those paired differences descriptively.
- **Timing plot.** For each constrained baseline and each RL training setting, report late-minus-early accuracy in percentage points on matched cases. Within each RL setting, compute each case's difference at each seed and average over seeds before bootstrapping. Use a fixed RNG seed and 10,000 paired bootstrap resamples for a 95% interval. Resample cases within synthetic position strata. For natural text, resample by source article, carrying all paired cases from each drawn article. Report the actual number of articles. With at most 24 final articles, interpret these intervals descriptively and expect limited precision. Show per-seed timing differences separately to expose training variability.
- **Completeness check.** Compare expected and observed keys before aggregation. Reject duplicate successful rows, rerun failed or missing cells and publish any unresolved counts and denominators. Base each reported contrast on the same matched cases. Inspect representative failures with raw predictions, full-cache outcomes and evidence-retention traces where available.
- **M2 validation.** Score representative correct, incorrect, malformed and alias answers. Run full cache on both validation tasks and closed book on natural QA. Inspect actual generations for non-thinking prompt behavior, answerability and format failures. Compare both K-norm directions on validation. On a small shared matrix, check matching budgets, query and peak occupancy, seed replay and joins, and verify zero policy calls or evictions after the final prefix chunk. Use measured runtime to freeze sample sizes and configs on November 24. Preserve the three training settings, three seeds, timing pair and a small natural-text evaluation if the GPU queue requires cuts.
- **K-norm diagnostic at M2.** On the same validation cases, plot the spread of eligible block scores within eviction steps using the actual cached last-layer key RMS score. Qwen3 applies learned key RMSNorm before RoPE, which may reduce variation in these scores. Interpret the measured spread alongside accuracy for both K-norm directions and random eviction. [Qwen3 attention implementation in Transformers 4.57.6](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/qwen3/modeling_qwen3.py)

### Decisions to record on November 17

1. Confirm SQuAD v1.1, article-disjoint splits with multiple questions per final article, target counts, and the closed-book control and reporting rule.
2. Agree on the primary endpoints, strict synthetic exact match for evaluation and reward, natural QA normalization, and non-thinking prompt settings.
3. Agree with T1 on model and tokenizer revisions, the three artifact schemas, test schedules, shared protection, the prefix freeze, and budget and occupancy checks.
4. Agree with T2 on the training pool, shared eligible blocks and prefix-only policy calls, positive-reward diagnostics, validation-only checkpoint selection and the checkpoint index.
