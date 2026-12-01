# T2 Training Protocol and Integration Contract

Status: implementation and real-model training study. This protocol was written before the main runs or validation results were viewed. It does not replace the final T3 task-quality evaluation.

## Scope and compatibility

The current main branch contains only the original runtime. The T3 branch at commit `9a0e7217057c539b28e2a3965692fbbe8433c0cf` contains a proposed evaluation protocol. T2 follows its strict synthetic scorer, non-thinking prompt, protected blocks, 1,024-token prefix, and prefix-only decision boundary. No final shared T1 runtime or T3 dataset implementation was present when this work started.

Final-fetch update: a separate `T2` branch appeared after the runs began. Its implementation and candidate training allocation differ from this release. See [branch comparison and inference check](T2_BRANCH_COMPARISON.md); do not combine the completion counts or data solely by case ID.

`scripts/t2_runtime.py` is a small integration bridge using the original physical-compaction primitives. It is not a claim that T1's full runtime, profiling, or T3's natural-text evaluation is finished. `scripts/r1_feasibility.py` remains unchanged.

## T2.1: policy, observations, actions and reward

- The frozen model is Qwen3-1.7B BF16 at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- A 9→32→1 Tanh MLP scores eligible blocks (353 trainable parameters). Features, in order: relative original position, last-layer key RMS / 10, value RMS / 10, resident tokens / 1024, current capacity / 1024, capacity change since the previous chunk / 1024, block token count / 16, original block index / 128, and constant 1.
- Actions are sequential draws from a categorical distribution over the current eligible blocks. Groups use `original_position // 16`; groups containing positions below 8 or within the last 48 original positions are protected. Each sampled block is removed from the available set before choosing the next block. Greedy evaluation uses the highest eviction score; the lowest block ID breaks ties.
- Implementation detail: within one eviction event, selection removes each block from the candidate set and updates occupancy immediately, but batches physical tensor compaction until the event ends. There is no model forward between those decisions; surviving block statistics and protected anchors are unchanged. Conditional action probabilities still use the current candidate set.
- During prefill, enforce a falling capacity before the next chunk and enforce the active capacity again after appending it. Stop all policy calls and eviction before revealing the question. Question and generated tokens can increase occupancy beyond the prefix budget.
- The policy sees neither the query, gold answer, target position, case identity nor any future schedule values. The runner passes only cached-block features to the policy. Scoring happens after generation; evidence metadata is used only for offline validation analysis.
- Synthetic reward is 1 only when the trimmed continuation is exactly four ASCII digits equal to the gold code. It does not extract intermediate numbers. Greedy non-thinking generation has a 12-token cap and an assistant-side `Code:` cue; only the continuation is scored.

## T2.2: data, seeds and capacity budgets

Use 256 synthetic cases, IDs `syn-v1-51000` through `syn-v1-51255`. Each independently generated context has 44 uniformly formatted records and a 1,024-token prefix. Targets cycle across the first, middle and last record thirds; the counts are 86/85/85. Padding uses neutral tokens and the assembled input is checked against the full chat template. All settings see the same cases in the same shuffled order.

The generator is explicitly versioned as `t2-synthetic-v1-nonthinking-codecue`. It is a T2 bridge dataset, not an independently finalized T3 release even though its ID range follows T3's proposal. Exported manifests include context hashes, token spans and prompt version so T3 can check compatibility. Here `context_hash` is the SHA-256 of the UTF-8 token-ID array serialized with comma-space separators (Python's integer-list representation). Do not join a different generator's cases by ID alone.

| Training setting | Capacity schedule | Mean nominal capacity |
|---|---|---:|
| `fixed` | 448 for all 16 chunks | 448 |
| `episode_random` | Alternate 384 and 512 by training update (128 cases each) | 448 over the training pool |
| `shock` | 512 except for four chunks at 256; alternate zero-based starting chunks 5 and 7 | 448 in every case |

The between-episode schedule uses a balanced randomization relative to the shared shuffled case order. It is not independent Bernoulli sampling of capacities. Training settings match nominal average capacity, examples and update counts, not necessarily actual occupancy or number of eviction actions. Log both nominal and realized occupancy; do not attribute their difference to timing alone.

Policy seeds are 7917/7918/7919. Task generation seeds are 51000–51255. The case-order seed is 88001, fixed across runs. Action-sampling seed is `900000 + policy_seed + update`. These random streams are explicit and separate. Training settings share initialization and order within a seed, permitting descriptive paired comparisons; training seeds are not independent test examples.

## T2.3–T2.4: training and predeclared checkpoint rule

Each run makes one pass over all 256 cases and exactly 256 Adam updates (learning rate 0.002), using terminal correctness and REINFORCE. The scalar reward baseline begins at 0.5 and updates with EMA coefficient 0.1 only after scoring an episode; the loss uses the baseline from previous episodes. The policy-gradient term uses the sum of conditional action log probabilities. Mean categorical entropy has coefficient 0.001. Clip gradient norm at 1.0. No gradients enter the LLM.

Save the last update only. This rule and all hyperparameters are fixed before inspecting validation; validation does not select the best training seed or checkpoint. `configs/t2_matrix.json` contains the nine main jobs and three ablation jobs. The main training allocation is 2,304 episodes; the ablation adds 768.

Diagnostics require finite loss/gradients, nonzero controller parameter change, zero LLM gradients, and an exact checkpoint reload comparison on probe features. Log positive rewards, format failures, action entropy/KL to uniform, chosen block ranks, capacity traces, retained positions, and actual model outputs. Parameter updates alone do not establish useful learning. First run a full-cache answerability gate and short training before launching the matrix. Preserve failed attempts separately.

## T2.5: focused ablation

Train three more `shock` policies with capacity-delta feature index 5 set to zero. Preserve parameter count, all other features, initial weights within a seed, case order, action-seed rule, episode count, optimizer and update budget. Compare paired seed outcomes on the same validation cases and schedules. This removes the explicit delta signal, not all capacity history: retained cache and current features can indirectly encode earlier events. It is not a recurrent-policy or history-memory experiment.

## Validation and handoff

Use 24 cases with seeds 52000–52023, balanced 8 per position stratum, and held-out early/late drops starting at chunks 6/10. Both have nominal budget 458,752 token-capacity units. Compare the 12 checkpoints plus sink/recent, maximum K-RMS (the direction in T3's proposal) and random eviction; full cache runs once per case. Also reconstruct three untrained policies from the same initialization seeds to distinguish actual learning from greedy selection induced by initialization. These controls are declared before viewing validation. Report seed variation and validation-only paired case intervals. These cases are not an independent final test after analysis, and the T2 validation is not the full T3 evaluation matrix.

The final seed range 53000–53999 and natural-text cases remain untouched. The handoff includes nine main and three ablation checkpoints, their hashes, exact job configurations, data manifests, source hashes, raw learning records, a checkpoint index, and a report.

To load any released policy:

```python
from t2_policy import load_policy
policy, payload = load_policy("artifacts/t2_v1/checkpoints/shock_seed7917.pt", device="cuda")
eviction_logits = policy(candidate_features)  # [number_of_candidates, 9]
```

Checkpoint schema `r1-t2-policy-v1` includes feature order, feature mask, policy weights, training setting, seeds, update count, model revision, prompt and decision-boundary versions. `weights_only=True` loading validates the schema. Any external T1 runtime must preserve the exact feature definitions, eligibility and decision boundary. Changing them requires a new version and training/validation, not silent reuse of these results.

For project-local training JSONL inputs, `t2_train.py` also accepts `--cases PATH --labels PATH`. It checks training-only split keys, row counts, decoding, prefix length and labels, and snapshots the supplied inputs. This contract path still requires an integration check against the finalized T1/T3 implementation. Existing pilot checkpoint files are not schema-compatible with this release.
