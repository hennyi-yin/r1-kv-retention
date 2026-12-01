# T2 release versus the newly published T2 branch

During the final fetch, a separate team branch `T2` appeared at commit `02b0f0d6e5f81d6b2bbbc0760bed91e98c7f5c17` (published December 1, after this release's runs began). Both implementations are preserved. This document prevents their results and completion counts from being combined under one protocol.

| Item | This CUDA release: `r1-t2-policy-v1` | Team branch at `02b0f0d`: `t2-t3-prefix-v2` |
|---|---|---|
| Actual training delivered | Nine main runs plus three ablations; 256 episodes and 256 updates each | Three short prefix-v2 pilots; its nine candidate main runs are recorded as 0/9 complete |
| Candidate main budget | One pass over 256 cases, one update per episode | 8,192 episodes from a 256-case pool, batch 32, 256 updates; budget marked as pending freeze |
| Precision for recorded runs | CUDA BF16 | MPS FP16 for the new short pilots; candidate configurations target FP16 |
| Policy seeds | 7917, 7918, 7919 | 7917, 15511, 29009 |
| Between-episode capacities | Half 384, half 512 | One quarter 256, three quarters 512 |
| Training shock windows | Four chunks starting at index 5 or 7 | Four chunks starting at index 8 |
| Synthetic construction | 44 records, then neutral padding | 32 records; neutral padding before records |
| Nominal mean capacity | 448 | 448 |
| Entropy coefficient | 0.001 | 0.01 |
| Checkpoint rule | Last update, fixed before validation | Best ID-validation checkpoint, with initial/final checkpoints also saved |
| Final-test exposure | None | None recorded for the new prefix-v2 study |

Both use 353-parameter block scorers, the same mathematical nine-feature order and protected block rule, strict synthetic scoring, non-thinking generation, and prefix-only eviction. That shared interface does not make different cases, training budgets, precisions or checkpoint schemas interchangeable. The two generators reuse the proposed ID range; verify prompt versions and context hashes before joining rows.

Their context-hash serialization also differs (spaced versus compact token-ID JSON). For interoperability, compare the token arrays or first standardize the hash definition; do not interpret unequal hash strings alone as a proof of unequal content.

## Verified inference interoperability

`scripts/t2_check_remote_interop.py` reads the pinned remote code without changing either branch. It confirms:

- All 12 released policies produce exact CPU probe logits when their network weights and feature mask are passed through the remote scorer structure.
- On two already-used validation cases, two policies and both early/late schedules (eight paired runs), the bridge and remote runtime retain the same prefix positions and generate the same prediction under the same BF16 model and input tokens.
- The remote runtime makes zero query-time policy calls or evictions in those checks.

Evidence: [interoperability smoke](../artifacts/t2_v1/diagnostics/remote_t2_interop.json). This is an inference API smoke, not a precision comparison or validation on the other branch's generated dataset. The eight pairs are not eight independent questions. They are separate from the 888-record validation table.

The released `RetentionPolicy` can be passed as a callable policy object to that runtime because it applies its own feature mask. Its checkpoint must still be loaded with `t2_policy.load_policy`; the remote schema loader intentionally will not recognize it.

## Completion and integration boundary

The checked T2 items in this branch refer to this release's declared CUDA matrix and ablation. They do **not** fill the other branch's missing 8,192-episode checkpoint index. Likewise, its older Colab/MPS evidence is not included in this release's training or validation counts.

Before choosing the project's canonical experiment, agree on data/padding, capacity distribution, training budget, precision, seeds and selection rule. If the team adopts prefix-v2's candidate matrix, execute and audit that matrix under the agreed settings; do not relabel these checkpoints as its results. Neither branch certifies completion of T1 profiling or T3's final/natural-text evaluation.
