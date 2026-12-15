# T1 closeout peer review — December 15, 2026

T1 accepts the execution evidence delivered by PR #25 at main 2823f04. The fresh CPU review fetched the approved collaborator asset, verified its frozen SHA-256, reconstructed final scores from all 41,664 raw answers, verified all 32 checkpoint pins and reproduced the declared tests. Its status is INDEPENDENT_FINAL_REAUDIT_PASS with zero scoring disagreements. The local evidence is in artifacts/t1_closeout_review_20261215/independent_review.json.

## Training and recovery

The training receipt binds the transferred source archive SHA-256 9e1a2f82271da5d18e316a50a2c071e79e3e13c4add1010cbb969f315e2f483c. It records 32 completed runs, 24 main and eight ablations, 1,536 committed updates and eight paired seeds. The recovered episode_random run at seed 260995943 continued updates 29–48. All 31 earlier complete runs, their 1,860 files and the 28 original commits were preserved. The frozen driver verified equal initial tensors within seed.

The lightweight report independently reproduces 32 runs, 1,536 updates and 49,152 rollouts. This peer review checked the committed training receipts and accepted checkpoint pins. Full checkpoint tensors and every optimizer journal were audited on the execution machine, as recorded in the training acceptance receipt. This CPU review does not repeat that tensor-level training audit.

## Environment and execution

The run uses NVIDIA L4, pinned Qwen3-1.7B, BF16 LLM execution and FP32 policy computation. The accepted gate, environment and exact asset hashes are retained in the closeout. The final execution receipt records TERMINATED at 11:33 New York on December 15, estimated VM/disk cost USD 13.06 against USD 20, and a retained result disk. The cost is an estimate before credits and taxes. Shutdown status is archived evidence, not a fresh cloud query.

The protocol amendment and separate release preceded final access. All 32 files were bound as L4 retrains. The original 12-reused/20-new experiment and native rejection guards remain recorded. The review found complete unique job coverage, matched residency/capacity traces, no inference errors and one attempt per job.

## System-cost and scientific claims

Use the original T1 trained-controller systems tables in T1_FINAL_DELIVERY.md for measured physical KV, transient memory, selection and compaction costs. Nominal capacity, resident KV, peak process allocation and serving latency are distinct measurements. The L4 accuracy study supplies no new serving throughput benchmark.

The three Holm-adjusted primary p-values are 0.1640625, 0.1640625 and 0.4375. The supplementary superiority claims remain unsupported. Preserve original Task U and SQuAD findings. Report auxiliary intervals as unadjusted approximate intervals and retain paired seed as the main test unit.

## PR #23 disposition

Retain the development BF16 gate, 219-row stop/resume smoke and guarded serial-queue implementation as historical T1 engineering evidence. Integrating this PR makes that evidence accessible from the final code reference. Its old launch receipt does not initiate a current run or replace the L4 completion receipt. The supplementary acceptance document links this dated closeout for current status.

## Integrated test result

The current main plus PR #23 tree passed 332 tests and 14 subtests, with 15 skips, zero failures and two warnings, in 78.32 seconds. Skipped checks were not executed in this environment. The warnings concern duplicate-ZIP fault injection and a tensor-to-scalar conversion. See artifacts/t1_closeout_review_20261215/integration_tests.json. No training or GPU inference was launched for this review.

## Reproduce the review

Use the project dependencies and existing collaborator GitHub authentication. UTF-8 mode is needed on Windows systems with GBK as the default encoding.

~~~bash
python -X utf8 tools/t2_l4_review.py --fetch --output results/t1_peer_review/independent_review.json
python -X utf8 tools/t2_l4_report.py --output results/t1_peer_review/report
python -X utf8 -m pytest tests -q
~~~

See SUBMISSION_READINESS_20261215.md for course requirements, evidence locations and remaining team decisions.
