# R1 — RL for KV Retention under Time-Varying Memory Budgets

**T2 closeout, Dec 15:** the independent homogeneous L4 replication completed **32 training runs**
and **41,664 final evaluations**, with a full raw-prediction re-score and exact-test re-audit.
All three supplementary primary comparisons remain **not established**. See
[T2 method and claim boundaries](docs/T2_METHOD_AND_CLOSEOUT_20261215.md),
[training/ablation/final results and CPU review commands](docs/T2_L4_REPLICATION_RESULTS_20261215.md),
and the [review-package manifest](artifacts/l4_replication_20261214/closeout/publication_manifest.json).
This is separate from the original three-seed experiment; T1/T3 peer review and the shared paper remain open.

**T1 delivery, Dec 9:** all **15 formal runs**, **20,544 final predictions** and **1,070 trained-system-cost episodes** are complete and audited. Fresh re-scoring is byte-identical; full coverage passes. See the [T1 completion and systems report](docs/T1_FINAL_DELIVERY.md), [reproduction commands](docs/T1_REPRODUCTION.md), [manifest](artifacts/t1_delivery_20261209/manifest.json) and [raw release assets](https://github.com/hennyi-yin/r1-kv-retention/releases/tag/t1-v31-delivery-20261209). T2/T3 scientific analyses and the final paper remain separate work.

The dated implementation notes below are historical snapshots; their pending GPU counts do not describe the completed T1 execution above.

**T2 trainer review (Dec 3):** merged T3's strict Task P/data handoff and retained the author's grouped
leave-one-out proxy objective. Training now backpropagates one group at a time, steps once per batch,
verifies a hashed update journal on resume, and recomputes diagnostic gates from saved predictions.
See the [review and CPU results](docs/T2_TRAINER_REVIEW_20261203.md),
[current criteria](docs/T2_V3_ACCEPTANCE.md), and [commands](docs/T2_V3_RUNBOOK.md).
Trainer version `group-loo-prefix-v3.1` requires fresh gates and run directories; GPU pilot/main remain 0/2 and 0/9.

**T2 v3 (Dec 2):** the author's prefix-v2 now has value-content features, a 1,730-parameter policy,
vectorized block reductions and one physical gather, and grouped leave-one-out REINFORCE with prefix-survival reward.
See the [implementation and CPU evidence](docs/T2_V3_IMPLEMENTATION_20261202.md),
[acceptance criteria](docs/T2_V3_ACCEPTANCE.md), and [runbook](docs/T2_V3_RUNBOOK.md).
CPU verification passes 120 tests; v3 real GPU pilots/main runs remain **0/2 and 0/9**.
Existing v2 GPU measurements below predate this change; v3 requires fresh correctness and profiling runs.

**T2 branch:** [implementation status, T2.4/T2.5 dependencies, and artifact scope](docs/T2_BRANCH_STATUS.md).

The December 1 T2 implementation follows the T3 prefix-only protocol: strict code
EM, no policy calls after prefix freeze, versioned checkpoints and a resumable job
queue. See [T2/T3 compatibility](docs/T2_T3_COMPATIBILITY.md) and the self-contained
[Colab notebook](notebooks/T2_T3_PrefixV2.ipynb). The historical pilot below uses an
earlier environment contract and is reported separately.
The [December 1 acceptance report](docs/T2_T3_MILESTONE_20261201.md) records the real
MPS short runs, prompt-format diagnosis, integration verification and outstanding
main-training work.

This course project studies how a lightweight reinforcement learning policy retains KV cache entries when a request's memory budget falls and later recovers. A frozen Qwen3-1.7B processes input in chunks. The policy selects which 16-token block to evict. The current v3.1 trainer learns from the predeclared prefix-survival proxy using grouped leave-one-out REINFORCE; generated answer EM is used for validation and evaluation.

The main comparison is between training under fixed budgets, budgets randomized between episodes, and budget shocks within episodes. Evaluate the policies on the same inputs and capacity trajectories alongside heuristic eviction policies.

## Historical native T1 v2 delivery

The December 2 T1 systems study used the team's `t2-t3-prefix-v2` implementation, review fixes, and then-current T3 validation data/runtime. The earlier T1 study based on withdrawn PR #1 checkpoints is superseded; its checkpoints, measurements and completion counts are not used here. Current v3.1 evidence is linked at the top of this README.

- [Native T1 report, costs and remaining work](docs/T1_NATIVE_REPORT.md)
- [Protocol and reproduction commands](docs/T1_NATIVE_PROTOCOL.md)
- [Fresh audited evidence and native pilot checkpoints](artifacts/t1_native_v2/)

Fresh validation completed 441 profile episodes, 16 reproduction episodes, three native integration pilots and 30 paired interoperability checks. All eight measured reference cases reproduce, the T3 validation-matrix audit passes 189/189 rows, and all 477 profile files remain unchanged after resume. The selected test suite passes 91 tests; two inherited final-case-generating tests are deliberately excluded.

The three pilots are **not** the nine main training runs. Native main completion remains 0/9; the official final matrix waits for those checkpoints. T1 refuses withdrawn checkpoints and relabeled pilots. Verify the published artifact without CUDA execution using `python scripts/t1_native_report.py verify`.

## Initial pilot

The original pilot validated physical tensor compaction and causal masking on a single RTX 5070 (12 GB). A cache with 256 retained positions was compacted to 94 positions, reducing K/V tensor storage from 28.00 MiB to 10.28 MiB. These figures do not include the model, append workspace, or compaction workspace.

In a 12-case diagnostic with the synthetic retrieval task and a 512 → 256 → 512 budget, full cache answered 12/12 correctly. The best tested heuristic and the best RL policies each answered 3/12. This is a small feasibility result, not evidence that RL improves retrieval. The final study will require fresh evaluation cases, varied capacity trajectories, multiple training seeds, and a natural-text task.

## Run the pilot

Use Python with a CUDA-enabled PyTorch installation and an NVIDIA GPU that supports BF16. The validated Windows configuration used PyTorch 2.11.0+cu128 and Transformers 4.57.6:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The runner downloads the pinned Qwen3-1.7B revision on first use unless `R1_MODEL_DIR` is set to an existing local copy of that snapshot. The synthetic task needs no external dataset.

```powershell
.\.venv\Scripts\python.exe scripts/r1_feasibility.py --mode engineering --output results/r1_engineering
.\.venv\Scripts\python.exe scripts/r1_feasibility.py --mode baselines --strict-shock --limit 12 --output results/baselines
.\.venv\Scripts\python.exe scripts/r1_feasibility.py --mode train --regime shock --strict-shock --limit 32 --output results/train_shock
.\.venv\Scripts\python.exe scripts/r1_feasibility.py --mode eval --regime shock --strict-shock --limit 12 --checkpoint results/train_shock/policy.pt --output results/eval_shock
```

These commands train a new policy using the stricter timing, under which eviction happens before the next chunk if the budget drops. The historical pilot trained with post-chunk enforcement; its stricter diagnostic only re-evaluated the frozen policies. Use fresh result directories for new runs. Model weights, generated results, and checkpoints are ignored by Git.

## T3 tasks and evaluation

T3 builds the task splits, scorers, baselines and evaluation. The [T3 M2 report](docs/T3_M2_REPORT.md) covers:
- the synthetic and SQuAD v1.1 splits;
- validation results for sink-plus-recent, K-norm and random eviction on five capacity schedules;
- integrity and cross-runtime checks;
- the frozen final split and the job matrix for T1;
- how to run the final matrix: `t3_run.py materialize-final`, then `t3_run.py run-matrix` with T2's checkpoint index, then `score` and `check --matrix`. See [Running the final matrix](docs/T3_M2_REPORT.md#running-the-final-matrix-for-t1).

The code lives in `scripts/t3/`, with `scripts/t3_run.py` as the command line. Run the tests with `python -m pytest -q tests`.

## Next experiments

See [task packages and milestones](docs/MILESTONES.md) for the team plan.

T2 now has a [complete experimental protocol](docs/T2_EXPERIMENT_DESIGN.md),
[M1/M2 runbook](docs/T2_M1_M2_PLAN.md), and [execution status](docs/T2_EXECUTION_REPORT.md).
The three pilot and nine main configurations are in `configs/t2/v1/`.
`python scripts/t2_run.py --help` lists preparation, diagnostic, gated training,
and validation-only evaluation commands. CPU tensor diagnostics are separate from
real Qwen results; real-model M2 completion requires a validated GPU runtime, T1 checks,
and T3 task/scorer integration.

For Colab, use [the M2 notebook](notebooks/T2_M2_Colab.ipynb) with the accompanying
source ZIP. It chooses FP16 for GPUs such as T4 and BF16 where natively supported,
reruns correctness gates, and keeps the controller in FP32. Colab execution has
not yet been performed. Apple MPS is an additional gated local option.

- Compare fixed, between-episode randomized, and within-episode shock training with multiple seeds.
- Hold minimum and cumulative budgets comparable while varying shock timing, and reserve unseen trajectories for testing.
- Add a natural-text retrieval task, match constraints across policies, and report accuracy, resident KV bytes, and policy overhead.

Related work: [Learning to Evict from Key-Value Cache](https://arxiv.org/html/2602.10238v2), [ForesightKV](https://arxiv.org/html/2602.03203v1), and [DistillCache](https://arxiv.org/html/2608.08878v1).
