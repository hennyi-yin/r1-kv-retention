# R1 — RL for KV Retention under Time-Varying Memory Budgets

This course project studies how a lightweight reinforcement learning policy retains KV cache entries when a request's memory budget falls and later recovers. A frozen Qwen3-1.7B processes input in chunks. The policy selects which 16-token block to evict, and learns from final retrieval correctness using REINFORCE.

The main comparison is between training under fixed budgets, budgets randomized between episodes, and budget shocks within episodes. Evaluate the policies on the same inputs and capacity trajectories alongside heuristic eviction policies.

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

- Compare fixed, between-episode randomized, and within-episode shock training with multiple seeds.
- Hold minimum and cumulative budgets comparable while varying shock timing, and reserve unseen trajectories for testing.
- Add a natural-text retrieval task, match constraints across policies, and report accuracy, resident KV bytes, and policy overhead.

Related work: [Learning to Evict from Key-Value Cache](https://arxiv.org/html/2602.10238v2), [ForesightKV](https://arxiv.org/html/2602.03203v1), and [DistillCache](https://arxiv.org/html/2608.08878v1).
