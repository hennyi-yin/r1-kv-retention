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

## Next experiments

See [task packages and milestones](docs/MILESTONES.md) for the team plan.

- Compare fixed, between-episode randomized, and within-episode shock training with multiple seeds.
- Hold minimum and cumulative budgets comparable while varying shock timing, and reserve unseen trajectories for testing.
- Add a natural-text retrieval task, match constraints across policies, and report accuracy, resident KV bytes, and policy overhead.

## T2 training and ablation delivery

The versioned T2 implementation adds three training regimes with three policy seeds each, plus a three-seed capacity-delta feature ablation. Its strict synthetic scorer and prefix-only decision boundary follow the T3 M1 proposal. The original pilot runner above is unchanged.

- [Training protocol and T1/T3 interface](docs/T2_PROTOCOL.md)
- [Comparison with the separately published T2 branch](docs/T2_BRANCH_COMPARISON.md)
- [Training, validation, and ablation report](docs/T2_REPORT.md)
- [Twelve checkpoints and their configurations](artifacts/t2_v1/checkpoint_index.json) — filter `role == "main"` for the nine main policies
- [Audited artifacts, compressed raw records, manifests, and figures](artifacts/t2_v1/)

Use `scripts/t2_train.py` for new runs, `scripts/t2_validate.py` for the validation comparison, and `scripts/t2_policy.py` to load a checkpoint. Run `python -m unittest discover -s tests -v` for the CPU contracts and `python scripts/t2_check_release.py` to verify the published artifacts. Analysis dependencies are pinned in `requirements-t2-analysis.txt`; install CUDA PyTorch as above.

This training delivery uses a documented T2 runtime bridge. Shared T1 runtime integration and profiling are now available below. The full T3 final-test matrix and natural-text evaluation remain separate tasks. The recorded validation results are not final-test results.

## T1 shared runtime and profiling delivery

T1.1–T1.7 are complete for the versioned BF16 systems study: nine trained policies and all reference methods run through the shared prefix runtime. The release includes configurable capacity plans, correctness gates, a resumable atomic queue, synchronized resource measurements, and reference reproduction.

- [T1 report and system-cost results](docs/T1_REPORT.md)
- [Shared interface, measurement protocol, and commands](docs/T1_PROTOCOL.md)
- [Audited raw records, manifests, plots, and source snapshots](artifacts/t1_v1/)

All 471 queue episodes completed, 13 CPU tests passed, four reference comparisons reproduced predictions and retained positions, and resume left all 447 queue files unchanged. CPU-only artifact verification: `python scripts/t1_verify_release.py`.

The measurements show a memory/time tradeoff on this short workload: early-drop prefix KV is 56 MiB versus full cache's 112 MiB, while the instrumented retention implementation is slower. Matched early/late nominal budgets produce different final occupancy (512 versus 384 positions), which is reported explicitly. Natural-text and independent final evaluation remain open T3 work.

Related work: [Learning to Evict from Key-Value Cache](https://arxiv.org/html/2602.10238v2), [ForesightKV](https://arxiv.org/html/2602.03203v1), and [DistillCache](https://arxiv.org/html/2608.08878v1).
