# T1 v3.1 systems handoff — 2026-12-04

**Execution update, 2026-12-06:** The canonical fixed and shock GPU pilots have now run, using T2's unchanged configuration and training core. Their actual checkpoints and diagnostics are covered by the [real pilot execution report](T1_V31_PILOT_RESULTS.md). The candidate queue and the untrained profiling sample below describe the original December 4 handoff; they are not the completion ledger for this new execution. Formal training remains a separate stage.

This handoff covers systems engineering only. It does not approve the learning hypothesis, replace the two T2 pilots, count untrained controllers as trained policies, or create final-set results.

## Dependency and evidence boundary

The reviewed integration base is `9fe6576`: main `582f43d` plus the pending T2 v3.1 branch `f57c98b`. The only merge conflict was the source-bound candidate manifest, regenerated with `t2v3_run.py prepare`; all candidate configuration dictionaries remained identical. This dependency integration is not a claim that T2 v3.1 has been merged into main.

The new evidence uses Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, verified local weight shards, BF16, RTX 5070, torch 2.11.0+cu128 and transformers 4.57.6. Historical FP16 v2 measurements are not reused. Core source hashes, numerical execution settings, GPU identity and model assets are bound by the official v3 gate. The separate T1 harness is hashed by its execution ledger.

## Reproduce T1

Run from the repository root with the project's Python environment. Set `MODEL` to the local pinned snapshot directory. A new machine, source change, numerical setting change or precision change requires a new gate and a fresh output root.

```powershell
$MODEL = 'C:/path/to/Qwen3-1.7B'
python scripts/t2v3_run.py gate --model-dir $MODEL --precision bf16 --output results/t1_v31_gate_bf16
python scripts/t1_v31_readiness.py --gate results/t1_v31_gate_bf16/gate.json --model-dir $MODEL --output results/t1_v31_profile
# Identical-source/data/controller/configuration restart only:
python scripts/t1_v31_readiness.py --gate results/t1_v31_gate_bf16/gate.json --model-dir $MODEL --output results/t1_v31_profile --resume
# Independent 1-case reference (14 measured episodes + 14 warmups):
python scripts/t1_v31_readiness.py --gate results/t1_v31_gate_bf16/gate.json --model-dir $MODEL --output results/t1_v31_reference --cases 1
# Verify the committed evidence, current code/data and candidate matrix without loading the model:
python scripts/t1_v31_verify.py
```

The profile reads the first three published Task P validation cases, both early/late schedules, six reference methods and a seed-7917 **untrained** v3 controller: 42 measured episodes plus 14 warmups. Each method/schedule receives a warmup. Oracle alone receives privileged ACTIVE-block scores; position-prior scores come from the committed train-only prior. Inputs and labels remain separate. No final cases are generated or accessed.

Each measured controller episode additionally checks generated output and retained-prefix positions against the native T2 runtime and runs a prefix-only proxy episode through the native rollout validator. The controller state must remain byte-equivalent as tensors; no optimizer exists in this harness, and the LLM must be frozen. Failed queue cells remain failed with explicit attempts; completed result hashes are checked before reuse. A process lock prevents concurrent writers.

Timing synchronizes CUDA and includes policy and physical compaction. Rows distinguish resident KV, temporary append KV, absolute peak allocated GPU memory, baseline allocation, and peak reserved GPU memory. These three validation cases are a systems sample; they do not support accuracy rankings or population confidence intervals. Medians pool six method/schedule episodes, without treating them as independent training seeds. Cache clearing between episodes gives a controlled allocation profile, not a warm serving benchmark.

## T2 owner: execute after review

`artifacts/t1_v31_readiness/queue.json` contains the exact 2 pilot and 15 formal job candidates, configuration hashes and argument lists. It records the December 4 handoff, not a live execution ledger or training freeze. Formal jobs are 9 main, 3 content ablations and 3 Task U controls. The two pilots were subsequently executed on December 6; the formal jobs remain unstarted by T1.

1. Review/merge the pending v3.1 dependency and this T1 change. If core bytes change, regenerate candidate metadata and rerun the GPU gate. Never edit hashes to bypass stale-source checks.
2. The T2 owner runs the fixed and shock pilots with the published candidate configurations and a matching local gate. Existing run directories require `--resume`; changed sources/data/configuration need a new directory. Preserve failed attempts.
3. Run `diagnose` on both validation-selected `best.pt` files, and assess the published pilot go/no-go criteria. Engineering success alone cannot approve training.
4. Only after both real pilots and their 24-case diagnostics pass, use the canonical `freeze` command. Pass that freeze to the 15 formal jobs and audit their outputs. No final-set access is authorized by this document.
5. T1 can then profile the resulting canonical trained checkpoints; T3 owns final paired scoring, uncertainty estimates and the report's research conclusions.

```powershell
python scripts/t2v3_run.py train --config configs/t2/v3_bf16/v3-pilot-fixed-s7917.json --gate results/t1_v31_gate_bf16/gate.json --model-dir $MODEL --output results/v3_runs/v3-pilot-fixed-s7917
python scripts/t2v3_run.py train --config configs/t2/v3_bf16/v3-pilot-shock-s7917.json --gate results/t1_v31_gate_bf16/gate.json --model-dir $MODEL --output results/v3_runs/v3-pilot-shock-s7917
python scripts/t2v3_run.py diagnose --checkpoints results/v3_runs/v3-pilot-fixed-s7917/best.pt results/v3_runs/v3-pilot-shock-s7917/best.pt --gate results/t1_v31_gate_bf16/gate.json --model-dir $MODEL --precision bf16 --output results/v3_diagnosis
python scripts/t2v3_run.py freeze --configs configs/t2/v3_bf16 --runs results/v3_runs --diagnosis results/v3_diagnosis/summary.json --output results/v3_training_freeze.json
```

Formal job argument lists in the queue include the required training freeze. Do not launch all jobs concurrently on the 12 GB GPU.

## Remaining T1 work and schedule

By Tuesday Dec 8: replace the untrained-controller systems sample with profiles of accepted canonical checkpoints once T2 supplies them, then deliver the final system-cost table and verify reproduction against the frozen code. Until those checkpoints exist, that dependency remains open. Dec 9–14 remains buffer for reproduction and report corrections. Tuesday Dec 15 is submission-package verification; the course deadline is Dec 16.
