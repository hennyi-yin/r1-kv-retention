# T1 artifact verification and reproduction

Use the repository revision tagged `t1-v31-delivery-20261209` or the T1 delivery PR. Execution sources are pinned by the manifest; the delivered tools do not modify training or final statistics.

## Fetch and verify without a GPU

The repository is private. Download assets through an authenticated GitHub session, or use the existing Git credential helper:

```powershell
python tools/t1_delivery.py verify
python tools/t1_delivery.py fetch --extract
python tools/t1_delivery.py verify --archives results/t1_release_downloads --full
```

`fetch` downloads the release assets, checks compressed SHA256/size and every uncompressed entry, and restores only `results/` paths. It rejects duplicate/traversing paths and will not overwrite a different existing file. The credentials are kept in memory and are not printed or saved. A matching existing file is reused. Full verification requires a Windows/PyTorch environment compatible with T2's strict projection regeneration; it audits all 15 raw runs, all checkpoint hashes, final coverage and every cost-cell hash. It does not execute the model or run statistical analysis.

For T3 analysis only, `final-scored.zip` contains `scored.jsonl`, all 12 run configurations, coverage and the execution binding. It extracts to `results/t1_final_v31_20261208/`. Full raw predictions are separate in `final-raw.zip`. Training archives are split by main-policy seed and by ablation/control stage; `training-records.zip` carries queue/recovery records. `trained-system-costs.zip` contains all original profiling cells.

For inference-only checkpoint transfer, extract `artifacts/t1_delivery_20261209/checkpoints.zip` and use the three indexes under `artifacts/t1_delivery_20261209/indexes/` with `--checkpoint-root <extracted>/checkpoints`. All initial/best/final files are present. This small bundle is not a substitute for the raw update journals needed by canonical training verification.

## Canonical preflight and coverage

Set the pinned local model directory. Materialize only from existing frozen manifests; do not regenerate decisions or write a new final plan:

```powershell
$env:R1_MODEL_DIR = 'C:/path/to/pinned-Qwen3-1.7B'
python scripts/t3_taskp.py materialize-final
python scripts/t3_tasku.py materialize-final
# Requires the canonical SQuAD dev-v1.1 file at data/raw/squad-dev-v1.1.json:
python scripts/t3_run.py materialize-final
python scripts/t3_v3_run.py preflight --plan artifacts/t3_v3/final_plan.json --index main=results/t1_formal_v31_20261207/main_index.json --index ablation=results/t1_formal_v31_20261207/ablation_index.json --index control=results/t1_formal_v31_20261207/control_index.json --checkpoint-root results/t1_formal_v31_20261207/runs
```

The SQuAD raw SHA256 is `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`. The dataset source is recorded in `scripts/t3/data.py`. Materializers refuse any frozen input/label/case/context hash mismatch. The final plan already fixes 20,544 jobs and 18 real slots; no pilot stand-ins are allowed.

To repeat model execution, choose a fresh output directory and pass the same plan/index arguments to `scripts/t3_v3_run.py run`, with `--allow-final --shard i/12` for each of the 12 shards. Each shard must use its own directory. Use the copied executed driver for the original exact sequence and command arguments; its machine-specific paths are evidence, not automatically rewritten. Do not re-run to tune methods on final results.

## Repeat a small trained-policy reference or full system costs

The original executed profiler is retained byte-for-byte under `artifacts/t1_delivery_20261209/drivers/`. `tools/t1_profile.py` differs only by model/gate/run-root overrides so it can be run in another checkout. Its new output has its own harness hash; original measurements are never relabeled as produced by this wrapper.

```powershell
python tools/t1_profile.py --model-dir $env:R1_MODEL_DIR --gate artifacts/t1_delivery_20261209/evidence/gate.json --run-root results/t1_formal_v31_20261207 --output results/t1_reference_fresh --tiny
# Full 1,070-cell validation systems study, using a fresh output:
python tools/t1_profile.py --model-dir $env:R1_MODEL_DIR --gate artifacts/t1_delivery_20261209/evidence/gate.json --run-root results/t1_formal_v31_20261207 --output results/t1_costs_fresh
```

The archived gate is bound to the original RTX 5070, Python 3.12.14, torch 2.11.0+cu128 and transformers 4.57.6 numerical environment. On a different compatible device/environment, generate a fresh actual-BF16 gate with `scripts/t2v3_run.py gate --model-dir ... --precision bf16 --output results/local_bf16_gate`, and pass its `gate.json`. Never edit gate hashes or relax projection/numerical thresholds. A different CPU projection implementation can be refused by the strict loader; use a compatible environment rather than changing checkpoints.

The tiny reference has six episodes, including warmups, and was freshly re-run during packaging: positions, generated token IDs and answers match the original six episodes. Timings are measured anew and are not expected to be identical. The full profile uses validation only; it does not score final accuracy. For incomplete cost attempts, use a fresh output so kernel warmups are performed again. GPU exclusivity was not guaranteed for the delivered timing sample.

T3's statistical analysis is intentionally not run by these tools. Its input is the scored file plus all 12 `run_config_*.json` files; T2's input is the raw per-run learning and validation records. Their predeclared analysis choices remain unchanged.

## Published-release restore acceptance

After publication, the release tag `t1-v31-delivery-20261209` was fetched and checked out in an isolated local clone with no existing experiment results. The clone used the execution machine's existing repository-local Git credential helper; private-repository access requires a working authenticated helper on the receiving machine.

The documented `fetch --extract` command downloaded all nine raw-data assets from GitHub and verified their compressed hashes and every restored entry. The subsequent `verify --archives <download-directory> --full` command passed: 43 delivery files, 2,079 archived entries, all 15 canonical training audits, all checkpoint hashes, final coverage and cost-cell integrity. No model execution or statistical analysis was performed during restoration. This acceptance record was added after publication; the release tag and its assets remain unchanged.
