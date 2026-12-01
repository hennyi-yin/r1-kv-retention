"""Write the factual T2 handoff report from audited released artifacts."""
import json
from pathlib import Path
import statistics

from r1_common import ROOT


def main():
    release = ROOT/"artifacts/t2_v1"
    training = json.loads((release/"training_summary.json").read_text())
    validation = json.loads((release/"validation_summary.json").read_text())
    integrity = json.loads((release/"integrity_audit.json").read_text())
    lines = ["# T2 Completion Report", "", "Date: December 1, 2026. Status: completed under the documented T2 integration bridge.", "",
        "## Deliverables", "",
        "- T2.1: versioned policy, exact feature/action/reward contract, safe checkpoint loader and T1/T3 handoff instructions.",
        "- T2.2: three training regimes with equal case/update counts and matched mean nominal capacity; explicit task, order, policy and action seeds.",
        "- T2.3: real-model short training, reward and action diagnostics, frozen-LLM checks and checkpoint reload tests.",
        "- T2.4: nine completed main runs, configurations, checkpoints, learning curves, seed-level summaries and file hashes.",
        "- T2.5: three additional shock runs masking only the capacity-delta input, with matched training budgets and paired validation analysis.", "",
        "These deliverables do not complete T1 profiling or T3's final/natural-text evaluation. The available T3 proposal was at branch commit `9a0e721`; no shared T1 runtime or T3 case implementation was available. The bridge follows that proposal's prefix-only decision boundary and strict four-digit scorer. A final integration check is still required before treating these checkpoints as results from a different runtime or dataset release.", "",
        "## Training evidence", "",
        "Frozen Qwen3-1.7B BF16; 353 trainable controller parameters; one update per case, 256 cases per run. The main nine runs contribute 2,304 trajectories and the ablation contributes 768, for 3,072 actual model trajectories. No cached response replay is used. Main settings and the last-update checkpoint rule were committed before training and validation.", "",
        "| Run | Correct / 256 (training) | Format failures | Mean nominal capacity | Mean realized prefix occupancy | Controller delta L2 | Runtime (s) |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for r in training["runs"]:
        lines.append(f"| {r['config']['run_id']} | {r['correct']} | {r['format_failures']} | {r['mean_nominal_capacity']:.1f} | {r['mean_realized_prefix_occupancy']:.1f} | {r['controller_delta_l2']:.4f} | {r['wall_seconds']:.1f} |")
    malformed = sum(r["format_failures"] for r in training["runs"])
    lines += ["", f"There were {malformed}/3,072 malformed training continuations. They were scored as incorrect under the predeclared strict rule, not repaired by extracting a number. Exact-match losses therefore include both task errors and format failures. Program/integrity success does not mean every model answer followed the format.", "",
        f"All {integrity['check_count']} integrity checks passed: complete run matrix, trace capacities, source/config/task hashes, strict-score recomputation, frozen model, policy change, checkpoint roundtrip, feature masks and matching case order.", "",
        "Training accuracy is an on-policy learning diagnostic, not held-out performance. Timings describe this implementation and include contention where a separate disjoint worker ran alongside the main process; they are not isolated deployment benchmarks or promised rerun times. Peak allocation is recorded per process in the raw summaries.", "",
        "![Learning curves](../artifacts/t2_v1/figures/learning_curves.png)", "",
        "## Validation-only comparison", "",
        "24 fresh validation cases (8 per target-position stratum) were evaluated on held-out early/late drops. Both have nominal prefix budget 458,752 and, under this aligned-block protocol, mean realized prefix occupancy 316. At query time, early retains 512 tokens while late retains 384 even though both current caps are 512. The timing intervention therefore includes a difference in the final available cache, not a pure information-history effect at equal resident occupancy. All checkpoints are the predeclared last update, with no validation-based seed or checkpoint selection. No final-test cases have been generated or evaluated.", "",
        "| Group | Schedule | Seed accuracies (%) | Mean (%) | Sample SD across seeds (pp) | Format failures / 72 |", "|---|---|---|---:|---:|---:|"]
    for c in validation["cells"]:
        values = ", ".join(f"{x*100:.2f}" for x in c["per_seed_accuracy"])
        lines.append(f"| {c['group']} | {c['schedule']} | {values} | {c['mean_accuracy']*100:.2f} | {c['seed_sample_sd']*100:.2f} | {sum(c['format_failures_per_seed'])} |")
    lines += ["", "| Reference / heuristic | Schedule | Correct / 24 | Format failures / 24 |", "|---|---|---:|---:|"]
    for c in validation["baseline_cells"]:
        lines.append(f"| {c['policy_id']} | {c['schedule_id']} | {c['correct']} | {c['format_failures']} |")
    lines += ["", "Full cache is unconstrained and not part of the same-budget ranking. K-norm uses the largest last-layer block K-RMS as proposed by T3, not the original pilot's minimum-score direction.", "",
        "The current validation does not establish a benefit from shock training: shock minus fixed is -2.78 pp on both schedules, with intervals spanning zero. Explicit capacity delta yields no accuracy change on early drops and -1.39 pp relative to the masked controller on late drops. Fixed and randomized training have small positive early-drop differences relative to initialization, with intervals spanning zero. These are limited validation findings, not final generalization claims.", "",
        "| Contrast | Difference (pp) | Paired case-bootstrap 95% interval (pp) |", "|---|---:|---|"]
    for key, c in validation["contrasts"].items():
        mean = 0.0 if abs(c["mean_pp"]) < 1e-10 else c["mean_pp"]
        lines.append(f"| {key} | {mean:.2f} | [{c['ci95_pp'][0]:.2f}, {c['ci95_pp'][1]:.2f}] |")
    lines += ["", "| Group | Schedule | Mean normalized action entropy | Oldest eligible choice (%) | Newest eligible choice (%) |",
              "|---|---|---:|---:|---:|"]
    for c in validation["cells"]:
        lines.append(f"| {c['group']} | {c['schedule']} | {c['mean_action_normalized_entropy']:.6f} | {c['oldest_eligible_choice_fraction']*100:.1f} | {c['newest_eligible_choice_fraction']*100:.1f} |")
    lines += ["", "Entropy is computed from the policy's categorical distribution; actions during evaluation are greedy. An almost uniform distribution can still induce a consistent extreme-position ranking. Rank fractions pool decisions across cases and seeds and are descriptive, not independent statistical samples."]
    lines += ["", "Intervals use 10,000 paired resamples within position strata after averaging the three fitted policies per case. They are conditional case uncertainty, not uncertainty over the population of possible training seeds. Only three training seeds and 24 validation cases are available; narrow or zero-width intervals from identical observed outputs do not establish policy equivalence.", "",
        "![Validation comparison](../artifacts/t2_v1/figures/validation_accuracy.png)", "",
        "## Interpretation and limits", "",
        "This release establishes a runnable multi-seed training and ablation pipeline, not a new algorithm or a guaranteed RL gain. Inspect validation baselines and intervals rather than treating parameter changes as proof of useful control. All records have similar templates and unknown future targets; position-based retention may already be strong. Features are small and do not include attention scores or semantic query information.", "",
        "The ablation removes only the explicit capacity-delta feature. Current capacity, occupancy and the retained state can still reflect prior shocks. It does not test complete removal of history or a recurrent controller. Equal mean nominal capacity also does not ensure equal actual occupancy, eviction counts or trajectory lengths; the training table makes that confound visible. Physical deletion means deleted KV entries are not reinserted; retained hidden states may still encode information about earlier deleted tokens.", "",
        "Final generalization, the complete T3 five-schedule matrix, SQuAD/natural-text evaluation and production runtime claims remain outside this T2 delivery. A T1/T3 integration run must verify prompt version, scorer, evidence spans, feature scaling, eligible groups, query freeze and checkpoint IDs. Any protocol changes need a new version, not silent checkpoint relabeling.", "",
        "## Separately published T2 branch", "",
        "A final fetch found a new team T2 branch at `02b0f0d`, published after these runs began. Its prefix-v2 pilots and candidate 8,192-episode, batch-32 matrix differ from this BF16, 256-episode-per-run study. This release does not complete or populate that other matrix. A pinned-code inference smoke passed on the same two validation inputs, but this does not establish dataset or precision equivalence. See [protocol comparison and integration evidence](T2_BRANCH_COMPARISON.md). Both branches are preserved for team review.", "",
        "## Reproduce and load", "",
        "See [T2 protocol](T2_PROTOCOL.md) for features and boundary rules. Install CUDA-enabled PyTorch as in the README, then `pip install -r requirements-t2-analysis.txt`. The release records the actual environment.", "",
        "```powershell",
        "python -m unittest discover -s tests -v",
        "python scripts/t2_train.py --smoke --output results/new_smoke",
        "python scripts/t2_train.py --output results/new_main",
        "python scripts/t2_validate.py --training-root results/new_main --output results/new_validation",
        "python scripts/t2_audit.py --root results/new_main",
        "python scripts/t2_analyze.py --training-root results/new_main --validation-root results/new_validation --release artifacts/new_release",
        "```", "",
        "Use fresh output directories for new configurations. A completed unchanged training run is reused only after provenance/hash checks; an interrupted run requires a new directory. Never run a second process on an overlapping run ID. Optional disjoint ablation execution is documented in `t2_ablation_worker.py`.", "",
        "```python", "import sys", "sys.path.insert(0, 'scripts')",
        "from t2_policy import load_policy",
        "policy, checkpoint = load_policy('artifacts/t2_v1/checkpoints/shock_seed7917.pt', device='cuda')",
        "logits = policy(candidate_features)  # [eligible blocks, 9], exact protocol features",
        "```", "",
        "[Checkpoint index](../artifacts/t2_v1/checkpoint_index.json) maps policy IDs, training settings, seeds, configurations and hashes. Compressed raw trajectories, case/label manifests, learning records and plots are in `artifacts/t2_v1/`. Historical failed prompt-tokenization attempt preceded training; both successful short runs are preserved separately from the 3,072 main/ablation trajectories.", ""]
    (ROOT/"docs/T2_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote docs/T2_REPORT.md")


if __name__ == "__main__":
    main()
