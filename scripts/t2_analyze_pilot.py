"""Audit and summarize a saved Colab M2 validation pilot, never final-test data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

REGIMES = ["fixed", "episode_random", "shock"]
SCHEDULES = ["fixed_384", "shock_train", "early_ood", "late_ood"]
BASELINES = ["recent", "norm", "random", "full"]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inspect(root):
    """Reject incomplete joins, changed tasks, bad budgets, or wrong checkpoints."""
    root = Path(root)
    audit = read(root / "m2_audit.json")
    if not audit.get("pass") or audit.get("complete_real_runs") != 3:
        raise ValueError("Three audited real training runs are required")
    outcomes, task_hashes, budgets, costs, integrity = {}, {}, {}, [], {}
    expected_cases = None
    provenance = {}
    for regime in REGIMES:
        run = root / "runs" / ("m2-" + regime + "-s7917")
        config = read(run / "config.json")
        if config["regime"] != regime or config["episodes"] != 96 or config["policy_seed"] != 7917:
            raise ValueError("Unexpected M2 pilot training configuration")
        integrity[regime] = read(run / "integrity.json")
        if not integrity[regime].get("pass"):
            raise ValueError("Training integrity failed")
        checkpoint_sha = sha(run / "best.pt")
        eval_dir = root / "evaluation" / regime
        summary = read(eval_dir / "summary.json")
        methods = ["policy"] + (BASELINES if regime == "shock" else [])
        expected_keys = {(s, m) for s in SCHEDULES for m in methods}
        if summary["split"] != "validation" or summary["backend"]["backend"] != "qwen_cuda":
            raise ValueError("Only real CUDA validation data belong in this pilot table")
        if {(r["schedule_id"], r["method"]) for r in summary["rows"]} != expected_keys:
            raise ValueError("Incomplete summary matrix")
        records = [json.loads(line) for line in (eval_dir / "episodes.jsonl").read_text().splitlines()]
        grouped = {}
        for record in records:
            schedule, method, case = record["schedule_id"], record["method"], record["case_id"]
            if (schedule, method) not in expected_keys or record["split"] != "validation":
                raise ValueError("Unexpected schedule/method/split")
            if record["scorer_version"] != "synthetic-extracted-code-v1":
                raise ValueError("Scorer mismatch")
            if record["checkpoint_sha256"] != checkpoint_sha:
                raise ValueError("Evaluation checkpoint hash mismatch")
            key = (schedule, method)
            if case in grouped.setdefault(key, {}):
                raise ValueError("Duplicate case in a matched comparison")
            score = float(record["correct"])
            if score != float(record["reward"]):
                raise ValueError("Scorer/reward disagreement")
            grouped[key][case] = score
            content_hash = record["case_content_sha256"]
            if case in task_hashes and task_hashes[case] != content_hash:
                raise ValueError("Methods did not receive identical task content")
            task_hashes[case] = content_hash
            stats = record["schedule_stats"]
            budget = (stats["minimum"], stats["maximum"], stats["weighted_budget"], stats["tokens"])
            budget_key = (case, schedule)
            if budget_key in budgets and budgets[budget_key] != budget:
                raise ValueError("Methods did not receive identical nominal budgets")
            budgets[budget_key] = budget
            if not record["no_resurrection"]:
                raise ValueError("Resurrection found")
            if method != "full" and any(r["resident"] > r["capacity"] or
                r["before_forward_resident"] > r["capacity"] for r in record["trace"]):
                raise ValueError("Resident capacity violation")
            label = regime if method == "policy" else method
            costs.append({"policy": label, "schedule_id": schedule, "case_id": case,
                          "seconds": record["seconds"]})
        for row in summary["rows"]:
            values = grouped[(row["schedule_id"], row["method"])]
            if len(values) != 32 or row["n"] != 32:
                raise ValueError("Expected exactly 32 distinct validation cases per cell")
            if abs(sum(values.values()) / 32 - row["accuracy"]) > 1e-12:
                raise ValueError("Summary disagrees with saved predictions")
            cases = set(values)
            if expected_cases is None:
                expected_cases = cases
            if cases != expected_cases:
                raise ValueError("Unmatched cases")
            label = regime if row["method"] == "policy" else row["method"]
            outcomes[(label, row["schedule_id"])] = values
        provenance[regime] = {"config_sha256": sha(run / "config.json"),
                              "checkpoint_sha256": checkpoint_sha,
                              "episodes_sha256": sha(eval_dir / "episodes.jsonl"),
                              "backend": summary["backend"]}
    for case in expected_cases:
        if budgets[(case, "early_ood")] != budgets[(case, "late_ood")]:
            raise ValueError("Early/late token-weighted budgets differ")
        if len({outcomes[("full", schedule)][case] for schedule in SCHEDULES}) != 1:
            raise ValueError("Full-cache correctness changes despite identical chunk boundaries")
    return outcomes, integrity, costs, provenance


def summarize(root, output, plots=True):
    import numpy as np
    outcomes, integrity, costs, provenance = inspect(root)
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    labels = REGIMES + BASELINES
    rows = [{"policy": label, "schedule_id": schedule, "n": 32,
             "accuracy": sum(outcomes[(label, schedule)].values()) / 32}
            for label in labels for schedule in SCHEDULES]
    with (output / "validation_table.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    cases = sorted(outcomes[("shock", "early_ood")])
    rng = np.random.default_rng(601121)
    resamples = rng.integers(0, len(cases), size=(10000, len(cases)))
    def interval(values):
        values = np.asarray(values)
        lo, hi = np.quantile(values[resamples].mean(axis=1), [.025, .975])
        return {"estimate": float(values.mean()), "case_bootstrap_95_ci": [float(lo), float(hi)],
                "interpretation": "Descriptive bootstrap percentiles on reused validation data; not a confidence guarantee.",
                "degenerate_empirical_distribution": bool(np.ptp(values) == 0),
                "valid_for_equivalence_claim": False}
    primary = interval([sum(outcomes[("shock", s)][c] - outcomes[("episode_random", s)][c]
                            for s in ["early_ood", "late_ood"]) / 2 for c in cases])
    timing = {label: interval([outcomes[(label, "early_ood")][c] - outcomes[(label, "late_ood")][c]
                              for c in cases]) for label in labels}
    report = {"scope": "EXPLORATORY VALIDATION PILOT; not final test or a multi-seed result",
              "independent_cases": len(cases), "policy_training_seeds": [7917],
              "eval_episodes": len(costs), "primary_shock_minus_episode_random": primary,
              "timing_early_minus_late": timing, "training_integrity": integrity,
              "bootstrap_seed": 601121, "bootstrap_replicates": 10000,
              "inference_warning": "These validation cases were used for checkpoint selection. Intervals are descriptive only; final-test inference and seed uncertainty remain pending. A zero-width bootstrap interval cannot establish equivalence.",
              "provenance": provenance, "analysis_script_sha256": sha(__file__),
              "label_rule": "Training regime is read from config.json; legacy episode.regime is not used."}
    (output / "pilot_analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        matrix = np.array([[sum(outcomes[(label, s)].values()) / 32 for s in SCHEDULES] for label in labels])
        fig, ax = plt.subplots(figsize=(8, 4.8))
        plot = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_xticks(range(4), ["Fixed 384", "Training shock", "Early OOD", "Late OOD"])
        ax.set_yticks(range(7), ["RL: fixed", "RL: episode random", "RL: shock", "Sink + recent", "K-norm", "Random", "Full cache (reference)"])
        for i in range(7):
            for j in range(4):
                ax.text(j, i, f"{matrix[i,j]:.1%}", ha="center", va="center", color="white" if matrix[i,j] > .65 else "black")
        ax.set_title("M2 validation pilot: extracted-code EM\n32 matched cases; one training seed; not final test", fontsize=11)
        fig.colorbar(plot, ax=ax, label="Extracted-code EM")
        fig.tight_layout(); fig.savefig(output / "validation_table.png", dpi=180); plt.close(fig)
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for i, label in enumerate(labels):
            item = timing[label]; value = item["estimate"]; lo, hi = item["case_bootstrap_95_ci"]
            ax.errorbar(value * 100, i, xerr=[[(value-lo)*100], [(hi-value)*100]], fmt="o", capsize=4)
        ax.axvline(0, color="gray", linestyle="--", linewidth=1)
        ax.set_yticks(range(7), labels); ax.invert_yaxis()
        ax.set_xlabel("Early minus late extracted-code EM (percentage points)")
        ax.set_title("Matched-budget timing: validation only\nDescriptive case bootstrap; validation reused for selection", fontsize=11)
        fig.tight_layout(); fig.savefig(output / "timing_pilot.png", dpi=180); plt.close(fig)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    result = summarize(args.root, args.output, plots=not args.no_plots)
    print(json.dumps({k: result[k] for k in ["scope", "independent_cases", "eval_episodes", "primary_shock_minus_episode_random"]}, indent=2))
