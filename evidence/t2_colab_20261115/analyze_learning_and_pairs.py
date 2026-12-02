"""Post-hoc diagnostics of the archived validation pilot; no GPU or new rollouts."""
import argparse
import json
from pathlib import Path


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def analyze(root, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    regimes = ["fixed", "episode_random", "shock"]
    schedules = ["fixed_384", "shock_train", "early_ood", "late_ood"]
    outcomes, training = {}, {}
    for regime in regimes:
        run = root / "runs" / f"m2-{regime}-s7917"
        episodes = records(run / "episodes.jsonl")
        learning = records(run / "learning.jsonl")
        validation = records(run / "validation.jsonl")
        assert len(episodes) == 96 and len(learning) == 12
        assert [v["update"] for v in validation] == [0, 4, 8, 12]
        assert [e["target_index"] for e in episodes] == [i % 32 for i in range(96)]
        training[regime] = {
            "validation": validation,
            "rewards_by_32_episode_cycle": [sum(e["reward"] for e in episodes[i:i+32])/32 for i in [0, 32, 64]],
            "reward_by_target_position_quartile": [sum(e["reward"] for e in episodes if e["target_index"]//8 == i)/24 for i in range(4)],
            "context_tokens": sum(e["context_tokens"] for e in episodes),
            "eviction_decisions": sum(e["decision_count"] for e in episodes),
            "entropy_first_last": [learning[0]["entropy"], learning[-1]["entropy"]],
            "grad_norm_range": [min(r["grad_norm_preclip"] for r in learning), max(r["grad_norm_preclip"] for r in learning)],
        }
        for r in records(root / "evaluation" / regime / "episodes.jsonl"):
            label = regime if r["method"] == "policy" else r["method"]
            outcomes.setdefault((label, r["schedule_id"]), {})[r["case_id"]] = r

    comparisons = {}
    for a, b in [("fixed", "episode_random"), ("shock", "episode_random"), ("shock", "recent")]:
        comparison = comparisons[f"{a}_minus_{b}"] = {}
        for schedule in schedules:
            left, right = outcomes[a, schedule], outcomes[b, schedule]
            assert left.keys() == right.keys() and len(left) == 32
            comparison[schedule] = {
                "wins": [c for c in sorted(left) if left[c]["correct"] and not right[c]["correct"]],
                "losses": [c for c in sorted(left) if not left[c]["correct"] and right[c]["correct"]],
                "identical_generated_texts": sum(left[c]["text"] == right[c]["text"] for c in left),
            }
    position = {}
    for method in regimes + ["recent", "norm", "random", "full"]:
        position[method] = {}
        for schedule in ["early_ood", "late_ood"]:
            rows = list(outcomes[method, schedule].values())
            groups = [[r for r in rows if r["target_index"]//8 == i] for i in range(4)]
            assert all(len(g) == 8 for g in groups)
            position[method][schedule] = [sum(r["correct"] for r in group) for group in groups]
    result = {"scope": "post-hoc validation diagnostics; not independent test inference",
              "training": training, "paired_predictions": comparisons,
              "correct_by_target_position_quartile_n8_each": position,
              "warning": "Equal generated outputs do not establish equal eviction actions; candidate-normalized entropy and ranking margins were not logged."}
    output.mkdir(parents=True, exist_ok=True)
    (output / "learning_and_pairs.json").write_text(json.dumps(result, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for regime in regimes:
        validation = training[regime]["validation"]
        axes[0].plot([v["update"] for v in validation], [100*v["score"] for v in validation], marker="o", label=regime)
        axes[1].plot([1, 2, 3], [100*r for r in training[regime]["rewards_by_32_episode_cycle"]], marker="o", label=regime)
    axes[0].set(xlabel="Policy updates", ylabel="Extracted-code EM (%)", xticks=[0, 4, 8, 12], ylim=(35, 65), title="Selection validation: 32 cases x 2 schedules")
    axes[1].set(xlabel="32-episode training cycle", ylabel="Sampled training reward (%)", xticks=[1, 2, 3], ylim=(0, 100), title="Each cycle covers all 32 target positions")
    for ax in axes:
        ax.grid(alpha=.25)
    axes[1].legend()
    fig.suptitle("M2 pilot learning diagnostics: one seed; no convergence claim", fontsize=11)
    fig.tight_layout()
    fig.savefig(output / "learning_diagnostics.png", dpi=180)
    plt.close(fig)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.root, args.output)
    print(json.dumps({"regimes": list(result["training"]), "comparisons": list(result["paired_predictions"])}, indent=2))
