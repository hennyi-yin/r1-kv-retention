"""Descriptive T2 analysis of the frozen 15-run delivery; no training or new tests on final.

python tools/t2_training_analysis.py --output artifacts/t2_final_20261209
The separate B5 audit must verify the original checkpoints/journals first. This
reader checks the declared matrix and log coverage, records input hashes, and
never selects a checkpoint or changes the frozen T3 analysis.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics as S
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (7917, 15511, 29009)
REGIMES = ("fixed", "episode_random", "shock")
STAGES = {"main": 9, "ablation": 3, "control": 3}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(values):
    values = list(values)
    return {"mean": S.mean(values), "seed_sd": S.stdev(values) if len(values) > 1 else None,
            "min": min(values), "max": max(values), "n_seeds": len(values)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_run(folder, declared):
    config = read(folder / "config.json")
    manifest = read(folder / "manifest.json")
    integrity = read(folder / "integrity.json")
    learning, validation = rows(folder / "learning.jsonl"), rows(folder / "validation.jsonl")
    require(config == declared == manifest["config"], "Run differs from frozen configuration")
    require(manifest["status"] == "complete" and integrity["pass"], "Incomplete or failed run")
    require(config["updates"] == 48 and config["cases_per_update"] == 8 and config["group_size"] == 4,
            "Wrong training budget")
    require(config["precision"] == "bf16" and manifest["backend"]["precision"] == "bf16", "Wrong precision")
    require(config["validation_schedules"] == ["fixed_448", "id_shock"], "Final schedule used for selection")
    require([x["update"] for x in learning] == list(range(1, 49)), "Missing/duplicate learning updates")
    require([x["update"] for x in validation] == list(range(0, 49, 8)), "Missing/duplicate validation updates")
    require(all(0 <= x["score"] <= 1 and math.isfinite(x["score"]) for x in validation), "Invalid validation")
    for r in learning:
        require(r["episodes"] == r["update"] * 32 and r["optimizer_steps_this_update"] == 1,
                "Wrong episode or optimizer count")
        require(all(math.isfinite(r[k]) for k in ["proxy_reward_mean", "group_signal_fraction", "normalized_entropy",
                                                "policy_loss", "entropy_loss", "grad_norm_preclip", "grad_norm_postclip"]),
                "Nonfinite learning metric")
    chosen = max(validation[1:], key=lambda x: x["score"])  # earliest trained maximum, never initial
    require(chosen["update"] == integrity["best_update"] and chosen["score"] == integrity["best_validation"],
            "Wrong selected checkpoint")
    require(integrity["train_episodes"] == 1536 and integrity["case_groups"] == 384
            and integrity["optimizer_steps"] == integrity["journal_updates_verified"] == 48, "Wrong totals")
    require(all(integrity[k] for k in ["finite_gradients", "checkpoint_logits_identical", "projection_unchanged",
                                       "backend_weights_unchanged", "backend_frozen_no_grads", "real_model"]),
            "Integrity failure")
    require(all(integrity[k] == 0 for k in ["training_generated_tokens", "query_policy_calls", "query_evictions"]),
            "Prefix-only boundary failure")
    first, last = learning[:8], learning[-8:]
    mean = lambda rs, key: S.mean(r[key] for r in rs)
    summary = {"run_id": config["run_id"], "stage": config["stage"], "regime": config["regime"],
               "task": config["task_id"], "seed": config["policy_seed"], "updates": 48, "rollouts": 1536,
               "case_groups": 384, "unique_train_cases": integrity["unique_train_cases"],
               "initial_validation": validation[0]["score"], "best_validation": chosen["score"],
               "best_update": chosen["update"], "final_validation": validation[-1]["score"],
               "validation_gain": chosen["score"] - validation[0]["score"],
               "proxy_first8": mean(first, "proxy_reward_mean"), "proxy_last8": mean(last, "proxy_reward_mean"),
               "signal_first8": mean(first, "group_signal_fraction"), "signal_last8": mean(last, "group_signal_fraction"),
               "signal_all": mean(learning, "group_signal_fraction"),
               "zero_signal_updates": sum(r["group_signal_fraction"] == 0 for r in learning),
               "entropy_first8": mean(first, "normalized_entropy"), "entropy_last8": mean(last, "normalized_entropy"),
               "max_grad_preclip": max(r["grad_norm_preclip"] for r in learning),
               "max_grad_postclip": max(r["grad_norm_postclip"] for r in learning),
               "controller_delta_l2": integrity["controller_delta_l2"],
               "nominal_capacity": integrity["nominal_token_weighted_capacity"],
               "actual_occupancy": integrity["realized_token_weighted_occupancy"]}
    return summary, learning, validation


def final_seed_rows(analysis):
    groups = defaultdict(dict)
    for key, cell in analysis["main_table"].items():
        task, label, schedule = key.split("|")
        if "per_seed" not in cell:
            continue
        require(set(map(int, cell["per_seed"])) == set(SEEDS), "Missing final training seed")
        require(cell["cases"] == 96, "Wrong final case count")
        for seed, em in cell["per_seed"].items():
            groups[(task, label, int(seed))][schedule] = em
    out = []
    for (task, label, seed), scores in sorted(groups.items()):
        require({"early_drop", "late_drop", "fixed_448"} <= scores.keys(), "Missing paired final schedules")
        out.append({"task": task, "method": label, "seed": seed,
                    "early_drop": scores["early_drop"], "late_drop": scores["late_drop"],
                    "early_late_mean": (scores["early_drop"] + scores["late_drop"]) / 2,
                    "early_minus_late": scores["early_drop"] - scores["late_drop"],
                    "fixed_448": scores["fixed_448"]})
    return out


def write_csv(path, data):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def figures(out, curves, validations, seed_final):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {7917: "#0072B2", 15511: "#D55E00", 29009: "#009E73"}
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), sharex=True)
    for i, regime in enumerate(REGIMES):
        for seed in SEEDS:
            rid = f"v3-main-{regime}-s{seed}"
            a, b = curves[rid], validations[rid]
            axes[i, 0].plot([r["update"] for r in a], [r["proxy_reward_mean"] for r in a], color=colors[seed], label=str(seed))
            axes[i, 1].plot([r["update"] for r in b], [r["score"] for r in b], color=colors[seed], marker="o", label=str(seed))
        for ax, metric in zip(axes[i], ["Training proxy (not EM)", "ID validation generated EM"]):
            ax.set_title(f"{regime}: {metric}"); ax.set_ylim(0, 1.03); ax.grid(alpha=.2)
            ax.set_xlabel("Optimizer update"); ax.legend(title="Policy seed", fontsize=8)
    fig.suptitle("Task P: all nine formal training runs; same frozen budget")
    fig.tight_layout(); fig.savefig(out / "main_learning_curves.png", dpi=170); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for seed in SEEDS:
        for stage, style in [("main", "-"), ("ablation", "--")]:
            rid = f"v3-{stage}-shock-s{seed}"; v = validations[rid]
            axes[0].plot([r["update"] for r in v], [r["score"] for r in v], color=colors[seed], linestyle=style,
                         label=f"{seed} {'full' if stage == 'main' else 'projection masked'}")
        vals = [next(r["early_late_mean"] for r in seed_final if r["task"] == "synthetic_priority"
                     and r["method"] == label and r["seed"] == seed)
                for label in ["rl:main:shock", "rl:ablation:shock"]]
        axes[1].plot([0, 1], vals, color=colors[seed], marker="o", label=str(seed))
        rid = f"v3-control-fixed-s{seed}"; v = validations[rid]
        axes[2].plot([r["update"] for r in v], [r["score"] for r in v], color=colors[seed], marker="o", label=str(seed))
    axes[0].set_title("Task P: ID validation"); axes[0].set_xlabel("Optimizer update")
    axes[1].set_title("Task P: final early/late mean (descriptive)")
    axes[1].set_xticks([0, 1], ["Full features", "Projection masked"])
    axes[2].set_title("Task U control: ID validation"); axes[2].set_xlabel("Optimizer update")
    for ax in axes:
        ax.set_ylim(0, 1.03); ax.set_ylabel("Generated EM"); ax.grid(alpha=.2); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "ablation_control.png", dpi=170); plt.close(fig)


def build(run_root, output, root=ROOT, plot=True):
    inputs = {}
    def record(path):
        try: name = path.relative_to(root).as_posix()
        except ValueError: name = str(path.resolve())
        inputs[name] = sha(path)
    all_runs, curves, validations, seen = [], {}, {}, set()
    for stage, count in STAGES.items():
        path = run_root / f"{stage}_index.json"; record(path); index = read(path)
        require(index["pass"] and index["expected"] == index["complete_real_runs"] == count
                and len(index["checkpoints"]) == count, "Incomplete stage index")
        expected = {(r, s) for r in (REGIMES if stage == "main" else ["shock" if stage == "ablation" else "fixed"])
                    for s in SEEDS}
        require({(c["training_setting"], c["policy_seed"]) for c in index["checkpoints"]} == expected, "Wrong seed matrix")
        for c in index["checkpoints"]:
            rid = c["run_id"]; require(rid not in seen, "Duplicate run"); seen.add(rid)
            folder = run_root / "runs" / rid
            config_path = root / "configs/t2/v3_bf16" / (rid + ".json"); record(config_path)
            config = read(config_path)
            require(config["stage"] == stage and config["policy_seed"] == c["policy_seed"], "Stage/seed mismatch")
            r, learning, validation = load_run(folder, config)
            require(c["selection_update"] == r["best_update"], "Index selected update mismatch")
            for f in ["config.json", "manifest.json", "integrity.json", "learning.jsonl", "validation.jsonl"]:
                record(folder / f)
            all_runs.append(r); curves[rid] = learning; validations[rid] = validation
    analysis_path = root / "artifacts/t3_v3/final/analysis.json"; record(analysis_path)
    spec_path = root / "artifacts/t3_v3/analysis_spec.json"; record(spec_path)
    analysis, spec = read(analysis_path), read(spec_path)
    canonical = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    require(analysis["spec_hash"] == "sha256:" + canonical, "Wrong frozen analysis spec")
    final = final_seed_rows(analysis)
    summaries = {}
    for stage, regime in sorted({(r["stage"], r["regime"]) for r in all_runs}):
        subset = [r for r in all_runs if (r["stage"], r["regime"]) == (stage, regime)]
        summaries[f"{stage}:{regime}"] = {k: stats(r[k] for r in subset) for k in
            ["initial_validation", "best_validation", "final_validation", "validation_gain", "proxy_first8", "proxy_last8",
             "signal_all", "entropy_first8", "entropy_last8", "nominal_capacity", "actual_occupancy"]}
    paired = {}
    for seed in SEEDS:
        a = next(r for r in all_runs if r["run_id"] == f"v3-main-shock-s{seed}")
        b = next(r for r in all_runs if r["run_id"] == f"v3-ablation-shock-s{seed}")
        paired[str(seed)] = {"best_ID_validation_full_minus_masked": a["best_validation"] - b["best_validation"],
                            "final_update_ID_validation_full_minus_masked": a["final_validation"] - b["final_validation"]}
    final_summaries = {}
    for task, label in sorted({(r["task"], r["method"]) for r in final}):
        subset = [r for r in final if (r["task"], r["method"]) == (task, label)]
        final_summaries[f"{task}|{label}"] = {k: stats(r[k] for r in subset) for k in
            ["early_drop", "late_drop", "early_late_mean", "early_minus_late", "fixed_448"]}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "per_run.csv", all_runs)
    write_csv(output / "final_per_seed.csv", final)
    write_csv(output / "learning_curves.csv", [{"run_id": rid, **r} for rid, rs in sorted(curves.items()) for r in rs])
    write_csv(output / "validation_curves.csv", [{"run_id": rid, **r} for rid, rs in sorted(validations.items()) for r in rs])
    if plot: figures(output, curves, validations, final)
    result = {"schema": "t2-final-training-analysis-v1", "scope": "descriptive, frozen runs; no new final tests or selection",
              "training_runs": 15, "optimizer_updates": 720, "training_rollouts": 23040,
              "cases_per_run": 256, "groups_per_run": 384, "rollouts_per_group": 4,
              "validation_cases_per_task": 24, "validation_times": [0, 8, 16, 24, 32, 40, 48],
              "reporting_windows": "first 8 and last 8 updates; descriptive only",
              "run_summaries": summaries, "paired_ablation_ID_differences": paired,
              "final_seed_summaries": final_summaries,
              "frozen_final_contrasts": analysis["holm_family"] + analysis["task_u_equivalence"],
              "seed_note": "Sample SD across three policy seeds, not SE or a confidence interval. No rollout pseudoreplication.",
              "ablation_note": "Masks 16 projection features; retains K/V RMS, positional and budget/history features.",
              "inputs_sha256": inputs, "generator_sha256": sha(Path(__file__)),
              "outputs_sha256": {p.name: sha(p) for p in sorted(output.iterdir())
                                  if p.suffix in [".csv", ".png"]}}
    (output / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-root", type=Path, default=ROOT / "results/t1_formal_v31_20261207")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(); result = build(a.run_root, a.output)
    print(json.dumps({k: result[k] for k in ["training_runs", "optimizer_updates", "training_rollouts", "run_summaries"]}, indent=2))
