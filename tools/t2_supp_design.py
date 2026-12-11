"""Prepare the new-seed matrix and run explicit planning sensitivity/budget checks.

Does not train, select policies/trajectories, open supplementary final, or claim
empirical power on unseen development policy predictions.
"""
import argparse
import copy
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from t2v3.contract import matrix, source_identity, validate
from t2v3.data import data_provenance
from t2.protocol import digest
from t3.common import load_json, obj_hash
import t3_supp as T3
from t2_supp_stats import GROUPS, CONTRASTS, signs, holm

ART = ROOT / "artifacts/t2_supp_20261210"
CONFIG = ROOT / "configs/t2/supp_20261210"
ORIGINAL_SEEDS = [7917, 15511, 29009]
EXPERIMENT = "t2-supp-v1-20261210"
NEW_SEEDS = [int(hashlib.sha256(f"{EXPERIMENT}:policy:{i}".encode()).hexdigest()[:8], 16) % (2**31 - 70001) + 1 for i in range(5)]


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare():
    spec = load_json(T3.SPEC)
    trajectories, checks = T3.check_trajectories(spec)
    if T3.FREEZE.exists(): raise ValueError("Do not change a frozen supplementary experiment")
    if len(set(ORIGINAL_SEEDS + NEW_SEEDS)) != 8: raise ValueError("Seed collision")
    parent = ROOT / "artifacts/t2_v31_freeze_20261206/training_freeze.json"
    if load_json(parent)["source"] != source_identity(): raise ValueError("Original bound source changed")
    jobs = []
    for group in GROUPS:
        stage = "ablation" if group == "projection_masked" else "main"
        regime = "shock" if group == "projection_masked" else group
        template = next(c for c in matrix(stage) if c["regime"] == regime)
        old_index = ROOT / f"artifacts/t1_delivery_20261209/indexes/{stage}_index.json"
        index = load_json(old_index)
        for seed in ORIGINAL_SEEDS + NEW_SEEDS:
            config = copy.deepcopy(template)
            config.update(policy_seed=seed, action_seed=seed + 70000, run_id=f"v3-{stage}-{regime}-s{seed}")
            validate(config)
            entry = {"group": group, "seed": seed, "run_id": config["run_id"], "stage": stage,
                     "config": config, "config_sha256": digest(config), "data_artifacts": data_provenance(config),
                     "origin": "reuse_original" if seed in ORIGINAL_SEEDS else "new_training"}
            if seed in ORIGINAL_SEEDS:
                old = next(c for c in index["checkpoints"] if c["run_id"] == config["run_id"])
                if not index["pass"] or old["config_sha256"] != entry["config_sha256"]:
                    raise ValueError("Reused checkpoint differs from frozen training config")
                entry["reused_index"] = old_index.relative_to(ROOT).as_posix()
                entry["reused_index_sha256"] = sha(old_index)
                entry["reused_checkpoint"] = old
            else:
                path = CONFIG / (config["run_id"] + ".json")
                dump(path, config); entry["config_path"] = path.relative_to(ROOT).as_posix()
            jobs.append(entry)
    result = {"schema": "t2-supp-training-matrix-v1", "experiment": EXPERIMENT, "groups": GROUPS,
              "original_seeds": ORIGINAL_SEEDS, "new_seeds": NEW_SEEDS,
              "new_seed_rule": "First 8 hex SHA256(experiment + ':policy:' + i), modulo (2**31-70001), plus 1; i=0..4",
              "total_seeds": 8, "expected_checkpoints": 32, "reused": 12, "new_runs": 20,
              "new_optimizer_updates": 960, "new_training_rollouts": 30720,
              "parent_training_freeze": parent.relative_to(ROOT).as_posix(), "parent_freeze_sha256": sha(parent),
              "sources": source_identity(), "rules_hash": T3.rules_hash(spec), "trajectory_checks": checks,
              "jobs": jobs, "method_changes": False, "supplementary_final_opened": False,
              "launch": "Use the separate supplementary bind-gate/train entry. The old 15-job freeze does not authorize these 20 jobs."}
    dump(ART / "training_matrix.json", result)
    analysis = {"spec_id": "t2-supp-primary-spec-v1", "experiment": EXPERIMENT,
                "original_experiment": "unchanged; this is a post-original-final registered independent extension",
                "groups": GROUPS, "seeds": ORIGINAL_SEEDS + NEW_SEEDS,
                "cases": 192, "trajectories": list(trajectories), "trajectory_weights": "equal 1/6, fixed conditions",
                "primary_contrasts": [{"name": name, "a": GROUPS[a], "b": GROUPS[b]} for name, a, b in CONTRASTS],
                "estimand": "mean EM difference: average six trajectories within case, cases within seed, then eight paired seeds",
                "primary_inference": "exhaustive 2^8 paired seed sign-flip, two-sided, A/B exchangeability under each null",
                "primary_scope": "training-seed uncertainty conditional on the frozen finite test case suite",
                "family": "all three contrasts, Holm FWER alpha=0.05; no dropping a failed contrast",
                "minimum_two_sided_p": 2 / 256, "alpha": .05,
                "additional_interval": "10,000 paired crossed seed/case bootstrap; cases stratified by first/middle/last",
                "interval_limit": "approximate with only 8 seeds; no exact coverage claim",
                "claims": {"shock_superiority": "Both first two Holm tests reject with positive effects",
                           "projection_increment": "Third Holm test rejects with positive effect",
                           "case_distribution_claim": "Also require crossed seed/case interval lower bound above zero; scope to these task/trajectory rules"},
                "secondary": "Per-trajectory EM, retention, occupancy, probes and timings descriptive, no rescue tests",
                "checkpoint_selection": "Original 24-case ID validation, fixed_448/id_shock, every 8 updates; earliest trained maximum",
                "development_use": "engineering, probe, runtime and planning only; never train/select checkpoints or trajectories",
                "power_scope": "planning sensitivity, not observed power or guarantee of positive results",
                "statistics_driver_sha256": sha(ROOT / "tools/t2_supp_stats.py"),
                "training_matrix_sha256": sha(ART / "training_matrix.json"), "rng_seed": 20261210}
    dump(ART / "analysis_spec.json", analysis)
    print(json.dumps({k: result[k] for k in ["groups", "new_seeds", "expected_checkpoints", "reused", "new_runs"]}, indent=2))


def power(repetitions=10000):
    """Actual planned exhaustive seed test + Holm, under explicit Gaussian planning scenarios.

    Between-method independent Gaussian components induce 0.5 correlation in
    the three shared-shock differences. Per-case interaction noise averages as
    sigma/sqrt(N). Common case-population uncertainty is not calibrated here;
    test-power estimates are upper bounds for the extra interval claim gate.
    """
    rng = np.random.default_rng(20261210)
    ns = 8; flip = signs(ns) / ns; mean_sign = flip.sum(axis=1)
    scenarios = {"null": [0, 0, 0], "all_3pp": [.03] * 3, "all_5pp": [.05] * 3,
                 "all_10pp": [.10] * 3, "shock_5pp_projection_zero": [.05, .05, 0]}
    records = []
    for n_cases in [192, 384]:
        for sigma_seed in [.03, .05, .10]:
            effective = np.sqrt(sigma_seed**2 + .20**2 / n_cases)
            method_noise = rng.normal(size=(repetitions, ns, 4)) * effective / np.sqrt(2)
            d = np.stack([method_noise[:, :, a] - method_noise[:, :, b] for _, a, b in CONTRASTS], axis=-1)
            perm = np.einsum("ps,rsk->rpk", flip, d, optimize=True)
            mean = d.mean(axis=1)
            for name, effect in scenarios.items():
                e = np.array(effect)
                stat = mean + e
                ps = (np.abs(perm + mean_sign[None, :, None] * e) >= np.abs(stat[:, None]) - 1e-12).mean(axis=1)
                adj = holm(ps)
                reject = (adj < .05) & (stat > 0)
                any_two_sided = (adj < .05).any(axis=1)
                props = reject.mean(axis=0)
                records.append({"cases": n_cases, "seeds": ns, "paired_between_seed_sd": sigma_seed,
                                "within_seed_case_interaction_sd": .20, "scenario": name, "true_effects": effect,
                                "test_power_per_contrast": props.tolist(),
                                "shock_both_supported_probability": float(reject[:, :2].all(axis=1).mean()),
                                "all_three_supported_probability": float(reject.all(axis=1).mean()),
                                "any_two_sided_rejection": float(any_two_sided.mean()),
                                "mc_se_max": float(np.sqrt(.25 / repetitions))})
    nulls = [r for r in records if r["scenario"] == "null"]
    calibration = all(r["any_two_sided_rejection"] <= .05 + 5 * np.sqrt(.05 * .95 / repetitions) for r in nulls)
    if not calibration: raise ValueError("Global-null calibration check failed; do not approve analysis")
    out = {"schema": "t2-supp-power-planning-v1", "simulation_repetitions": repetitions,
           "inference": "same exhaustive 256 sign flips and Holm procedure as t2_supp_stats.py",
           "assumptions": "Gaussian paired seed effects; paired case interaction SD .20; shared-shock contrast correlation .5",
           "scope": "Conditional-suite seed-test planning; no actual supplementary policy EM used",
           "limits": ["Not empirical variance calibration from new trajectories", "Only 3 historical seeds; new-seed variance unknown",
                      "Does not establish 80% power for all plausible effects", "Crossed case-interval claim gate can further reduce power"],
           "null_calibration_pass": calibration, "cases_candidates": [192, 384], "selected_cases": 192,
           "case_choice_rule": "Fixed deadline/resource decision: use 192, expose sensitivity at 384; no result-dependent sample extension",
           "adequate_power_for_5pp_guaranteed": False, "records": records,
           "statistics_sha256": sha(ROOT / "tools/t2_supp_stats.py"), "driver_sha256": sha(Path(__file__))}
    dump(ART / "power.json", out)
    print(json.dumps({"null_calibration_pass": calibration, "records": [r for r in records if r["scenario"] == "all_5pp"]}, indent=2))


def budget():
    # Actual formal timestamps; the first shock was resumed and cannot estimate
    # a complete 48-update run. No Task P/QA accuracy is used in this forecast.
    root = ROOT / "artifacts/t1_delivery_20261209/evidence"
    train, final = load_json(root / "training_execution.json"), load_json(root / "final_execution.json")
    minutes = {stage: [(j["finished_unix"] - j["started_unix"]) / 60 for j in train["jobs"]
                       if j["stage"] == stage and j["run_id"] != "v3-main-shock-s7917"] for stage in ["main", "ablation"]}
    main_med, mask_med = (statistics.median(minutes[k]) for k in ["main", "ablation"])
    train_h = (15 * main_med + 5 * mask_med) / 60
    train_hi = (15 * np.quantile(minutes["main"], .9) + 5 * np.quantile(minutes["ablation"], .9)) / 60
    rate = (final["final_predictions_complete_unix"] - final["started_unix"]) / 20544
    options = []
    for n in [192, 384]:
        # 32 policies and four heuristics per trajectory; full cache once/case.
        jobs = n * (6 * (32 + 4) + 1)
        dev_jobs = 96 * (6 * (12 + 4) + 1)
        expected = train_h + (jobs + dev_jobs) * rate / 3600
        conservative = float(train_hi + (jobs + dev_jobs) * 1.3 / 3600)
        options.append({"cases": n, "final_jobs": jobs, "optional_full_dev_jobs": dev_jobs,
                        "training_hours_median": train_h, "evaluation_hours": jobs * rate / 3600,
                        "total_hours_with_25pct_reserve": expected * 1.25,
                        "slow_scenario_hours_with_25pct_reserve": conservative * 1.25})
    out = {"schema": "t2-supp-budget-v1", "hardware": "RTX 5070, Qwen3-1.7B BF16, 1024-token prefix, 48 updates",
           "new_runs": 20, "reused": 12, "median_main_minutes": main_med, "median_masked_minutes": mask_med,
           "original_final_seconds_per_job": rate, "options": options, "selected_cases": 192,
           "planning_ceiling_gpu_hours": 50, "stop_new_computation_date": "2026-12-14 America/New_York",
           "not_a_reservation": True, "no_training_started": True,
           "limits": "Non-exclusive historical GPU; new-trajectory timings unmeasured; no guarantee of wall-clock completion",
           "training_ledger_sha256": sha(root / "training_execution.json"), "final_ledger_sha256": sha(root / "final_execution.json")}
    dump(ART / "budget.json", out); print(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("command", choices=["prepare", "power", "budget"])
    p.add_argument("--repetitions", type=int, default=10000)
    a = p.parse_args()
    if a.command == "prepare": prepare()
    elif a.command == "power": power(a.repetitions)
    else: budget()
