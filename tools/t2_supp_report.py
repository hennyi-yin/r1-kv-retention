"""Render the completed probe and planning checks; never opens supplementary final."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts/t2_supp_20261210"


def read(name): return json.loads((ART / name).read_text(encoding="utf-8"))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def probe_diagnostic(probe):
    null = probe["permutation_null"]
    if "primary_auc_increment_p_mc" in null or null.get("conditional_increment_test") is not False:
        raise ValueError("Relabel the global label-null diagnostic before reporting; it is not an incremental test")
    return {"global_label_null_diagnostic_p_mc": null["global_label_null_diagnostic_p_mc"],
            "null_scope": null["null_scope"], "conditional_increment_test": False,
            "interval_scope": "Descriptive context-bootstrap interval conditional on the fixed training bank and fitted probes; not refit or RL-seed uncertainty."}


def main():
    probe, power, budget, matrix = (read(x) for x in ["probe.json", "power.json", "budget.json", "training_matrix.json"])
    diagnostic = probe_diagnostic(probe)
    names = ["structure", "legacy_rms_structure", "projection_only", "full", "projection_permuted"]
    labels = ["Structure", "RMS + structure", "Projection only", "Full", "RMS + shuffled\nprojection"]
    fig, ax = plt.subplots(figsize=(9, 4))
    values = [probe["metrics"][n]["auc"] for n in names]
    ax.bar(range(5), values, color=["#999999", "#D55E00", "#777777", "#0072B2", "#999999"])
    ax.axhline(.5, color="black", linestyle="--", linewidth=.8)
    ax.set_xticks(range(5), labels); ax.set_ylim(0, 1.05); ax.set_ylabel("Mean within-context ROC AUC")
    for i, value in enumerate(values): ax.text(i, value + .015, f"{value:.3f}", ha="center")
    ax.set_title("ACTIVE representation probe: 256 train / 96 independent development contexts")
    fig.text(.5, .01, "Real Qwen BF16 on MPS; common unpruned prefix state. Decodability is not policy EM.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(ART / "probe_auc.png", dpi=170); plt.close(fig)
    grid = [[next(r["all_three_supported_probability"] for r in power["records"] if r["cases"] == 192
                  and r["paired_between_seed_sd"] == sd and r["scenario"] == scenario)
             for scenario in ["all_3pp", "all_5pp", "all_10pp"]] for sd in [.03, .05, .10]]
    fig, ax = plt.subplots(figsize=(6.8, 4.5)); im = ax.imshow(grid, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(3), ["3 pp", "5 pp", "10 pp"]); ax.set_yticks(range(3), ["3 pp", "5 pp", "10 pp"])
    ax.set_xlabel("Assumed true positive effect in all three contrasts")
    ax.set_ylabel("Assumed paired between-seed SD")
    for i in range(3):
        for j in range(3): ax.text(j, i, f"{100*grid[i][j]:.1f}%", ha="center", va="center", color="white" if grid[i][j] > .6 else "black")
    fig.colorbar(im, ax=ax, label="Probability all three seed tests support superiority")
    ax.set_title("Planning sensitivity: 8 seeds, 192 cases, Holm family")
    fig.text(.5, .01, "Simulation, not measured policy results; additional crossed-case CI gate may reduce power.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, 1)); fig.savefig(ART / "power_sensitivity.png", dpi=170); plt.close(fig)
    with (ART / "training_matrix.csv").open("w", encoding="utf-8", newline="") as f:
        fields = ["group", "seed", "run_id", "origin", "config_sha256"]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n"); w.writeheader()
        w.writerows({k: j[k] for k in fields} for j in matrix["jobs"])
    lines = ["# Supplementary probe and planning checks", "", "## Observed probe (not policy EM)", "",
             "| Features | Mean context AUC | Balanced accuracy |", "|---|---:|---:|"]
    for name in probe["metrics"]:
        m = probe["metrics"][name]; lines.append(f"| {name} | {m['auc']:.6f} | {m['balanced_accuracy']:.6f} |")
    d = probe["paired_differences"]["auc"]
    lines += ["", f"Observed full-minus-legacy AUC: {d['full_minus_legacy']:.6f}; descriptive paired context 95% CI {d['ci95_context_bootstrap']}.",
              diagnostic["interval_scope"],
              f"Global label-null diagnostic: Monte Carlo p={diagnostic['global_label_null_diagnostic_p_mc']:.3f} from 199 both-split within-context label shuffles (minimum resolution 1/200).",
              "These shuffles also destroy the RMS/structure baseline relationship. This number is NOT a calibrated conditional test of projection information beyond RMS/structure; no conditional incremental p-value is claimed.",
              "The train-only shuffled-label probe is retained but is not a calibrated null. All original both-split label-shuffle replicates are retained in probe.json.",
              "", "## Planning power (not observed performance)", "",
              "| Cases | Paired seed SD | True effect each | Test power C1 | Test power C2 | Test power C3 | Both shock comparisons | All three |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in power["records"]:
        if r["scenario"] not in ["all_3pp", "all_5pp", "all_10pp"]: continue
        values = r["test_power_per_contrast"] + [r["shock_both_supported_probability"], r["all_three_supported_probability"]]
        lines.append(f"| {r['cases']} | {100*r['paired_between_seed_sd']:.0f} pp | {100*r['true_effects'][0]:.0f} pp | " +
                     " | ".join(f"{100*v:.2f}%" for v in values) + " |")
    lines += ["", "Assumed case-interaction SD=20 pp; 10,000 simulations per scenario. No policy predictions calibrated these assumptions.",
              "", "## Budget", "", "| Cases | Final jobs | New training hours | Final evaluation hours | Total with reserve | Slow scenario with reserve |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in budget["options"]:
        lines.append(f"| {r['cases']} | {r['final_jobs']} | {r['training_hours_median']:.2f} | {r['evaluation_hours']:.2f} | "
                     f"{r['total_hours_with_25pct_reserve']:.2f} | {r['slow_scenario_hours_with_25pct_reserve']:.2f} |")
    lines += ["", "Total includes an optional full development evaluation plus 25% reserve. This is a forecast, not reserved GPU time.", ""]
    (ART / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    receipt = {"scope": "probe observations and planning sensitivity; no supplementary final opened",
               "probe_interpretation": diagnostic,
               "inputs_sha256": {n: sha(ART / n) for n in ["probe.json", "power.json", "budget.json", "training_matrix.json"]},
               "outputs_sha256": {n: sha(ART / n) for n in ["probe_auc.png", "power_sensitivity.png", "training_matrix.csv", "tables.md"]},
               "driver_sha256": sha(Path(__file__))}
    (ART / "report.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__": main()
