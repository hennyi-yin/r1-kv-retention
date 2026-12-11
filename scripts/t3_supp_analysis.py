"""T3 analysis of the supplementary Task P experiment, following T2's artifacts/t2_supp_20261210/analysis_spec.json.

Three Holm-corrected paired contrasts with T2's own statistics code, plus descriptive tables and figures. The whole
batch is rejected unless coverage is complete.

    python scripts/t3_supp_analysis.py --plan plan.json --scored scored.jsonl --run-configs <dir> --output <dir>
"""
import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools")]
import t2_supp_stats as T2  # noqa: E402
import t3_supp_run as E  # noqa: E402
from t3.common import dump_json  # noqa: E402

mean = statistics.fmean


# ---------------------------------------------------------------- analysis

def collect(plan, rows):
    """em[group or method][seed][case][trajectory], the case strata, and evidence retention per group or method."""
    em = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    strata, retained = {}, defaultdict(list)
    for r in rows:
        slot = plan["slots"][r["checkpoint_slot"]] if r["checkpoint_slot"] else None
        name, seed = (slot["group"], slot["policy_seed"]) if slot else (r["method_id"], None)
        em[name][seed][r["case_id"]][r["schedule_id"]] = float(r["exact_match"])
        strata[r["case_id"]] = r["position_stratum"]
        if r["schedule_id"] is not None:
            retained[name].append(bool(r["evidence_retained"]))
    return em, strata, retained


def contrasts(em, spec, seeds, strata, trajectories):
    """T2's declared test and interval (tools/t2_supp_stats.py) on mean EM over ``trajectories``."""
    cases = sorted(strata)
    d = np.array([[[mean(em[c["a"]][s][case][t] - em[c["b"]][s][case][t] for t in trajectories)
                    for c in spec["primary_contrasts"]] for case in cases] for s in seeds])
    estimate, p, adjusted = T2.signflip(d.mean(axis=1))
    intervals = T2.crossed_intervals(d, [strata[c] for c in cases])
    return [{**c, "estimate": float(estimate[j]), "p": float(p[j]), "p_holm": float(adjusted[j]),
             "ci95": intervals[j].tolist(), "per_seed": {str(s): float(v) for s, v in zip(seeds, d[:, :, j].mean(axis=1))}}
            for j, c in enumerate(spec["primary_contrasts"])]


def verdict(r, alpha):
    """Claim rules of the spec: the Holm test decides; the interval only widens the scope to new cases."""
    if r["p_holm"] >= alpha:
        return "not established"
    if r["estimate"] < 0:
        return "a worse than b"
    return "a better than b" + (", also for new cases" if r["ci95"][0] > 0 else ", on these cases only")


def analyze(plan, jobs, rows, configs, aspec, matrix):
    fails = {k: v for k, v in E.coverage(plan, jobs, rows, configs).items() if v}
    if fails:
        raise SystemExit(f"Batch rejected: {fails}")
    em, strata, retained = collect(plan, rows)
    trajectories, seeds, alpha = list(plan["trajectories"]), plan["seeds"], aspec["alpha"]
    new = [s for s in seeds if s not in matrix["original_seeds"]]
    family = contrasts(em, aspec, seeds, strata, trajectories)
    by_trajectory = {t: contrasts(em, aspec, seeds, strata, [t]) for t in trajectories}
    for k, r in enumerate(family):
        r["verdict"] = verdict(r, alpha)
        r["supported"] = r["estimate"] > 0 and r["p_holm"] < alpha
        r["supported_for_new_cases"] = r["supported"] and r["ci95"][0] > 0
        r["per_trajectory"] = {t: {f: rs[k][f] for f in ("estimate", "ci95")} for t, rs in by_trajectory.items()}
    shock = [r for r in family if r["name"] in ("shock_vs_fixed", "shock_vs_episode_random")]
    projection = [r for r in family if r["name"] == "projection_increment"]

    table = {}
    for name, by_seed in em.items():
        for t in trajectories + [None]:
            values = {s: mean(v[t] for v in cases.values()) for s, cases in by_seed.items()
                      if all(t in v for v in cases.values())}
            if values:
                table.setdefault(name, {})[t or "unconstrained"] = {
                    "em": mean(values.values()), "per_seed": {str(s): v for s, v in values.items()},
                    "seed_sd": statistics.stdev(values.values()) if len(values) > 1 else None}
    return {"schema": "t3-supp-analysis-v1", "purpose": plan["purpose"], "confirmatory": plan["purpose"] == "final",
            "sources_match_plan": E.sources() == plan["sources"],
            "plan_id": plan["plan_id"], "analysis_spec": plan["analysis_spec"], "rows": len(rows),
            "cases": len(strata), "seeds": seeds, "new_seeds": new, "trajectories": trajectories, "holm_family": family,
            "claims": {key: {"supported": all(r["supported"] for r in rs),
                             "supported_for_new_cases": all(r["supported_for_new_cases"] for r in rs)}
                       for key, rs in (("shock_superiority", shock), ("projection_increment", projection))},
            "em": table, "evidence_retained": {n: mean(v) for n, v in retained.items()},
            "note": "Per-trajectory and per-seed results are descriptive. 'Not established' does not mean "
                    "equivalent."}


# ---------------------------------------------------------------- report

STYLE = {"shock": ("#257de0", "o", "shock"), "fixed": ("#00b894", "D", "fixed"),
         "episode_random": ("#f2a600", "^", "episode_random"),
         "projection_masked": ("#ee7fac", "v", "shock, projection masked"), "random": ("#666666", "s", "random (baseline)")}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def pp(x):
    return f"{100 * x:+.1f}"


def ci(r):
    return f"{pp(r['estimate'])} [{pp(r['ci95'][0])}, {pp(r['ci95'][1])}]"


def stamp(a):
    if a["confirmatory"]:
        return ""
    return f"DEVELOPMENT DATA: pipeline check, not a result ({a['cases']} cases, {len(a['seeds'])} seeds)"


def cell(x):
    return f"{100 * x['em']:.1f}" + (f" ±{100 * x['seed_sd']:.1f}" if x["seed_sd"] is not None else "")


def tables(a):
    ts, family = a["trajectories"], a["holm_family"]
    head = " | ".join(f"`{t}`" for t in ts)
    out = ["# Supplementary Task P experiment", ""]
    if stamp(a):
        out += [f"**{stamp(a)}**", ""]
    if not a["sources_match_plan"]:
        out += ["**The code changed after the plan was written; the report must say how.**", ""]
    out += [f"{a['cases']} cases, {len(a['seeds'])} paired training seeds, six trajectories with equal weight.", "",
            "## Primary contrasts (Holm-corrected)", "",
            "| Contrast (a − b) | pp [95% CI] | p | p (Holm) | Verdict |", "|---|---:|---:|---:|---|"]
    for r in family:
        out.append(f"| `{r['a']}` − `{r['b']}` | {ci(r)} | {r['p']:.4f} | {r['p_holm']:.4f} | {r['verdict']} |")

    def word(claim):
        if not claim["supported"]:
            return "not established"
        return "supported" + (", also for new cases" if claim["supported_for_new_cases"] else ", on these cases only")
    out += ["", f"- **Shock better than both controls:** {word(a['claims']['shock_superiority'])}",
            f"- **Projection features add value:** {word(a['claims']['projection_increment'])}",
            f"- **p:** exact paired sign-flip over the training seeds, on this fixed set of cases. With {len(a['seeds'])} "
            f"seeds the smallest possible p is {2 / 2 ** len(a['seeds']):.4f}.",
            "- **95% CI:** bootstrap over seeds and cases; approximate, and not corrected for multiplicity.",
            "- \"Not established\" does not mean equivalent.", "",
            "## Exact match by trajectory (%)", "", "± is the SD across training seeds.", "",
            f"| Method | {head} | Mean | Evidence retained |", "|---|" + "---:|" * (len(ts) + 2)]
    for name in [*STYLE, *sorted(set(a["em"]) - set(STYLE))]:
        row = a["em"].get(name, {})
        if "unconstrained" in row:
            out.append(f"| `{name}` (no limit) |" + " |" * len(ts) + f" {cell(row['unconstrained'])} | |")
        elif row:
            out.append(f"| `{name}` | " + " | ".join(cell(row[t]) for t in ts)
                       + f" | {100 * mean(row[t]['em'] for t in ts):.1f} | {100 * a['evidence_retained'][name]:.1f} |")
    out += ["", "## Contrasts by trajectory, pp [95% CI] (descriptive)", "", f"| Contrast | {head} |",
            "|---|" + "---:|" * len(ts)]
    for r in family:
        out.append(f"| `{r['a']}` − `{r['b']}` | " + " | ".join(ci(r["per_trajectory"][t]) for t in ts) + " |")
    out += ["", "## Contrasts by training seed, pp (descriptive)", "",
            "| Contrast | " + " | ".join(f"{s}{' (new)' if s in a['new_seeds'] else ''}" for s in a["seeds"]) + " |",
            "|---|" + "---:|" * len(a["seeds"])]
    for r in family:
        out.append(f"| `{r['a']}` − `{r['b']}` | " + " | ".join(pp(r["per_seed"][str(s)]) for s in a["seeds"]) + " |")
    return "\n".join(out) + "\n"


def figures(a, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c2c2c2", "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white"})

    def save(fig, name):
        if stamp(a):
            fig.text(0.995, 0.005, stamp(a), ha="right", va="bottom", color="#dc3c3d", fontsize=8)
        fig.savefig(folder / name, dpi=180, metadata={"Software": None})
        plt.close(fig)

    ts = a["trajectories"]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    names = [n for n in STYLE if n in a["em"]]
    for k, name in enumerate(names):
        color, marker, label = STYLE[name]
        xs = [i + (k - (len(names) - 1) / 2) * 0.15 for i in range(len(ts))]
        for x, t in zip(xs, ts):
            values = list(a["em"][name][t]["per_seed"].values())
            if len(values) > 1:
                ax.plot([x] * len(values), [100 * v for v in values], ".", color=color, alpha=0.45, ms=5, zorder=2)
        ax.plot(xs, [100 * a["em"][name][t]["em"] for t in ts], marker, color=color, ms=9, mec="white", mew=1.2,
                ls="", label=label, zorder=3)
    for i in range(1, len(ts)):
        ax.axvline(i - 0.5, color=GRID, lw=1, zorder=0)
    full = a["em"].get("full_cache", {}).get("unconstrained")
    if full:
        ax.axhline(100 * full["em"], color="#9c9c9c", ls="--", lw=1.3, zorder=1, label="full cache (no limit)")
    ax.set_xticks(range(len(ts)), ts)
    ax.set_xlim(-0.5, len(ts) - 0.5)
    ax.set_ylim(0, 104)
    ax.set_ylabel("Exact match (%)")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title(f"Task P on six new capacity trajectories ({a['cases']} cases; small dots are single seeds)",
                 loc="left", fontsize=11)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.03), fontsize=9)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    save(fig, "em_by_trajectory.png")

    family = a["holm_family"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for y, r in enumerate(family):
        color, marker, _ = STYLE[r["b"]]
        for s, v in r["per_seed"].items():
            ax.plot(100 * v, y + 0.25, "o", ms=5, color=color, mfc=color if int(s) in a["new_seeds"] else "white",
                    mew=1.2, zorder=2)
        ax.plot([100 * x for x in r["ci95"]], [y, y], color=color, lw=2.5, solid_capstyle="round", zorder=2)
        ax.plot(100 * r["estimate"], y, marker, color=color, ms=10, mec="white", mew=1.2, zorder=3)
        ax.text(1.01, y, f"p (Holm) {r['p_holm']:.4f}\n{r['verdict'].replace(', ', chr(10))}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=9, color=MUTED)
    ax.axvline(0, color="#9c9c9c", lw=1.2, zorder=1)
    short = {"fixed": "shock − fixed", "episode_random": "shock − episode_random", "projection_masked": "shock − projection masked"}
    ax.set_yticks(range(len(family)), [short[r["b"]] for r in family], color=INK)
    ax.set_ylim(len(family) - 0.5, -0.5)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel("Difference in exact match (pp). Large marker and line: estimate and 95% CI.\n"
                  "Circles: single seeds (hollow = original, filled = new).")
    ax.set_title("Primary contrasts", loc="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "contrasts.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--scored", nargs="+", required=True)
    ap.add_argument("--run-configs", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    plan, jobs = E.load_plan(args.plan)
    rows, configs = E.load_rows(args.scored, args.run_configs)
    result = analyze(plan, jobs, rows, configs, *E.declared())
    folder = Path(args.output)
    dump_json(folder / "analysis.json", result)
    (folder / "tables.md").write_text(tables(result), encoding="utf-8", newline="\n")
    figures(result, folder)
    print(json.dumps({"purpose": result["purpose"], "rows": result["rows"], "output": str(folder)}))


if __name__ == "__main__":
    main()
