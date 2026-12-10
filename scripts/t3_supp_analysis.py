"""T3 analysis of the supplementary Task P experiment (artifacts/t3_supp/analysis_spec.json).

Three Holm-corrected paired contrasts, tested with training seeds and cases both treated as sampled, plus descriptive
tables and figures. The whole batch is rejected unless coverage is complete.

    python scripts/t3_supp_analysis.py --plan plan.json --scored scored.jsonl --run-configs <dir> --output <dir>
"""
import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t3_supp_run as E  # noqa: E402
from t3.common import dump_json, load_json  # noqa: E402

mean = statistics.fmean


# ---------------------------------------------------------------- statistics (standard library only)

def _beta_fraction(a, b, x):
    """Continued fraction of the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    c, d = 1.0, 1 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        for n in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                  -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1 + n * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + n / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1) < 1e-14:
            return h
    raise ArithmeticError("incomplete beta did not converge")


def t_two_sided(t, df):
    """Two-sided p value of Student's t."""
    if t == 0:
        return 1.0
    a, b, x = df / 2, 0.5, df / (df + t * t)
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        p = front * _beta_fraction(a, b, x) / a
    else:
        p = 1 - front * _beta_fraction(b, a, 1 - x) / b
    return min(1.0, max(0.0, p))


def t_critical(alpha, df):
    lo, hi = 0.0, 1.0
    while t_two_sided(hi, df) > alpha:
        hi *= 2
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_two_sided(mid, df) > alpha else (lo, mid)
    return (lo + hi) / 2


def crossed_test(d, strata, alpha=0.05):
    """Paired differences ``d[seed][case]``: mean, interval and p value with both factors sampled (see the spec)."""
    seeds, cases = sorted(d), sorted(strata)
    S, C, K = len(seeds), len(cases), len(set(strata.values()))
    if S < 2 or C <= K or any(set(d[s]) != set(cases) for s in seeds):
        raise SystemExit("A contrast needs at least two seeds, and every case for every seed")
    g = mean(d[s][c] for s in seeds for c in cases)
    by_seed = {s: mean(d[s][c] for c in cases) for s in seeds}
    by_case = {c: mean(d[s][c] for s in seeds) for c in cases}
    groups = {k: [c for c in cases if strata[c] == k] for k in set(strata.values())}
    by_stratum = {k: mean(by_case[c] for c in cs) for k, cs in groups.items()}
    cell_mean = {(s, k): mean(d[s][c] for c in cs) for s in seeds for k, cs in groups.items()}
    ms_seed = C * sum((v - g) ** 2 for v in by_seed.values()) / (S - 1)
    ms_case = S * sum((by_case[c] - by_stratum[strata[c]]) ** 2 for c in cases) / (C - K)
    ms_res = sum((d[s][c] - cell_mean[s, strata[c]] - by_case[c] + by_stratum[strata[c]]) ** 2
                 for s in seeds for c in cases) / ((S - 1) * (C - K))
    total = ms_seed + ms_case - ms_res
    if total >= ms_seed and total > 0:
        df = total ** 2 / (ms_seed ** 2 / (S - 1) + ms_case ** 2 / (C - K) + ms_res ** 2 / ((S - 1) * (C - K)))
        df = max(df, S - 1)  # subtracting MS_residual can push the approximation below what the seeds alone give
    else:
        total, df = ms_seed, S - 1
    se = math.sqrt(total / (S * C))
    half = t_critical(alpha, df) * se
    p = t_two_sided(g / se, df) if se > 0 else float(abs(g) < 1e-12)
    return {"estimate": g, "ci95": [g - half, g + half], "p": p, "se": se, "df": df, "seeds": S, "cases": C,
            "mean_squares": {"seed": ms_seed, "case": ms_case, "residual": ms_res},
            "per_seed": {str(s): v for s, v in by_seed.items()}}


def holm(results, alpha):
    order = sorted(range(len(results)), key=lambda i: results[i]["p"])
    running, stop = 0.0, False
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(results) - rank) * results[i]["p"]))
        stop = stop or running > alpha
        results[i].update(p_holm=running, reject=not stop)
    return results


def verdict(r):
    if not r["reject"]:
        return "not established"
    return "a better than b" if r["estimate"] > 0 else "a worse than b"


# ---------------------------------------------------------------- analysis

def collect(plan, rows):
    """em[arm or method][seed][case][trajectory], the case strata, and evidence retention per arm or method."""
    em = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    strata, retained = {}, defaultdict(list)
    for r in rows:
        slot = plan["slots"][r["checkpoint_slot"]] if r["checkpoint_slot"] else None
        name, seed = (slot["arm"], slot["policy_seed"]) if slot else (r["method_id"], None)
        em[name][seed][r["case_id"]][r["schedule_id"]] = float(r["exact_match"])
        strata[r["case_id"]] = r["position_stratum"]
        if r["schedule_id"] is not None:
            retained[name].append(bool(r["evidence_retained"]))
    return em, strata, retained


def differences(em, a, b, seeds, trajectories):
    return {s: {c: mean(em[a][s][c][t] - em[b][s][c][t] for t in trajectories) for c in em[a][s]} for s in seeds}


def analyze(plan, jobs, rows, configs, aspec):
    fails = {k: v for k, v in E.coverage(plan, jobs, rows, configs).items() if v}
    if fails:
        raise SystemExit(f"Batch rejected: {fails}")
    em, strata, retained = collect(plan, rows)
    trajectories, seeds, alpha = list(plan["trajectories"]), plan["seeds"], aspec["alpha"]
    new = [s for s in seeds if s not in aspec["training"]["original_seeds"]]
    family = []
    for c in aspec["holm_family"]:
        def test(which_seeds, which_trajectories):
            return crossed_test(differences(em, c["a"], c["b"], which_seeds, which_trajectories), strata, alpha)
        r = {**c, **test(seeds, trajectories)}
        r["per_trajectory"] = {t: {k: v for k, v in test(seeds, [t]).items() if k in ("estimate", "ci95")}
                               for t in trajectories}
        if len(new) >= 2:
            r["new_seeds_only"] = {k: v for k, v in test(new, trajectories).items() if k in ("estimate", "ci95", "seeds")}
        family.append(r)
    for r in holm(family, alpha):
        r["verdict"] = verdict(r)

    def better(controls):
        hits = [r for r in family if r["a"] == "shock" and r["b"] in controls]
        return len(hits) == len(controls) and all(r["verdict"] == "a better than b" for r in hits)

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
            "claims": {"shock_better_than_both_controls": better(["fixed", "episode_random"]),
                       "projection_features_add_value": better(["shock_masked"])},
            "em": table, "evidence_retained": {n: mean(v) for n, v in retained.items()},
            "note": "Per-trajectory, per-seed and new-seed results are descriptive. 'Not established' does not mean "
                    "equivalent."}


# ---------------------------------------------------------------- report

STYLE = {"shock": ("#257de0", "o", "shock"), "fixed": ("#00b894", "D", "fixed"),
         "episode_random": ("#f2a600", "^", "episode_random"),
         "shock_masked": ("#ee7fac", "v", "shock, projection masked"), "random": ("#666666", "s", "random (baseline)")}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def pp(x):
    return f"{100 * x:+.1f}"


def ci(r):
    return f"{pp(r['estimate'])} [{pp(r['ci95'][0])}, {pp(r['ci95'][1])}]"


def p_text(p):
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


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
            "| Contrast (a − b) | pp [95% CI] | p | p (Holm) | Verdict | New seeds only, pp [95% CI] |",
            "|---|---:|---:|---:|---|---:|"]
    for r in family:
        new = ci(r["new_seeds_only"]) if "new_seeds_only" in r else "—"
        out.append(f"| `{r['a']}` − `{r['b']}` | {ci(r)} | {p_text(r['p'])} | {p_text(r['p_holm'])} | {r['verdict']} | {new} |")
    word = {True: "supported", False: "not established"}
    out += ["", f"- **Shock better than both controls:** {word[a['claims']['shock_better_than_both_controls']]}",
            f"- **Projection features add value:** {word[a['claims']['projection_features_add_value']]}",
            "- Intervals are not corrected for multiplicity. \"Not established\" does not mean equivalent.", "",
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
        ax.text(1.01, y, f"p (Holm) {p_text(r['p_holm'])}\n{r['verdict']}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=9, color=MUTED)
    ax.axvline(0, color="#9c9c9c", lw=1.2, zorder=1)
    short = {"fixed": "shock − fixed", "episode_random": "shock − episode_random", "shock_masked": "shock − projection masked"}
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
    result = analyze(plan, jobs, rows, configs, load_json(E.ANALYSIS_SPEC))
    folder = Path(args.output)
    dump_json(folder / "analysis.json", result)
    (folder / "tables.md").write_text(tables(result), encoding="utf-8", newline="\n")
    figures(result, folder)
    print(json.dumps({"purpose": result["purpose"], "rows": result["rows"], "output": str(folder)}))


if __name__ == "__main__":
    main()
